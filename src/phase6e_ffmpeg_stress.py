"""
src/phase6e_ffmpeg_stress.py

Real H.264 CRF re-compression stress test using ffmpeg on demo_videos/.
Re-encodes each clip at CRF 23, 30, 40, and 45, extracts features via
src.features.video_extractor, and measures:
  - Feature drift relative to the original clip
  - Model predicted-probability drift (using saved best_model.joblib)
  - File-size reduction and CPU extraction latency

Saves:
  - logs/demo_features_v3.csv
  - logs/phase6e_ffmpeg_stress_log.json
  - reports/figures/ffmpeg_crf_stress.png
"""

from __future__ import annotations

import datetime
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.video_extractor import extract_video_features_cpu
from src.utils.config import (
    BEST_MODEL_JOBLIB,
    BEST_MODEL_META_JSON,
    FIGURES_DIR,
    LOGS_DIR,
    PROJECT_ROOT,
    ensure_dirs,
)

CRF_LEVELS = [23, 30, 40, 45]
DEMO_DIR = PROJECT_ROOT / "demo_videos"
STRESS_LOG_JSON = LOGS_DIR / "phase6e_ffmpeg_stress_log.json"
DEMO_FEATURES_CSV = LOGS_DIR / "demo_features_v3.csv"


def _discover_demo_videos() -> list[tuple[Path, str, str]]:
    videos: list[tuple[Path, str, str]] = []
    real_dir = DEMO_DIR / "real"
    if real_dir.exists():
        for p in sorted(real_dir.glob("*.mp4")):
            videos.append((p, "original", "real"))
    fake_root = DEMO_DIR / "fake"
    if fake_root.exists():
        for mt_dir in sorted(p for p in fake_root.iterdir() if p.is_dir()):
            for p in sorted(mt_dir.glob("*.mp4")):
                videos.append((p, mt_dir.name, "fake"))
    return videos


def _transcode_h264(src: Path, dst: Path, crf: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def main() -> dict:
    ensure_dirs()
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found on PATH. Install with `brew install ffmpeg`.")

    videos = _discover_demo_videos()
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found under {DEMO_DIR}")

    meta = json.loads(BEST_MODEL_META_JSON.read_text(encoding="utf-8"))
    model = joblib.load(BEST_MODEL_JOBLIB)
    model_feats: list[str] = meta["features"]

    # 1. Baseline extraction on original demo_videos/
    print("=" * 72)
    print(f"PHASE 6e: REAL H.264 CRF STRESS TEST ({len(videos)} demo clips)")
    print("=" * 72)

    base_rows = []
    for path, mt, label in videos:
        feats = extract_video_features_cpu(path, frame_step=5, max_frames=60)
        feats["manipulation_type"] = mt
        feats["class_label"] = label
        feats["file_size_kb"] = round(path.stat().st_size / 1024.0, 2)
        X = np.array([[feats[c] for c in model_feats]], dtype=float)
        feats["pred_prob_fake"] = round(float(model.predict_proba(X)[0, 1]), 4)
        base_rows.append(feats)

    df_base = pd.DataFrame(base_rows)
    df_base.to_csv(DEMO_FEATURES_CSV, index=False)
    print(
        f"Baseline backend={df_base['backend'].iloc[0]} | "
        f"mean face_rate={df_base['face_detection_rate'].mean():.3f} | "
        f"mean latency={df_base['latency_ms_per_frame'].mean():.1f} ms/frame"
    )

    # 2. Transcode & measure drift across CRF levels (sample 1 clip per class/type for speed)
    subset: list[tuple[Path, str, str, dict]] = []
    seen_types: set[str] = set()
    for (path, mt, label), row in zip(videos, base_rows):
        if mt not in seen_types:
            subset.append((path, mt, label, row))
            seen_types.add(mt)

    crf_summary = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for crf in CRF_LEVELS:
            prob_deltas = []
            ear_std_drifts = []
            lm_var_drifts = []
            size_ratios = []
            face_rates = []
            for path, mt, label, base_row in subset:
                out_mp4 = tmp / f"{mt}_{path.stem}_crf{crf}.mp4"
                _transcode_h264(path, out_mp4, crf)
                feats = extract_video_features_cpu(out_mp4, frame_step=5, max_frames=60)
                X = np.array([[feats[c] for c in model_feats]], dtype=float)
                p_crf = float(model.predict_proba(X)[0, 1])

                prob_deltas.append(abs(p_crf - base_row["pred_prob_fake"]))
                ear_std_drifts.append(abs(feats["ear_std"] - base_row["ear_std"]))
                lm_var_drifts.append(abs(feats["lm_ratio_var"] - base_row["lm_ratio_var"]))
                size_ratios.append((out_mp4.stat().st_size / 1024.0) / max(1e-3, base_row["file_size_kb"]))
                face_rates.append(feats["face_detection_rate"])

            entry = {
                "crf": crf,
                "n_clips": len(subset),
                "mean_abs_prob_delta": round(float(np.mean(prob_deltas)), 4),
                "mean_abs_ear_std_drift": round(float(np.mean(ear_std_drifts)), 6),
                "mean_abs_lm_ratio_var_drift": round(float(np.mean(lm_var_drifts)), 6),
                "mean_size_ratio_vs_orig": round(float(np.mean(size_ratios)), 3),
                "mean_face_detection_rate": round(float(np.mean(face_rates)), 3),
            }
            crf_summary.append(entry)
            print(
                f"  CRF={crf}  size={entry['mean_size_ratio_vs_orig']:.2f}x  "
                f"face_rate={entry['mean_face_detection_rate']:.3f}  "
                f"|Δp|={entry['mean_abs_prob_delta']:.4f}"
            )

    # 3. Plot
    crfs = [r["crf"] for r in crf_summary]
    deltas = [r["mean_abs_prob_delta"] for r in crf_summary]
    face_rs = [r["mean_face_detection_rate"] for r in crf_summary]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.plot(crfs, deltas, marker="o", color="#964219", linewidth=2.0)
    ax1.set_xlabel("H.264 CRF (higher = heavier compression)")
    ax1.set_ylabel("Mean |Δ P(fake)| vs. original clip")
    ax1.set_title("Prediction Drift Under Real H.264 Re-Compression")
    ax1.grid(True, alpha=0.25)

    ax2.plot(crfs, face_rs, marker="s", color="#01696f", linewidth=2.0)
    ax2.set_xlabel("H.264 CRF (higher = heavier compression)")
    ax2.set_ylabel("Mean Face Detection Rate")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Landmark Detector Stability vs. H.264 CRF")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "ffmpeg_crf_stress.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()

    log = {
        "generated_at": datetime.datetime.now().isoformat(),
        "ffmpeg_path": ffmpeg_bin,
        "backend": str(df_base["backend"].iloc[0]),
        "n_demo_clips_total": int(len(df_base)),
        "n_demo_clips_transcoded_per_crf": int(len(subset)),
        "mean_latency_ms_per_frame": round(float(df_base["latency_ms_per_frame"].mean()), 2),
        "crf_levels": CRF_LEVELS,
        "crf_summary": crf_summary,
        "demo_features_csv": str(DEMO_FEATURES_CSV.relative_to(PROJECT_ROOT)),
        "plot": str(out_fig.relative_to(PROJECT_ROOT)),
    }
    STRESS_LOG_JSON.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Saved: {DEMO_FEATURES_CSV}, {STRESS_LOG_JSON}, {out_fig}")
    return log


if __name__ == "__main__":
    main()
