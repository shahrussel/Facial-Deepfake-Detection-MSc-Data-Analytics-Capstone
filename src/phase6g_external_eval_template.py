"""
src/phase6g_external_eval_template.py

Reproducible CLI scaffold for zero-shot external dataset benchmarking
(e.g., Celeb-DF v2, DFDC, or custom video manifests) using the exact same
CPU feature extractor (`src.features.video_extractor`) and calibration/evaluation
metrics (`src.models.evaluation`) used in the FaceForensics++ c40 thesis pipeline.

Key scientific safeguards:
  - Evaluates the persisted FF++ model (`models/best_model.joblib`) with ZERO
    refitting or threshold re-tuning on external data (reports both thr=0.50
    and the FF++ OOF-tuned threshold).
  - Strict landmark mode is ON by default (`strict=True`) so external benchmarks
    never silently run on `opencv_haar_fallback`. Pass `--allow-fallback` ONLY
    for pipeline dry-runs or exploratory tests.

Example usage:
    # 1. Dry-run contract check on a Celeb-DF v2 manifest
    python -m src.phase6g_external_eval_template \
        --dataset celeb-df-v2 \
        --manifest /path/to/celeb_df_v2_manifest.csv \
        --dry-run

    # 2. Full evaluation from a directory with real/ and fake/ subdirectories
    python -m src.phase6g_external_eval_template \
        --dataset dfdc \
        --data-dir /path/to/dfdc_eval \
        --output-json logs/phase6g_dfdc_eval.json \
        --output-csv logs/phase6g_dfdc_features.csv
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.video_extractor import (
    LandmarkBackendUnavailableError,
    extract_video_features_cpu,
    get_landmark_backend_status,
)
from src.models.evaluation import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
)
from src.utils.config import (
    BEST_MODEL_JOBLIB,
    BEST_MODEL_META_JSON,
    FRAME_STEP,
    LOGS_DIR,
    MAX_FRAMES,
    RANDOM_SEED,
    ensure_dirs,
)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_OUTPUT_JSON = LOGS_DIR / "phase6g_external_eval.json"


def _parse_binary_label(raw) -> int:
    val = str(raw).strip().lower()
    if val in {"1", "fake", "manipulated", "deepfake", "synthetic", "true"}:
        return 1
    if val in {"0", "real", "original", "authentic", "pristine", "false"}:
        return 0
    raise ValueError(f"Unrecognized binary label {raw!r}. Use 'real'/'fake' or 0/1.")


def load_external_manifest(manifest_path: str | Path) -> list[dict]:
    """
    Load an external evaluation CSV manifest.

    Required columns: `video_path`, `label` ('real'/'fake' or 0/1).
    Optional columns: `actor_id`, `manipulation_type`.
    """
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    df = pd.read_csv(path)
    required = {"video_path", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} missing required columns: {sorted(missing)}")

    records: list[dict] = []
    for _, row in df.iterrows():
        vpath = Path(str(row["video_path"]))
        if not vpath.is_absolute():
            candidate = (path.parent / vpath).resolve()
            vpath = candidate if candidate.exists() else vpath.resolve()
        records.append({
            "video_path": vpath,
            "y_true": _parse_binary_label(row["label"]),
            "actor_id": str(row["actor_id"]) if "actor_id" in df.columns and pd.notna(row["actor_id"]) else "",
            "manipulation_type": (
                str(row["manipulation_type"])
                if "manipulation_type" in df.columns and pd.notna(row["manipulation_type"])
                else ("fake" if _parse_binary_label(row["label"]) == 1 else "real")
            ),
        })
    return records


def discover_videos_from_dir(data_dir: str | Path) -> list[dict]:
    """Discover labeled videos under `<data_dir>/real/` and `<data_dir>/fake/`."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")

    records: list[dict] = []
    for sub, y_val in (("real", 0), ("fake", 1)):
        sub_dir = root / sub
        if not sub_dir.exists():
            continue
        for p in sorted(sub_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                rel_parent = p.parent.name if p.parent != sub_dir else sub
                records.append({
                    "video_path": p,
                    "y_true": y_val,
                    "actor_id": "",
                    "manipulation_type": rel_parent,
                })
    if not records:
        raise FileNotFoundError(
            f"No videos found under {root}/real or {root}/fake with extensions {sorted(VIDEO_EXTENSIONS)}."
        )
    return records


def evaluate_external_dataset(
    records: list[dict],
    dataset_name: str,
    model_path: Path = BEST_MODEL_JOBLIB,
    meta_path: Path = BEST_MODEL_META_JSON,
    frame_step: int = FRAME_STEP,
    max_frames: int = MAX_FRAMES,
    backend: str = "auto",
    allow_fallback: bool = False,
    bootstrap_iters: int = 200,
    dry_run: bool = False,
    output_json: Path | None = None,
    output_csv: Path | None = None,
) -> dict:
    """
    Run zero-shot external dataset evaluation with canonical feature extraction
    and calibration metrics (AUC, PR-AUC, Brier, ECE).
    """
    if not records:
        raise ValueError("No video records provided for external evaluation.")
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Persisted model artifacts missing ({model_path}, {meta_path}). "
            "Run `python -m src.phase4_models` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    features: list[str] = list(meta["features"])
    oof_thr = float(meta["oof_tuned_threshold"])
    backend_status = get_landmark_backend_status()

    missing_files = [str(r["video_path"]) for r in records if not Path(r["video_path"]).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} video(s) from manifest do not exist. First missing: {missing_files[0]}"
        )

    n_fake = sum(1 for r in records if r["y_true"] == 1)
    n_real = sum(1 for r in records if r["y_true"] == 0)

    if dry_run:
        report = {
            "mode": "dry_run",
            "dataset": dataset_name,
            "generated_at": datetime.datetime.now().isoformat(),
            "model_name": meta.get("best_model", "unknown"),
            "features": features,
            "oof_threshold": oof_thr,
            "n_videos": len(records),
            "n_real": n_real,
            "n_fake": n_fake,
            "prevalence_fake": round(n_fake / max(1, len(records)), 4),
            "strict_landmarks": not allow_fallback,
            "backend_status": backend_status,
        }
        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    extracted_rows: list[dict] = []
    backend_counts: dict[str, int] = {}
    any_unreliable = False
    skew_warning: str | None = None

    for rec in records:
        feats = extract_video_features_cpu(
            rec["video_path"],
            frame_step=frame_step,
            max_frames=max_frames,
            backend=backend,
            strict=not allow_fallback,
        )
        bname = str(feats["backend"])
        backend_counts[bname] = backend_counts.get(bname, 0) + 1
        if not feats["inference_reliable"]:
            any_unreliable = True
        if feats.get("feature_skew_warning") and skew_warning is None:
            skew_warning = str(feats["feature_skew_warning"])

        X_row = np.array([[feats[c] for c in features]], dtype=float)
        prob_fake = float(model.predict_proba(X_row)[0, 1])

        row_out = {
            **feats,
            "video_path": str(rec["video_path"]),
            "y_true": int(rec["y_true"]),
            "actor_id": rec.get("actor_id", ""),
            "manipulation_type": rec.get("manipulation_type", ""),
            "y_prob_fake": round(prob_fake, 6),
        }
        extracted_rows.append(row_out)

    df_out = pd.DataFrame(extracted_rows)
    y_true = df_out["y_true"].to_numpy(dtype=int)
    y_prob = df_out["y_prob_fake"].to_numpy(dtype=float)

    metrics_05 = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    metrics_oof = compute_binary_metrics(y_true, y_prob, threshold=oof_thr)

    ci_95 = None
    if bootstrap_iters > 0 and len(np.unique(y_true)) == 2:
        ci_95 = bootstrap_confidence_intervals(
            y_true,
            y_prob,
            n_iters=bootstrap_iters,
            threshold=oof_thr,
            seed=RANDOM_SEED,
        )

    report = {
        "mode": "evaluated",
        "dataset": dataset_name,
        "generated_at": datetime.datetime.now().isoformat(),
        "model_name": meta.get("best_model", "unknown"),
        "features": features,
        "oof_threshold": oof_thr,
        "n_videos": len(df_out),
        "n_real": n_real,
        "n_fake": n_fake,
        "prevalence_fake": round(float(n_fake / max(1, len(df_out))), 4),
        "backend_counts": backend_counts,
        "landmarks_available_all": not any_unreliable,
        "feature_skew_warning": skew_warning,
        "mean_latency_ms_per_frame": round(float(df_out["latency_ms_per_frame"].mean()), 2),
        "mean_face_detection_rate": round(float(df_out["face_detection_rate"].mean()), 4),
        "metrics_at_05": metrics_05,
        "metrics_at_oof_threshold": metrics_oof,
        "bootstrap_95ci_at_oof_threshold": ci_95,
    }

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(output_csv, index=False)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-shot external deepfake benchmark CLI (Celeb-DF v2 / DFDC / custom) "
            "using the canonical CPU extractor and calibration metrics."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=["celeb-df-v2", "dfdc", "custom"],
        default="celeb-df-v2",
        help="External benchmark identifier recorded in the output report.",
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--manifest",
        type=Path,
        help="CSV file with required columns `video_path,label` (and optional `actor_id,manipulation_type`).",
    )
    src_group.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing `real/` and `fake/` video subdirectories.",
    )
    parser.add_argument("--model", type=Path, default=BEST_MODEL_JOBLIB, help="Path to persisted model joblib.")
    parser.add_argument("--meta", type=Path, default=BEST_MODEL_META_JSON, help="Path to model metadata JSON.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output evaluation report JSON.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional per-video features & predictions CSV.")
    parser.add_argument("--frame-step", type=int, default=FRAME_STEP, help="Sample every N-th frame.")
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES, help="Max sampled frames per video.")
    parser.add_argument(
        "--backend",
        choices=["auto", "dlib", "mediapipe", "opencv_haar_fallback"],
        default="auto",
        help="Facial landmark backend (default: auto = dlib_68 -> mediapipe_facemesh).",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help=(
            "Allow `opencv_haar_fallback` when dlib/MediaPipe are unavailable. "
            "WARNING: produces invalid/skewed eye-landmark features; use for dry-runs/testing only."
        ),
    )
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=200,
        help="Bootstrap iterations for 95%% CIs (0 to disable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, model artifacts, and backend availability without decoding videos.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_dirs()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records = (
        load_external_manifest(args.manifest)
        if args.manifest is not None
        else discover_videos_from_dir(args.data_dir)
    )

    try:
        report = evaluate_external_dataset(
            records=records,
            dataset_name=args.dataset,
            model_path=args.model,
            meta_path=args.meta,
            frame_step=args.frame_step,
            max_frames=args.max_frames,
            backend=args.backend,
            allow_fallback=args.allow_fallback,
            bootstrap_iters=args.bootstrap_iters,
            dry_run=args.dry_run,
            output_json=args.output_json,
            output_csv=args.output_csv,
        )
    except LandmarkBackendUnavailableError as exc:
        print(f"ERROR: {exc}")
        return 2

    print("=" * 72)
    print(f"PHASE 6g: EXTERNAL BENCHMARK ({report['dataset']} — {report['mode']})")
    print("=" * 72)
    print(f"Videos: {report['n_videos']} (real={report['n_real']}, fake={report['n_fake']})")
    if report["mode"] == "evaluated":
        m = report["metrics_at_oof_threshold"]
        print(
            f"At FF++ OOF thr={report['oof_threshold']:.4f}: "
            f"AUC={m['auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"Brier={m['brier']:.4f} | ECE={m['ece']:.4f} | "
            f"BalAcc={m['balanced_accuracy']:.4f}"
        )
        if report.get("feature_skew_warning"):
            print(f"WARNING: {report['feature_skew_warning']}")
    else:
        print(f"Preferred backend: {report['backend_status']['preferred_backend']}")
    print(f"Saved report: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
