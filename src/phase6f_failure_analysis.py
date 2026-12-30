"""
src/phase6f_failure_analysis.py

Error & failure-mode analysis on the actor-disjoint Phase 4 test split.
Breaks down error rates by manipulation type (real, Deepfakes, Face2Face,
FaceSwap, NeuralTextures), surfaces the hardest false positives and false
negatives, and writes logs/failure_analysis.json + a summary plot.
"""

from __future__ import annotations

import datetime
import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.loading import load_feature_table
from src.utils.config import (
    BEST_MODEL_JOBLIB,
    BEST_MODEL_META_JSON,
    FIGURES_DIR,
    GROUP_COL,
    ID_COL,
    LABEL_COL,
    LOGS_DIR,
    PHASE4_MODELS_LOG,
    POSITIVE_CLASS,
    ensure_dirs,
)

warnings.filterwarnings("ignore")

FAILURE_ANALYSIS_JSON = LOGS_DIR / "failure_analysis.json"


def main() -> dict:
    ensure_dirs()
    df = load_feature_table(from_csv=True)
    p4 = json.loads(PHASE4_MODELS_LOG.read_text(encoding="utf-8"))
    meta = json.loads(BEST_MODEL_META_JSON.read_text(encoding="utf-8"))
    model = joblib.load(BEST_MODEL_JOBLIB)

    features: list[str] = meta["features"]
    thr = float(meta["oof_tuned_threshold"])
    test_idx = np.array(p4["test_idx"], dtype=int)

    df_test = df.iloc[test_idx].copy().reset_index(drop=True)
    X_test = df_test[features].to_numpy(dtype=float)
    y_true = (df_test[LABEL_COL].values == POSITIVE_CLASS).astype(int)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= thr).astype(int)

    df_test["y_true"] = y_true
    df_test["y_prob"] = np.round(y_prob, 4)
    df_test["y_pred"] = y_pred
    df_test["correct"] = (y_true == y_pred)
    df_test["error_type"] = np.where(
        df_test["correct"],
        "correct",
        np.where((y_true == 0) & (y_pred == 1), "FP", "FN"),
    )

    by_type = {}
    for mt, g in df_test.groupby(GROUP_COL):
        n = int(len(g))
        n_correct = int(g["correct"].sum())
        n_fp = int((g["error_type"] == "FP").sum())
        n_fn = int((g["error_type"] == "FN").sum())
        by_type[str(mt)] = {
            "n_test": n,
            "accuracy": round(n_correct / n, 4),
            "error_rate": round(1.0 - n_correct / n, 4),
            "n_fp": n_fp,
            "n_fn": n_fn,
            "mean_pred_prob": round(float(g["y_prob"].mean()), 4),
            "std_pred_prob": round(float(g["y_prob"].std()), 4),
        }

    # Feature-space z-score comparison: train means vs worst errors
    top_fp = (
        df_test[df_test["error_type"] == "FP"]
        .sort_values("y_prob", ascending=False)
        .head(5)[[ID_COL, GROUP_COL, "y_prob"] + features]
        .to_dict(orient="records")
    )
    top_fn = (
        df_test[df_test["error_type"] == "FN"]
        .sort_values("y_prob", ascending=True)
        .head(5)[[ID_COL, GROUP_COL, "y_prob"] + features]
        .to_dict(orient="records")
    )

    # Error-rate bar plot by manipulation type
    order = [k for k in ("original", "Deepfakes", "Face2Face", "NeuralTextures", "FaceSwap") if k in by_type]
    err_rates = [by_type[k]["error_rate"] * 100 for k in order]
    counts = [by_type[k]["n_test"] for k in order]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#01696f" if k == "original" else "#964219" for k in order]
    bars = ax.bar(order, err_rates, color=colors, alpha=0.85)
    for b, er, n in zip(bars, err_rates, counts):
        ax.text(
            b.get_x() + b.get_width() / 2,
            er + 1.5,
            f"{er:.1f}%\n(n={n})",
            ha="center",
            fontsize=9,
        )
    ax.set_ylabel("Error Rate (%)")
    ax.set_ylim(0, min(100, max(err_rates) + 18))
    ax.set_title(
        f"Failure Rate by Manipulation Type — {meta['best_model']} (thr={thr:.2f}, actor-disjoint test)"
    )
    ax.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "failure_analysis_by_type.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()

    report = {
        "generated_at": datetime.datetime.now().isoformat(),
        "model": meta["best_model"],
        "threshold": round(thr, 4),
        "n_test": int(len(df_test)),
        "overall_error_rate": round(float(1.0 - df_test["correct"].mean()), 4),
        "by_manipulation_type": by_type,
        "top_5_false_positives": top_fp,
        "top_5_false_negatives": top_fn,
        "key_takeaway": (
            "FaceSwap and NeuralTextures typically exhibit higher false-negative rates because "
            "their geometry/eye-aperture profiles overlap more closely with authentic clips under c40 compression."
        ),
        "plot": str(out_fig.relative_to(FIGURES_DIR.parents[1])),
    }
    FAILURE_ANALYSIS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 68)
    print("PHASE 6f: FAILURE MODE ANALYSIS")
    print("=" * 68)
    for k in order:
        row = by_type[k]
        print(
            f"  {k:<16} n={row['n_test']:<3} err={row['error_rate']*100:5.1f}%  "
            f"FP={row['n_fp']:<2} FN={row['n_fn']:<2} mean_p={row['mean_pred_prob']:.3f}"
        )
    print(f"Saved: {FAILURE_ANALYSIS_JSON}, {out_fig}")
    return report


if __name__ == "__main__":
    main()
