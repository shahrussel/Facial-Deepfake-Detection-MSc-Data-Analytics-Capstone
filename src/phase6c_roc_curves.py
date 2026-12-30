"""
src/phase6c_roc_curves.py

Generates ROC curves, Precision-Recall curves, Confusion Matrices,
and Probability Calibration (Reliability) Curves across all Phase 4 models.
"""

from __future__ import annotations

import datetime
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.data.loading import build_phase4_split
from src.phase4_models import build_models
from src.utils.config import (
    FIGURES_DIR,
    PHASE3_SURVIVING_JSON,
    PHASE6C_LOG,
    ensure_dirs,
)

warnings.filterwarnings("ignore")


def main() -> dict:
    ensure_dirs()
    with open(PHASE3_SURVIVING_JSON) as fh:
        features: list[str] = json.load(fh)["final_features"]

    X_train, y_train, X_test, y_test = build_phase4_split(
        feature_columns=features, from_csv=True, verify_order=True
    )
    scale_pos = float((y_train == 0).sum()) / float((y_train == 1).sum())
    all_models = build_models(scale_pos_weight=scale_pos)
    models = {k: v for k, v in all_models.items() if k != "DummyMajority"}

    for m in models.values():
        m.fit(X_train, y_train)

    probs = {n: m.predict_proba(X_test)[:, 1] for n, m in models.items()}
    palette = {
        "LogisticRegression": "#1b7837",
        "RandomForest": "#01696f",
        "XGBoost": "#964219",
        "XGBoostCalibrated": "#d95f02",
        "LightGBM": "#2b83ba",
        "Ensemble": "#7a39bb",
    }

    # 1. ROC curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    roc_data = {}
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = float(auc(fpr, tpr))
        ap = float(average_precision_score(y_test, prob))
        brier = float(brier_score_loss(y_test, prob))
        roc_data[name] = {
            "auc": round(roc_auc, 4),
            "pr_auc": round(ap, 4),
            "brier": round(brier, 4),
        }
        ax.plot(fpr, tpr, color=palette[name], linewidth=1.9, label=f"{name} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=0.9, label="Chance (0.50)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — Actor-Disjoint Test Set (n={len(y_test)}, fake={y_test.sum()}, real={(y_test == 0).sum()})")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    out_roc = FIGURES_DIR / "roc_curves_all_models.png"
    plt.savefig(out_roc, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. PR curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.axhline(y_test.mean(), color="#888888", linestyle="--", linewidth=0.9,
               label=f"Majority baseline (P={y_test.mean():.2f})")
    for name, prob in probs.items():
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = roc_data[name]["pr_auc"]
        ax.plot(rec, prec, color=palette[name], linewidth=1.9, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Actor-Disjoint Test Set")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    out_pr = FIGURES_DIR / "pr_curves_all_models.png"
    plt.savefig(out_pr, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Calibration / Reliability curves (addresses professor feedback on XGBoost)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=0.9, label="Perfect calibration")
    for name, prob in probs.items():
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=8, strategy="quantile")
        brier = roc_data[name]["brier"]
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.7, color=palette[name],
                label=f"{name} (Brier={brier:.3f})")
    ax.set_xlabel("Mean Predicted Probability (fake)")
    ax.set_ylabel("Observed Fraction of Fakes")
    ax.set_title("Calibration Curves (Reliability Diagram) — Actor-Disjoint Test Set")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    out_cal = FIGURES_DIR / "calibration_curves_all_models.png"
    plt.savefig(out_cal, dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Confusion matrices (3x2 grid)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (name, model) in zip(axes.ravel(), models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="YlGnBu",
            xticklabels=["real", "fake"], yticklabels=["real", "fake"],
            ax=ax, cbar=False, annot_kws={"size": 12},
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name} (AUC={roc_data[name]['auc']:.3f}, thr=0.50)", fontsize=10)
    plt.suptitle("Confusion Matrices at Default Threshold 0.50 (Actor-Disjoint Test Set)", fontsize=12)
    plt.tight_layout()
    out_cm = FIGURES_DIR / "confusion_matrices_all_models.png"
    plt.savefig(out_cm, dpi=150, bbox_inches="tight")
    plt.close()

    log = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "features": features,
        "roc_data": roc_data,
        "plots_saved": [
            str(p.relative_to(FIGURES_DIR.parents[1]))
            for p in (out_roc, out_pr, out_cal, out_cm)
        ],
    }
    with open(PHASE6C_LOG, "w") as fh:
        json.dump(log, fh, indent=2)

    print(f"Saved: {PHASE6C_LOG} and 4 figures in {FIGURES_DIR}")
    print("Phase 6c ROC & Calibration Curves COMPLETE.")
    return log


if __name__ == "__main__":
    main()
