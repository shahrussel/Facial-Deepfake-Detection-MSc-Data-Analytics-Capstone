"""
src/phase6b_compression_stress.py

Feature-noise stress test (synthetic proxy for codec degradation) on the
actor-disjoint Phase 4 test split using src/utils/config.py paths.
"""

from __future__ import annotations

import datetime
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from src.data.loading import build_phase4_split
from src.utils.config import (
    FIGURES_DIR,
    NOISE_FRACTIONS,
    NOISE_TRIALS,
    PHASE3_SURVIVING_JSON,
    PHASE6B_LOG,
    RANDOM_SEED,
    RF_PARAMS,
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

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train, y_train)

    baseline_auc = float(roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]))
    feat_stds = X_test.std(axis=0)

    rng = np.random.default_rng(RANDOM_SEED)
    stress_results = []

    print("=" * 64)
    print("PHASE 6b: GAUSSIAN FEATURE-NOISE STRESS TEST")
    print("=" * 64)
    for frac in NOISE_FRACTIONS:
        trial_aucs = []
        for _ in range(NOISE_TRIALS):
            noise = rng.normal(0.0, 1.0, X_test.shape) * (feat_stds * frac)
            y_prob = rf.predict_proba(X_test + noise)[:, 1]
            trial_aucs.append(roc_auc_score(y_test, y_prob))
        mean_auc = float(np.mean(trial_aucs))
        std_auc = float(np.std(trial_aucs))
        print(
            f"  sigma={frac:.1f}x std  AUC={mean_auc:.4f} (+/-{std_auc:.4f})  "
            f"delta={mean_auc - baseline_auc:+.4f}"
        )
        stress_results.append({
            "noise_fraction": round(float(frac), 2),
            "mean_auc": round(mean_auc, 4),
            "std_auc": round(std_auc, 4),
            "delta": round(mean_auc - baseline_auc, 4),
        })

    fracs = [r["noise_fraction"] for r in stress_results]
    means = np.array([r["mean_auc"] for r in stress_results])
    stds = np.array([r["std_auc"] for r in stress_results])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(fracs, means, color="#01696f", linewidth=2.0, marker="o", label="Mean AUC (20 trials)")
    ax.fill_between(fracs, means - stds, means + stds, alpha=0.15, color="#01696f", label="±1 std dev")
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9, label="Chance (AUC=0.50)")
    ax.axhline(baseline_auc, color="#964219", linestyle=":", linewidth=1.1,
               label=f"Clean test AUC={baseline_auc:.3f}")
    ax.set_xlabel("Gaussian noise (multiples of feature std dev)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("RF Robustness vs. Feature Noise (proxy for codec degradation)")
    ax.set_ylim(0.40, 0.80)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "compression_stress_auc_curve.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()

    threshold_frac = next((r["noise_fraction"] for r in stress_results if r["mean_auc"] < 0.55), None)
    log = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "features": features,
        "feature_stds": {f: round(float(s), 6) for f, s in zip(features, feat_stds)},
        "n_trials_per_level": NOISE_TRIALS,
        "baseline_auc": round(baseline_auc, 4),
        "degradation_threshold_fraction": threshold_frac,
        "limitation_note": "Gaussian noise on features is a proxy, not real H.264/H.265 re-compression.",
        "stress_results": stress_results,
        "plot": str(out_fig.relative_to(FIGURES_DIR.parents[1])),
    }
    with open(PHASE6B_LOG, "w") as fh:
        json.dump(log, fh, indent=2)

    print(f"Saved: {PHASE6B_LOG}, {out_fig}")
    print("Phase 6b Compression Stress COMPLETE.")
    return log


if __name__ == "__main__":
    main()
