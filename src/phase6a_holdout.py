"""
src/phase6a_holdout.py

Leave-One-Manipulation-Out (LOMO) evaluation with STRICT actor-disjoint splits.

For each held-out manipulation type:
  - Test set contains fake videos of the held-out type from HELD-OUT actor
    components ONLY, plus real videos from those same held-out components.
  - Train set contains fake videos of the OTHER 3 manipulation types from the
    REMAINING actor components ONLY, plus real videos from those remaining
    components.
  - verify_no_identity_leakage() asserts ZERO actor/video_id overlap.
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
from sklearn.model_selection import StratifiedGroupKFold

from src.data.loading import (
    build_actor_groups,
    load_feature_table,
    verify_no_identity_leakage,
)
from src.models.evaluation import compute_binary_metrics
from src.utils.config import (
    FIGURES_DIR,
    GROUP_COL,
    LABEL_COL,
    PHASE3_SURVIVING_JSON,
    PHASE4_MODELS_LOG,
    PHASE6A_LOG,
    POSITIVE_CLASS,
    RANDOM_SEED,
    RF_PARAMS,
    ensure_dirs,
)

warnings.filterwarnings("ignore")


def main() -> dict:
    ensure_dirs()
    with open(PHASE3_SURVIVING_JSON) as fh:
        features: list[str] = json.load(fh)["final_features"]
    with open(PHASE4_MODELS_LOG) as fh:
        phase4 = json.load(fh)

    df = load_feature_table(from_csv=True)
    groups = build_actor_groups(df)
    y_all = (df[LABEL_COL].values == POSITIVE_CLASS).astype(int)

    manip_types = sorted([
        t for t in df.loc[df[LABEL_COL] == POSITIVE_CLASS, GROUP_COL].unique()
        if t not in ("original", "real", "unknown", None, "")
    ])
    baseline_auc = float(phase4["rf_test_metrics"]["auc"])

    print("=" * 72)
    print("PHASE 6a: ACTOR-DISJOINT LEAVE-ONE-MANIPULATION-OUT (INTERNAL TO FF++)")
    print("=" * 72)

    results = []
    for held_out in manip_types:
        train_types = [t for t in manip_types if t != held_out]

        # 5-fold actor-disjoint split across unique actor components
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        fold_aucs, fold_pr_aucs, fold_bals, fold_f1s = [], [], [], []
        last_cm = None

        for tr_pool, te_pool in sgkf.split(df, y_all, groups):
            # Restrict train pool to other manipulation types + original real
            tr_mask = (df.iloc[tr_pool][LABEL_COL] == "real") | (
                df.iloc[tr_pool][GROUP_COL].isin(train_types)
            )
            te_mask = (df.iloc[te_pool][LABEL_COL] == "real") | (
                df.iloc[te_pool][GROUP_COL] == held_out
            )
            tr_idx = tr_pool[tr_mask.to_numpy()]
            te_idx = te_pool[te_mask.to_numpy()]

            verify_no_identity_leakage(df, tr_idx, te_idx)

            rf = RandomForestClassifier(**RF_PARAMS)
            rf.fit(df.iloc[tr_idx][features].to_numpy(dtype=float), y_all[tr_idx])
            prob = rf.predict_proba(df.iloc[te_idx][features].to_numpy(dtype=float))[:, 1]
            m = compute_binary_metrics(y_all[te_idx], prob, threshold=0.5)

            fold_aucs.append(m["auc"])
            fold_pr_aucs.append(m["pr_auc"])
            fold_bals.append(m["balanced_accuracy"])
            fold_f1s.append(m["f1"])
            last_cm = m["confusion_matrix"]

        mean_t_auc = float(np.mean(fold_aucs))
        std_t_auc = float(np.std(fold_aucs))
        mean_t_f1 = float(np.mean(fold_f1s))
        mean_t_bal = float(np.mean(fold_bals))
        mean_t_pr = float(np.mean(fold_pr_aucs))

        print(
            f"  Held-out={held_out:<16} "
            f"AUC={mean_t_auc:.4f} (+/-{std_t_auc:.4f})  "
            f"PR-AUC={mean_t_pr:.4f}  "
            f"BalAcc={mean_t_bal:.4f}  "
            f"delta={mean_t_auc - baseline_auc:+.4f}"
        )
        results.append({
            "held_out_type": held_out,
            "train_types": train_types,
            "auc": round(mean_t_auc, 4),
            "auc_std": round(std_t_auc, 4),
            "pr_auc": round(mean_t_pr, 4),
            "balanced_accuracy": round(mean_t_bal, 4),
            "f1": round(mean_t_f1, 4),
            "delta": round(mean_t_auc - baseline_auc, 4),
            "sample_fold_confusion_matrix": last_cm,
        })

    mean_auc = float(np.mean([r["auc"] for r in results]))
    gap = round(mean_auc - baseline_auc, 4)

    # Bar plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [r["held_out_type"] for r in results]
    aucs = [r["auc"] for r in results]
    stds = [r["auc_std"] for r in results]
    bars = ax.bar(labels, aucs, yerr=stds, capsize=4, color="#01696f", alpha=0.85)
    ax.axhline(baseline_auc, color="#964219", linestyle="--", linewidth=1.2,
               label=f"RF in-dist Test AUC ({baseline_auc:.4f})")
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    for b, a in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.015, f"{a:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("Mean ROC-AUC (5 actor-disjoint folds)")
    ax.set_title("Actor-Disjoint Leave-One-Manipulation-Out (FF++ c40 internal)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "holdout_by_type.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()

    log = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "split_strategy": "actor_disjoint_5fold_LOMO",
        "scope_note": "Internal to FaceForensics++ c40 only; does not test external datasets (e.g. DFDC/Celeb-DF).",
        "features": features,
        "manip_types": manip_types,
        "baseline_auc": baseline_auc,
        "mean_holdout_auc": round(mean_auc, 4),
        "generalisation_gap": gap,
        "results": results,
    }
    with open(PHASE6A_LOG, "w") as fh:
        json.dump(log, fh, indent=2)

    print(f"\nMean actor-disjoint LOMO AUC: {mean_auc:.4f} (gap vs RF test: {gap:+.4f})")
    print(f"Saved: {PHASE6A_LOG}, {out_fig}")
    print("Phase 6a Holdout COMPLETE.")
    return log


if __name__ == "__main__":
    main()
