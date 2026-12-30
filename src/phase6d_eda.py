"""
src/phase6d_eda.py

Generates EDA & confound-check figures using src/utils/config.py paths
and the canonical Phase 3 statistical validation log (fixing previous
broken reference to non-existent phase3_stats_log.json).
"""

from __future__ import annotations

import datetime
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.loading import load_feature_table
from src.utils.config import (
    FIGURES_DIR,
    LABEL_COL,
    PHASE3_LOG_JSON,
    PHASE3_SURVIVING_JSON,
    PHASE6D_LOG,
    ensure_dirs,
)

warnings.filterwarnings("ignore")

CLR_REAL = "#01696f"
CLR_FAKE = "#964219"
CLR_SURV = "#437a22"


def main() -> dict:
    ensure_dirs()
    with open(PHASE3_SURVIVING_JSON) as fh:
        features: list[str] = json.load(fh)["final_features"]
    with open(PHASE3_LOG_JSON) as fh:
        phase3 = json.load(fh)

    df = load_feature_table(from_csv=True)
    real_df = df[df[LABEL_COL] == "real"]
    fake_df = df[df[LABEL_COL] == "fake"]
    per_feat = phase3.get("per_feature_results", [])

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[LABEL_COL].value_counts()
    bars = ax.bar(counts.index, counts.values, color=[CLR_FAKE, CLR_REAL], width=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(int(bar.get_height())), ha="center", fontsize=11)
    ax.set_ylabel("Number of Videos")
    ax.set_title("Class Distribution (FaceForensics++ c40, 4:1 imbalance)")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    out1 = FIGURES_DIR / "eda_class_distribution.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Boxplots of surviving features
    n_f = len(features)
    fig, axes = plt.subplots(1, n_f, figsize=(4.2 * n_f, 4.5), squeeze=False)
    d_map = {r["feature"]: r["cohens_d"] for r in per_feat}
    for ax, feat in zip(axes[0], features):
        bp = ax.boxplot(
            [real_df[feat].dropna().values, fake_df[feat].dropna().values],
            patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            flierprops=dict(marker="o", markersize=2, alpha=0.4),
        )
        bp["boxes"][0].set_facecolor(CLR_REAL)
        bp["boxes"][1].set_facecolor(CLR_FAKE)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Real", "Fake"])
        ax.set_title(f"{feat} (train d={d_map.get(feat, 0.0):.3f})", fontsize=10)
        ax.grid(True, axis="y", alpha=0.2)
    plt.suptitle("Surviving Feature Distributions: Real vs Fake", fontsize=11)
    plt.tight_layout()
    out2 = FIGURES_DIR / "eda_feature_boxplots.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Cohen's d ranking (all 24 non-confound features tested on train split)
    sorted_res = sorted(per_feat, key=lambda r: abs(r["cohens_d"]))
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = [CLR_SURV if r["feature"] in features else "#bbbbbb" for r in sorted_res]
    ax.barh([r["feature"] for r in sorted_res], [abs(r["cohens_d"]) for r in sorted_res], color=colors)
    ax.axvline(0.2, color=CLR_FAKE, linestyle="--", linewidth=1.0, label="d=0.2 (small)")
    ax.axvline(0.5, color="#a12c7b", linestyle="--", linewidth=1.0, label="d=0.5 (medium)")
    ax.set_xlabel("Cohen's d (absolute, train split only)")
    ax.set_title("Cohen's d Ranking — 24 Non-Confound Features (Train Split Only)")
    ax.legend(
        handles=[
            mpatches.Patch(color=CLR_SURV, label="Survived"),
            mpatches.Patch(color="#bbbbbb", label="Dropped"),
        ],
        fontsize=8.5,
        loc="lower right",
    )
    ax.grid(True, axis="x", alpha=0.2)
    plt.tight_layout()
    out3 = FIGURES_DIR / "eda_cohens_d_ranking.png"
    plt.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Spearman correlation heatmap (surviving features)
    corr = df[features].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman Correlation (Surviving Features)")
    plt.tight_layout()
    out4 = FIGURES_DIR / "eda_correlation_heatmap.png"
    plt.savefig(out4, dpi=150, bbox_inches="tight")
    plt.close()

    plots = [str(p.relative_to(FIGURES_DIR.parents[1])) for p in (out1, out2, out3, out4)]
    log = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "features": features,
        "plots_saved": plots,
    }
    with open(PHASE6D_LOG, "w") as fh:
        json.dump(log, fh, indent=2)

    print(f"Saved: {PHASE6D_LOG} and {len(plots)} figures")
    print("Phase 6d EDA COMPLETE.")
    return log


if __name__ == "__main__":
    main()
