"""
src/phase3_statistical_validation.py

Leak-free statistical feature validation on the training split ONLY.

Runs:
  1. Connected-component actor-disjoint train/test split (via src.data.loading).
  2. StatisticalFeatureSelector (Shapiro-Wilk, Mann-Whitney U, BH FDR,
     Cohen's d, Spearman collinearity pruning) fitted strictly on train_idx.
  3. 5-fold StratifiedGroupKFold selection stability audit across train_idx.
  4. Confound check: Spearman correlation of surviving features with frame counts.

Outputs:
  - logs/phase3_statistical_validation_log.json
  - logs/phase3_feature_stats_table.csv
  - logs/phase3_surviving_features.json
"""

from __future__ import annotations

import datetime
import json
import warnings

from sklearn.model_selection import StratifiedGroupKFold

from src.data.loading import (
    load_feature_table,
    make_grouped_train_test_split,
)
from src.features.selection import StatisticalFeatureSelector
from src.utils.config import (
    COHEN_D_MIN,
    CONFOUND_FEATURES,
    CV_FOLDS,
    LABEL_COL,
    NON_CONFOUND_FEATURES,
    P_THRESHOLD,
    PHASE3_LOG_JSON,
    PHASE3_STATS_CSV,
    PHASE3_SURVIVING_JSON,
    POSITIVE_CLASS,
    RANDOM_SEED,
    SPEARMAN_CUT,
    TEST_SIZE,
    ensure_dirs,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> dict:
    ensure_dirs()
    df = load_feature_table(from_csv=True)
    y = (df[LABEL_COL].values == POSITIVE_CLASS).astype(int)

    # Actor-disjoint train/test split (connected components over source & target IDs)
    train_idx, test_idx, groups = make_grouped_train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    df_train = df.iloc[train_idx].reset_index(drop=True)
    y_train = y[train_idx]
    groups_train = groups[train_idx]

    print(f"Loaded {len(df)} rows | train={len(train_idx)} | test={len(test_idx)} (untouched)")
    print(f"Testing {len(NON_CONFOUND_FEATURES)} non-confound features strictly on train split")

    # ── 1. Primary fit on train split only ────────────────────────────────────
    selector = StatisticalFeatureSelector(
        p_threshold=P_THRESHOLD,
        cohen_d_min=COHEN_D_MIN,
        spearman_cut=SPEARMAN_CUT,
        feature_names=NON_CONFOUND_FEATURES,
        min_features=1,
    )
    selector.fit(df_train[NON_CONFOUND_FEATURES], y_train)
    stats_df = selector.stats_df_.sort_values("cohens_d", ascending=False).reset_index(drop=True)

    final_features = list(selector.selected_features_)
    print(f"\nSurviving features (train-only, n={len(final_features)}): {final_features}")
    for _, row in stats_df.head(10).iterrows():
        flag = "KEEP" if row["feature"] in final_features else "DROP"
        print(
            f"  [{flag}] {row['feature']:24s} "
            f"d={row['cohens_d']:.4f}  bh_p={row['mw_p_bh_corrected']:.3e}"
        )

    # ── 2. Fold-stability audit across 5 StratifiedGroupKFold splits of train ─
    sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_selections: list[list[str]] = []
    selection_counts: dict[str, int] = {f: 0 for f in NON_CONFOUND_FEATURES}
    for tr_f, _ in sgkf.split(df_train, y_train, groups_train):
        fs = StatisticalFeatureSelector(
            p_threshold=P_THRESHOLD,
            cohen_d_min=COHEN_D_MIN,
            spearman_cut=SPEARMAN_CUT,
            feature_names=NON_CONFOUND_FEATURES,
            min_features=1,
        )
        fs.fit(df_train.iloc[tr_f][NON_CONFOUND_FEATURES], y_train[tr_f])
        fold_selections.append(fs.selected_features_)
        for f in fs.selected_features_:
            selection_counts[f] += 1

    stability = {
        f: count
        for f, count in sorted(selection_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if count > 0
    }
    print(f"\nSelection stability across {CV_FOLDS} grouped train folds:")
    for f, cnt in stability.items():
        print(f"  {f:24s}: {cnt}/{CV_FOLDS} folds")

    # ── 3. Confound check vs frame-count columns ──────────────────────────────
    confound_corr: dict[str, dict[str, float]] = {}
    for f in final_features:
        confound_corr[f] = {
            c: round(float(df_train[f].corr(df_train[c], method="spearman")), 4)
            for c in CONFOUND_FEATURES
        }

    # ── 4. Persist logs ───────────────────────────────────────────────────────
    stats_out = stats_df.copy()
    stats_out["mw_p"] = stats_out["mw_p"].round(8)
    stats_out["mw_p_bh_corrected"] = stats_out["mw_p_bh_corrected"].round(8)
    stats_out.to_csv(PHASE3_STATS_CSV, index=False)

    surviving_payload = {
        "final_features": final_features,
        "n_features": len(final_features),
        "thresholds": {
            "cohens_d": COHEN_D_MIN,
            "fdr_alpha": P_THRESHOLD,
            "spearman": SPEARMAN_CUT,
        },
        "selection_scope": "train_split_only_actor_disjoint",
    }
    with open(PHASE3_SURVIVING_JSON, "w") as fh:
        json.dump(surviving_payload, fh, indent=2)

    log = {
        "timestamp": datetime.datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "selection_scope": "train_split_only_actor_disjoint",
        "train_size": int(len(train_idx)),
        "test_size_untouched": int(len(test_idx)),
        "p_threshold": P_THRESHOLD,
        "cohen_d_min": COHEN_D_MIN,
        "spearman_cut": SPEARMAN_CUT,
        "confound_features_excluded": CONFOUND_FEATURES,
        "total_features_tested": len(NON_CONFOUND_FEATURES),
        "retained_naive": int(stats_df["retain_naive"].sum()),
        "retained_after_bh": int(stats_df["retain_bh"].sum()),
        "collinear_pairs": selector.collinear_pairs_,
        "collinear_dropped": selector.collinear_dropped_,
        "final_feature_count": len(final_features),
        "final_features": final_features,
        "fold_stability": stability,
        "fold_selections": fold_selections,
        "confound_spearman_corr": confound_corr,
        "per_feature_results": stats_out.to_dict(orient="records"),
    }
    with open(PHASE3_LOG_JSON, "w") as fh:
        json.dump(log, fh, indent=2)

    print(f"\nSaved: {PHASE3_STATS_CSV}")
    print(f"Saved: {PHASE3_SURVIVING_JSON}")
    print(f"Saved: {PHASE3_LOG_JSON}")
    print("Phase 3 COMPLETE.")
    return log


if __name__ == "__main__":
    main()
