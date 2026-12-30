"""
src/phase5_shap.py

Computes SHAP attributions on the actor-disjoint Phase 4 test split.
Clearly distinguishes attribution scales:
  - Random Forest (TreeExplainer): probability space (fake class)
  - XGBoost (native pred_contribs): log-odds margin space
"""

from __future__ import annotations

import datetime
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import DMatrix, XGBClassifier

from src.data.loading import build_phase4_split
from src.utils.config import (
    FIGURES_DIR,
    PHASE3_SURVIVING_JSON,
    PHASE5_SHAP_LOG,
    RANDOM_SEED,
    RF_PARAMS,
    XGB_PARAMS,
    ensure_dirs,
)

warnings.filterwarnings("ignore")


def main() -> dict:
    ensure_dirs()
    with open(PHASE3_SURVIVING_JSON) as fh:
        features: list[str] = json.load(fh)["final_features"]

    X_train, y_train, X_test, _ = build_phase4_split(
        feature_columns=features, from_csv=True, verify_order=True
    )
    X_test_df = pd.DataFrame(X_test, columns=features)
    scale_pos = float((y_train == 0).sum()) / float((y_train == 1).sum())

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train, y_train)

    xgb_params = dict(XGB_PARAMS, scale_pos_weight=scale_pos, n_jobs=1)
    xgb = XGBClassifier(**xgb_params)
    xgb.fit(X_train, y_train)

    # ── RF SHAP (probability space) ───────────────────────────────────────────
    rf_explainer = shap.TreeExplainer(rf)
    rf_sv_raw = rf_explainer.shap_values(X_test_df)
    rf_sv = rf_sv_raw[1] if isinstance(rf_sv_raw, list) else rf_sv_raw
    if rf_sv.ndim == 3:
        rf_sv = rf_sv[:, :, 1]

    top_idx = int(np.argmax([np.abs(rf_sv[:, i]).mean() for i in range(len(features))]))
    top_feat = features[top_idx]

    plt.figure()
    shap.summary_plot(rf_sv, X_test_df, feature_names=features, show=False, plot_type="dot")
    plt.title("RF SHAP Summary (probability space, fake class)", fontsize=11)
    plt.tight_layout()
    out_rf_sum = FIGURES_DIR / "shap_rf_summary.png"
    plt.savefig(out_rf_sum, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(rf_sv, X_test_df, feature_names=features, show=False, plot_type="bar")
    plt.title("RF Mean |SHAP| (probability space)", fontsize=11)
    plt.tight_layout()
    out_rf_bar = FIGURES_DIR / "shap_rf_bar.png"
    plt.savefig(out_rf_bar, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(
        X_test_df[top_feat].values, rf_sv[:, top_idx],
        alpha=0.65, edgecolors="none", color="#01696f", s=30
    )
    plt.axhline(0, color="#aaaaaa", linewidth=0.8, linestyle="--")
    plt.xlabel(top_feat, fontsize=11)
    plt.ylabel("SHAP value (probability space)", fontsize=11)
    plt.title(f"RF SHAP Dependence: {top_feat}", fontsize=11)
    plt.tight_layout()
    out_dep = FIGURES_DIR / f"shap_rf_dependence_{top_feat}.png"
    plt.savefig(out_dep, dpi=150, bbox_inches="tight")
    plt.close()

    # ── XGB SHAP (log-odds margin space) ──────────────────────────────────────
    dtest = DMatrix(X_test_df.values, feature_names=features)
    contribs = xgb.get_booster().predict(dtest, pred_contribs=True)
    xgb_sv = contribs[:, :-1]

    plt.figure()
    shap.summary_plot(xgb_sv, X_test_df, feature_names=features, show=False, plot_type="dot")
    plt.title("XGB SHAP Summary (log-odds margin space, fake class)", fontsize=11)
    plt.tight_layout()
    out_xgb_sum = FIGURES_DIR / "shap_xgb_summary.png"
    plt.savefig(out_xgb_sum, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(xgb_sv, X_test_df, feature_names=features, show=False, plot_type="bar")
    plt.title("XGB Mean |SHAP| (log-odds margin space)", fontsize=11)
    plt.tight_layout()
    out_xgb_bar = FIGURES_DIR / "shap_xgb_bar.png"
    plt.savefig(out_xgb_bar, dpi=150, bbox_inches="tight")
    plt.close()

    rf_mean_shap = {
        f: round(float(np.abs(rf_sv[:, i]).mean()), 5) for i, f in enumerate(features)
    }
    xgb_mean_shap = {
        f: round(float(np.abs(xgb_sv[:, i]).mean()), 5) for i, f in enumerate(features)
    }

    log = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "features": features,
        "top_shap_feature": top_feat,
        "rf_shap_scale": "probability",
        "xgb_shap_scale": "log_odds_margin",
        "scale_warning": (
            "RF SHAP values are in probability space while XGBoost native pred_contribs "
            "are in log-odds margin space; compare rankings rather than raw magnitudes."
        ),
        "rf_mean_shap": rf_mean_shap,
        "xgb_mean_shap": xgb_mean_shap,
        "xgb_shap_method": "native_pred_contribs",
        "plots_saved": [
            str(p.relative_to(FIGURES_DIR.parents[1]))
            for p in (out_rf_sum, out_rf_bar, out_dep, out_xgb_sum, out_xgb_bar)
        ],
    }
    with open(PHASE5_SHAP_LOG, "w") as fh:
        json.dump(log, fh, indent=2)

    print(f"Top SHAP feature (RF): {top_feat}")
    print(f"RF  mean |SHAP| (prob)    : {rf_mean_shap}")
    print(f"XGB mean |SHAP| (log-odds): {xgb_mean_shap}")
    print(f"Saved: {PHASE5_SHAP_LOG}")
    print("Phase 5 SHAP COMPLETE.")
    return log


if __name__ == "__main__":
    main()
