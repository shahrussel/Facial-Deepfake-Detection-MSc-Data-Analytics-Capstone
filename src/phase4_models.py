"""
src/phase4_models.py

Leak-free model training, baselines, probability calibration, feature ablation,
and artifact persistence using connected-component actor-disjoint splits.

Compares:
  - Dummy (majority / always-fake baseline)
  - Logistic Regression (StandardScaler + class_weight='balanced')
  - Random Forest
  - XGBoost (correct scale_pos_weight = n_real / n_fake)
  - XGBoost + Sigmoid Calibration (CalibratedClassifierCV)
  - LightGBM
  - Soft-Voting Ensemble (RF + XGB + LGBM)

Winning model is selected strictly by 5-fold StratifiedGroupKFold CV ROC-AUC
(never test AUC). Threshold tuning (Youden's J) uses OOF CV predictions only.
"""

from __future__ import annotations

import datetime
import json
import subprocess
import warnings

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.loading import (
    load_feature_table,
    make_grouped_train_test_split,
    verify_no_identity_leakage,
)
from src.features.selection import StatisticalFeatureSelector
from src.models.evaluation import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
    find_optimal_threshold,
)
from src.utils.config import (
    ALL_FEATURES,
    BEST_MODEL_JOBLIB,
    BEST_MODEL_META_JSON,
    COHEN_D_MIN,
    CV_FOLDS,
    ID_COL,
    LABEL_COL,
    LGBM_PARAMS,
    NON_CONFOUND_FEATURES,
    P_THRESHOLD,
    PHASE3_SURVIVING_JSON,
    PHASE4_BEST_MODEL,
    PHASE4_MODELS_LOG,
    POSITIVE_CLASS,
    PROJECT_ROOT,
    RANDOM_SEED,
    RF_PARAMS,
    SHAP_TOP8_FEATURES,
    SPEARMAN_CUT,
    TEST_SIZE,
    XGB_PARAMS,
    ensure_dirs,
)

warnings.filterwarnings("ignore")


def get_git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _round_metrics(m: dict) -> dict:
    return {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in m.items()
    }


def build_models(scale_pos_weight: float) -> dict:
    """Instantiate all candidate models with consistent random seed."""
    rf_params = dict(RF_PARAMS)
    xgb_params = dict(XGB_PARAMS, scale_pos_weight=scale_pos_weight, n_jobs=1)
    lgbm_params = dict(LGBM_PARAMS, n_jobs=1)

    rf = RandomForestClassifier(**rf_params)
    xgb = XGBClassifier(**xgb_params)
    lgbm = LGBMClassifier(**lgbm_params)

    xgb_cal = CalibratedClassifierCV(
        estimator=XGBClassifier(**xgb_params),
        method="sigmoid",
        cv=3,
    )

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_SEED,
        )),
    ])

    ensemble = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(**rf_params)),
            ("xgb", XGBClassifier(**xgb_params)),
            ("lgbm", LGBMClassifier(**lgbm_params)),
        ],
        voting="soft",
    )

    dummy = DummyClassifier(strategy="most_frequent")

    return {
        "DummyMajority": dummy,
        "LogisticRegression": logreg,
        "RandomForest": rf,
        "XGBoost": xgb,
        "XGBoostCalibrated": xgb_cal,
        "LightGBM": lgbm,
        "Ensemble": ensemble,
    }


def run_feature_ablation(
    df_train,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    cv: StratifiedGroupKFold,
    validated_features: list[str],
) -> dict:
    """Compare RF CV ROC-AUC & PR-AUC across feature subsets inside grouped CV."""
    ablation_sets = {
        "validated_3": validated_features,
        "shap_top8": SHAP_TOP8_FEATURES,
        "non_confound_24": NON_CONFOUND_FEATURES,
        "all_27_with_confounds": ALL_FEATURES,
    }

    results = {}
    for name, cols in ablation_sets.items():
        X_sub = df_train[cols].to_numpy(dtype=float)
        rf = RandomForestClassifier(**RF_PARAMS)
        oof_prob = cross_val_predict(
            rf, X_sub, y_train, cv=cv, groups=groups_train, method="predict_proba"
        )[:, 1]
        m = compute_binary_metrics(y_train, oof_prob, threshold=0.5)
        results[name] = {
            "n_features": len(cols),
            "cv_auc": round(m["auc"], 4),
            "cv_pr_auc": round(m["pr_auc"], 4),
            "cv_balanced_accuracy": round(m["balanced_accuracy"], 4),
            "cv_brier": round(m["brier"], 4),
        }

    # Nested inside-fold statistical selection pipeline
    pipe = Pipeline([
        ("selector", StatisticalFeatureSelector(
            p_threshold=P_THRESHOLD,
            cohen_d_min=COHEN_D_MIN,
            spearman_cut=SPEARMAN_CUT,
            feature_names=NON_CONFOUND_FEATURES,
            min_features=1,
        )),
        ("rf", RandomForestClassifier(**RF_PARAMS)),
    ])
    X_nc = df_train[NON_CONFOUND_FEATURES].to_numpy(dtype=float)
    oof_pipe = cross_val_predict(
        pipe, X_nc, y_train, cv=cv, groups=groups_train, method="predict_proba"
    )[:, 1]
    mp = compute_binary_metrics(y_train, oof_pipe, threshold=0.5)
    results["nested_inside_fold_selection"] = {
        "n_features": "dynamic_per_fold",
        "cv_auc": round(mp["auc"], 4),
        "cv_pr_auc": round(mp["pr_auc"], 4),
        "cv_balanced_accuracy": round(mp["balanced_accuracy"], 4),
        "cv_brier": round(mp["brier"], 4),
    }

    return results


def main() -> dict:
    ensure_dirs()
    df = load_feature_table(from_csv=True)

    with open(PHASE3_SURVIVING_JSON) as fh:
        features: list[str] = json.load(fh)["final_features"]

    y = (df[LABEL_COL].values == POSITIVE_CLASS).astype(int)
    train_idx, test_idx, groups = make_grouped_train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    leakage_report = verify_no_identity_leakage(df, train_idx, test_idx)

    X = df[features].to_numpy(dtype=float)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    scale_pos = float((y_train == 0).sum()) / float((y_train == 1).sum())
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    print("=" * 72)
    print("PHASE 4: LEAK-FREE GROUPED MODEL TRAINING & CALIBRATION")
    print("=" * 72)
    print(f"Features ({len(features)}): {features}")
    print(
        f"Train={len(train_idx)} (fake={y_train.sum()}, real={(y_train == 0).sum()}) | "
        f"Test={len(test_idx)} (fake={y_test.sum()}, real={(y_test == 0).sum()})"
    )
    print(f"Identity leakage check: {leakage_report}")
    print(f"scale_pos_weight (n_real / n_fake) = {scale_pos:.4f}")

    models = build_models(scale_pos_weight=scale_pos)
    model_results: dict[str, dict] = {}
    fitted_models: dict[str, object] = {}

    for name, model in models.items():
        # OOF validation predictions strictly grouped by actor components
        oof_prob = cross_val_predict(
            model, X_train, y_train, cv=cv, groups=groups_train, method="predict_proba"
        )[:, 1]
        cv_m = compute_binary_metrics(y_train, oof_prob, threshold=0.5)

        if name == "DummyMajority":
            tuned_thr = 0.5
        else:
            tuned_thr = find_optimal_threshold(y_train, oof_prob, metric="youden")

        cv_m_tuned = compute_binary_metrics(y_train, oof_prob, threshold=tuned_thr)

        # Fit on full train, evaluate once on untouched actor-disjoint test set
        model.fit(X_train, y_train)
        test_prob = model.predict_proba(X_test)[:, 1]
        test_m_default = compute_binary_metrics(y_test, test_prob, threshold=0.5)
        test_m_tuned = compute_binary_metrics(y_test, test_prob, threshold=tuned_thr)
        boot_ci = (
            {}
            if name == "DummyMajority"
            else bootstrap_confidence_intervals(
                y_test, test_prob, threshold=tuned_thr, seed=RANDOM_SEED
            )
        )

        fitted_models[name] = model
        model_results[name] = {
            "cv_metrics_05": _round_metrics(cv_m),
            "oof_tuned_threshold": round(float(tuned_thr), 4),
            "cv_metrics_tuned": _round_metrics(cv_m_tuned),
            "test_metrics_05": _round_metrics(test_m_default),
            "test_metrics_tuned": _round_metrics(test_m_tuned),
            "test_bootstrap_95ci": boot_ci,
        }

        print(
            f"  {name:<20} CV AUC={cv_m['auc']:.4f}  "
            f"Test AUC={test_m_default['auc']:.4f}  "
            f"PR-AUC={test_m_default['pr_auc']:.4f}  "
            f"Brier={test_m_default['brier']:.4f}  "
            f"ECE={test_m_default['ece']:.4f}  "
            f"BalAcc@0.5={test_m_default['balanced_accuracy']:.4f}  "
            f"BalAcc@{tuned_thr:.2f}={test_m_tuned['balanced_accuracy']:.4f}"
        )

    # ── Feature ablation (CV on train split only) ─────────────────────────────
    print("\nRunning feature-set ablation (grouped 5-fold CV on train split)...")
    ablation = run_feature_ablation(
        df.iloc[train_idx].reset_index(drop=True),
        y_train,
        groups_train,
        cv,
        features,
    )
    for k, v in ablation.items():
        print(f"  {k:<30} n={str(v['n_features']):<17} CV AUC={v['cv_auc']:.4f}  PR-AUC={v['cv_pr_auc']:.4f}")

    # ── Select best model strictly by CV ROC-AUC (excluding Dummy) ────────────
    candidates = [n for n in models if n != "DummyMajority"]
    best_name = max(candidates, key=lambda n: model_results[n]["cv_metrics_05"]["auc"])
    best_model = fitted_models[best_name]
    best_cv_auc = model_results[best_name]["cv_metrics_05"]["auc"]
    best_test_auc = model_results[best_name]["test_metrics_05"]["auc"]
    best_thr = model_results[best_name]["oof_tuned_threshold"]

    ens_cv_auc = model_results["Ensemble"]["cv_metrics_05"]["auc"]
    ensemble_beat_best_single = bool(
        ens_cv_auc > max(
            model_results[n]["cv_metrics_05"]["auc"]
            for n in candidates
            if n != "Ensemble"
        )
    )

    print(f"\nBest model (selected by CV AUC): {best_name}")
    print(f"  CV AUC={best_cv_auc:.4f} | Test AUC={best_test_auc:.4f} | OOF tuned thr={best_thr:.4f}")
    print(f"  Ensemble beat best single model (CV AUC): {ensemble_beat_best_single}")

    # ── Save trained best model + metadata via joblib ─────────────────────────
    joblib.dump(best_model, BEST_MODEL_JOBLIB)
    model_meta = {
        "best_model": best_name,
        "features": features,
        "oof_tuned_threshold": best_thr,
        "cv_auc": best_cv_auc,
        "test_auc": best_test_auc,
        "random_seed": RANDOM_SEED,
        "git_commit": get_git_hash(),
        "saved_at": datetime.datetime.now().isoformat(),
    }
    with open(BEST_MODEL_META_JSON, "w") as fh:
        json.dump(model_meta, fh, indent=2)

    # ── Write logs (including composite video_ids for row-order verification) ─
    composite_ids = [
        f"{v}::{m}"
        for v, m in zip(df[ID_COL].astype(str), df["manipulation_type"].astype(str))
    ]
    log = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "git_commit": get_git_hash(),
        "random_seed": RANDOM_SEED,
        "n_folds": CV_FOLDS,
        "split_strategy": "connected_component_actor_disjoint_StratifiedGroupKFold",
        "features_used": features,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "video_ids": composite_ids,
        "train_idx": [int(i) for i in train_idx],
        "test_idx": [int(i) for i in test_idx],
        "leakage_audit": leakage_report,
        "class_imbalance_ratio": round(scale_pos, 4),
        "positive_class_prevalence_test": round(float(y_test.mean()), 4),
        "selection_criterion": "cv_roc_auc",
        "best_model": best_name,
        "best_cv_auc": best_cv_auc,
        "best_test_auc": best_test_auc,
        "best_oof_threshold": best_thr,
        "ensemble_beat_best_single_cv": ensemble_beat_best_single,
        "rf_params": RF_PARAMS,
        "xgb_params": dict(XGB_PARAMS, scale_pos_weight=round(scale_pos, 4)),
        "lgbm_params": LGBM_PARAMS,
        "models": model_results,
        "feature_ablation_cv": ablation,
        "rf_test_metrics": model_results["RandomForest"]["test_metrics_05"],
        "xgb_test_metrics": model_results["XGBoost"]["test_metrics_05"],
        "ensemble_test_metrics": model_results["Ensemble"]["test_metrics_05"],
        "rf_cv_auc": model_results["RandomForest"]["cv_metrics_05"]["auc"],
        "xgb_cv_auc": model_results["XGBoost"]["cv_metrics_05"]["auc"],
        "rf_best_params": {
            k: RF_PARAMS[k] for k in ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
        },
        "xgb_best_params": {
            k: XGB_PARAMS[k]
            for k in ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree")
        },
    }

    with open(PHASE4_MODELS_LOG, "w") as fh:
        json.dump(log, fh, indent=2)

    best_summary = {
        "best_model": best_name,
        "selection_criterion": "cv_roc_auc",
        "best_cv_auc": best_cv_auc,
        "best_test_auc": best_test_auc,
        "oof_tuned_threshold": best_thr,
        "ensemble_beat_best_single_cv": ensemble_beat_best_single,
        "all_cv_scores": {
            n: model_results[n]["cv_metrics_05"]["auc"] for n in candidates
        },
        "all_test_scores": {
            n: model_results[n]["test_metrics_05"]["auc"] for n in candidates
        },
        "features": features,
        "git_commit": get_git_hash(),
    }
    with open(PHASE4_BEST_MODEL, "w") as fh:
        json.dump(best_summary, fh, indent=2)

    print(f"\nSaved model: {BEST_MODEL_JOBLIB}")
    print(f"Saved logs : {PHASE4_MODELS_LOG}, {PHASE4_BEST_MODEL}")
    print("Phase 4 COMPLETE.")
    return log


if __name__ == "__main__":
    main()
