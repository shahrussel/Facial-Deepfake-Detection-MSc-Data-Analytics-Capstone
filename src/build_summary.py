"""
src/build_summary.py

Generates logs/results_summary.json as the single source of truth for
README tables, model cards, and the Streamlit app.
"""

from __future__ import annotations

import datetime
import json

from src.utils.config import (
    PHASE3_LOG_JSON,
    PHASE4_MODELS_LOG,
    PHASE5_SHAP_LOG,
    PHASE6A_LOG,
    PHASE6B_LOG,
    PHASE6C_LOG,
    RESULTS_SUMMARY_JSON,
    ensure_dirs,
)


def main() -> dict:
    ensure_dirs()
    p3 = json.loads(PHASE3_LOG_JSON.read_text(encoding="utf-8"))
    p4 = json.loads(PHASE4_MODELS_LOG.read_text(encoding="utf-8"))
    p5 = json.loads(PHASE5_SHAP_LOG.read_text(encoding="utf-8"))
    p6a = json.loads(PHASE6A_LOG.read_text(encoding="utf-8"))
    p6b = json.loads(PHASE6B_LOG.read_text(encoding="utf-8"))
    p6c = json.loads(PHASE6C_LOG.read_text(encoding="utf-8"))

    summary = {
        "generated_at": datetime.datetime.now().isoformat(),
        "pipeline_version": "v2.0_actor_disjoint_leak_free",
        "split_strategy": p4["split_strategy"],
        "leakage_audit": p4["leakage_audit"],
        "selected_features": p4["features_used"],
        "fold_stability": p3["fold_stability"],
        "confound_spearman_corr": p3["confound_spearman_corr"],
        "selection_criterion": p4["selection_criterion"],
        "best_model": p4["best_model"],
        "best_cv_auc": p4["best_cv_auc"],
        "best_test_auc": p4["best_test_auc"],
        "best_oof_threshold": p4["best_oof_threshold"],
        "ensemble_beat_best_single_cv": p4["ensemble_beat_best_single_cv"],
        "positive_class_prevalence_test": p4["positive_class_prevalence_test"],
        "models": {
            name: {
                "cv_auc": data["cv_metrics_05"]["auc"],
                "test_auc": data["test_metrics_05"]["auc"],
                "test_pr_auc": data["test_metrics_05"]["pr_auc"],
                "test_brier": data["test_metrics_05"]["brier"],
                "test_ece": data["test_metrics_05"]["ece"],
                "test_bal_acc_05": data["test_metrics_05"]["balanced_accuracy"],
                "test_specificity_05": data["test_metrics_05"]["specificity"],
                "test_f1_05": data["test_metrics_05"]["f1"],
                "test_accuracy_05": data["test_metrics_05"]["accuracy"],
                "oof_tuned_threshold": data["oof_tuned_threshold"],
                "test_bal_acc_tuned": data["test_metrics_tuned"]["balanced_accuracy"],
                "test_specificity_tuned": data["test_metrics_tuned"]["specificity"],
                "test_recall_tuned": data["test_metrics_tuned"]["recall"],
                "test_f1_tuned": data["test_metrics_tuned"]["f1"],
                "auc_95ci": data["test_bootstrap_95ci"].get("auc"),
            }
            for name, data in p4["models"].items()
        },
        "feature_ablation_cv": p4["feature_ablation_cv"],
        "shap": {
            "top_feature": p5["top_shap_feature"],
            "rf_mean_abs_prob": p5["rf_mean_shap"],
            "xgb_mean_abs_log_odds": p5["xgb_mean_shap"],
        },
        "holdout_lomo": {
            "mean_auc": p6a["mean_holdout_auc"],
            "gap_vs_baseline": p6a["generalisation_gap"],
            "by_type": {
                r["held_out_type"]: {
                    "auc": r["auc"],
                    "auc_std": r["auc_std"],
                    "pr_auc": r["pr_auc"],
                    "balanced_accuracy": r["balanced_accuracy"],
                }
                for r in p6a["results"]
            },
        },
        "noise_stress": {
            "clean_auc": p6b["baseline_auc"],
            "max_noise_auc": p6b["stress_results"][-1]["mean_auc"],
            "max_noise_fraction": p6b["stress_results"][-1]["noise_fraction"],
        },
        "plots_phase6c": p6c["plots_saved"],
    }

    RESULTS_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {RESULTS_SUMMARY_JSON}")
    return summary


if __name__ == "__main__":
    main()
