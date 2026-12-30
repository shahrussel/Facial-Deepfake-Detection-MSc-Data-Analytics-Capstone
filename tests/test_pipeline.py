"""
Automated test suite for the Facial Deepfake Detection v2 pipeline.

Verifies:
  - Feature table schema & zero missing values
  - Connected-component actor grouping prevents ALL source/target ID leakage
  - Leak-free StatisticalFeatureSelector behaves properly inside sklearn pipelines
  - Evaluation & calibration metrics are mathematically sound
  - Config integrity (scale_pos_weight, no hardcoded VM paths)
  - Persisted best model loads cleanly and returns valid probabilities
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pytest

from src.data.loading import (
    build_actor_groups,
    extract_actor_ids,
    load_feature_table,
    make_grouped_train_test_split,
    verify_no_identity_leakage,
)
from src.features.selection import StatisticalFeatureSelector
from src.models.evaluation import (
    compute_binary_metrics,
    expected_calibration_error,
    find_optimal_threshold,
)
from src.utils.config import (
    ALL_FEATURES,
    BEST_MODEL_JOBLIB,
    BEST_MODEL_META_JSON,
    NON_CONFOUND_FEATURES,
    PHASE4_MODELS_LOG,
    PROJECT_ROOT,
    SCALE_POS_WEIGHT_DEFAULT,
    VALIDATED_FEATURES,
)


def test_config_scale_pos_weight():
    """scale_pos_weight must be n_real / n_fake = 200/800 = 0.25 (not inverted 4.0)."""
    assert SCALE_POS_WEIGHT_DEFAULT == pytest.approx(0.25, abs=1e-6)


def test_no_hardcoded_vm_paths_in_modeling_scripts():
    """Ensure modeling/analysis phase scripts do not hardcode /home/hduser."""
    scripts = [
        "src/phase3_statistical_validation.py",
        "src/phase4_models.py",
        "src/phase5_shap.py",
        "src/phase6a_holdout.py",
        "src/phase6b_compression_stress.py",
        "src/phase6c_roc_curves.py",
        "src/phase6d_eda.py",
    ]
    for rel in scripts:
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "/home/hduser" not in text, f"Found hardcoded /home/hduser path in {rel}"


def test_feature_table_schema_and_no_nans():
    df = load_feature_table(from_csv=True)
    assert len(df) == 1000
    assert df["class_label"].value_counts().to_dict() == {"fake": 800, "real": 200}
    for col in ALL_FEATURES:
        assert col in df.columns, f"Missing column: {col}"
    assert int(df[ALL_FEATURES].isna().sum().sum()) == 0


def test_extract_actor_ids():
    assert extract_actor_ids("4") == ("004",)
    assert extract_actor_ids("004.mp4") == ("004",)
    assert extract_actor_ids("004_982") == ("004", "982")


def test_connected_component_grouping_and_zero_leakage():
    df = load_feature_table(from_csv=True)
    groups = build_actor_groups(df)
    assert len(groups) == len(df)

    tr_idx, te_idx, _ = make_grouped_train_test_split(df, test_size=0.2, random_state=42)
    report = verify_no_identity_leakage(df, tr_idx, te_idx)
    assert report["video_id_overlap"] == 0
    assert report["actor_id_overlap"] == 0

    # Negative test: verify_no_identity_leakage must catch deliberate overlap
    bad_te = np.concatenate([te_idx[:5], tr_idx[:1]])
    with pytest.raises(AssertionError, match="Identity leakage detected"):
        verify_no_identity_leakage(df, tr_idx, bad_te)


def test_saved_phase4_split_has_zero_leakage():
    if not PHASE4_MODELS_LOG.exists():
        pytest.skip("phase4_models_log.json not generated yet")
    df = load_feature_table(from_csv=True)
    payload = json.loads(PHASE4_MODELS_LOG.read_text(encoding="utf-8"))
    tr_idx = np.array(payload["train_idx"], dtype=int)
    te_idx = np.array(payload["test_idx"], dtype=int)
    report = verify_no_identity_leakage(df, tr_idx, te_idx)
    assert report["actor_id_overlap"] == 0
    assert report["video_id_overlap"] == 0


def test_statistical_feature_selector_leak_free():
    df = load_feature_table(from_csv=True)
    y = (df["class_label"].values == "fake").astype(int)
    tr_idx, te_idx, _ = make_grouped_train_test_split(df, test_size=0.2, random_state=42)

    sel = StatisticalFeatureSelector(feature_names=NON_CONFOUND_FEATURES)
    sel.fit(df.iloc[tr_idx][NON_CONFOUND_FEATURES], y[tr_idx])

    X_tr_out = sel.transform(df.iloc[tr_idx][NON_CONFOUND_FEATURES])
    X_te_out = sel.transform(df.iloc[te_idx][NON_CONFOUND_FEATURES])

    assert X_tr_out.shape[1] >= 1
    assert X_tr_out.shape[1] == X_te_out.shape[1]
    assert list(sel.get_feature_names_out()) == sel.selected_features_


def test_evaluation_and_calibration_metrics():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    assert m["auc"] == pytest.approx(1.0)
    assert m["balanced_accuracy"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert 0.0 <= m["brier"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert expected_calibration_error(y_true, y_true.astype(float)) == pytest.approx(0.0)
    thr = find_optimal_threshold(y_true, y_prob, metric="youden")
    assert 0.01 <= thr <= 0.99


def test_persisted_model_loads_and_predicts():
    if not BEST_MODEL_JOBLIB.exists() or not BEST_MODEL_META_JSON.exists():
        pytest.skip("best_model.joblib not generated yet")
    model = joblib.load(BEST_MODEL_JOBLIB)
    meta = json.loads(BEST_MODEL_META_JSON.read_text(encoding="utf-8"))
    feats = meta.get("features", VALIDATED_FEATURES)

    df = load_feature_table(from_csv=True)
    X_sample = df[feats].iloc[:10].to_numpy(dtype=float)
    probs = model.predict_proba(X_sample)[:, 1]
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_readme_and_dockerfile_exist():
    assert (PROJECT_ROOT / "README.md").exists()
    assert (PROJECT_ROOT / "Dockerfile").exists()
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "demographic" in readme.lower()


def test_video_extractor_on_demo_clip():
    demo_clip = PROJECT_ROOT / "demo_videos" / "real" / "004.mp4"
    if not demo_clip.exists():
        pytest.skip("demo_videos/real/004.mp4 not present")
    from src.features.video_extractor import (
        LandmarkBackendUnavailableError,
        extract_video_features_cpu,
        get_landmark_backend_status,
    )

    status = get_landmark_backend_status()
    assert "preferred_backend" in status
    assert "landmarks_available" in status

    # Strict mode must explicitly forbid opencv_haar_fallback
    with pytest.raises(LandmarkBackendUnavailableError):
        extract_video_features_cpu(
            demo_clip, frame_step=15, max_frames=5, backend="opencv_haar_fallback", strict=True
        )

    # Non-strict Haar fallback must explicitly flag skew & unreliable inference
    with pytest.warns(UserWarning, match="TRAIN/INFERENCE FEATURE SKEW"):
        feats = extract_video_features_cpu(
            demo_clip, frame_step=15, max_frames=5, backend="opencv_haar_fallback", strict=False
        )
    for key in (
        "ear_std", "ear_min", "lm_ratio_var", "blink_count",
        "head_pose_jitter", "boundary_color_diff", "boundary_sharpness_ratio",
        "latency_ms_per_frame", "landmarks_available", "training_parity",
        "inference_reliable", "feature_skew_warning",
    ):
        assert key in feats
    assert feats["frames_sampled"] > 0
    assert feats["landmarks_available"] is False
    assert feats["inference_reliable"] is False
    assert feats["feature_skew_warning"] is not None


def test_triage_simulator_math():
    from src.models.triage import evaluate_triage_at_threshold, simulate_triage_curve

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    pt = evaluate_triage_at_threshold(
        y_true=y_true,
        y_prob=y_prob,
        threshold=0.5,
        n_videos=1000,
        base_rate=0.10,
        cost_fn=10.0,
        cost_fp=1.0,
    )
    assert pt["tpr_recall"] == pytest.approx(1.0)
    assert pt["fpr"] == pytest.approx(0.0)
    assert pt["precision_ppv"] == pytest.approx(1.0)
    assert pt["review_queue"] == pytest.approx(100.0)
    assert pt["expected_cost"] == pytest.approx(0.0)

    sim = simulate_triage_curve(
        y_true=y_true,
        y_prob=y_prob,
        n_videos=1000,
        base_rate=0.10,
        cost_fn=10.0,
        cost_fp=1.0,
    )
    assert sim["optimal"]["expected_cost"] == pytest.approx(0.0)
    assert sim["cost_savings_vs_best_trivial"] > 0.0
    assert len(sim["curve"]) == 99


def test_external_eval_cli_contract(tmp_path):
    from src.phase6g_external_eval_template import main as external_eval_main

    real_clip = PROJECT_ROOT / "demo_videos" / "real" / "004.mp4"
    fake_candidates = sorted((PROJECT_ROOT / "demo_videos" / "fake").rglob("*.mp4"))
    if not real_clip.exists() or not fake_candidates:
        pytest.skip("demo_videos/ clips not present")
    fake_clip = fake_candidates[0]

    manifest_csv = tmp_path / "external_manifest.csv"
    manifest_csv.write_text(
        f"video_path,label,manipulation_type\n{real_clip},real,original\n{fake_clip},fake,Deepfakes\n",
        encoding="utf-8",
    )

    # 1. Dry-run contract check succeeds without decoding videos
    dry_json = tmp_path / "dry_run.json"
    rc_dry = external_eval_main([
        "--dataset", "celeb-df-v2",
        "--manifest", str(manifest_csv),
        "--output-json", str(dry_json),
        "--dry-run",
    ])
    assert rc_dry == 0
    dry_payload = json.loads(dry_json.read_text(encoding="utf-8"))
    assert dry_payload["mode"] == "dry_run"
    assert dry_payload["dataset"] == "celeb-df-v2"
    assert dry_payload["n_videos"] == 2
    assert dry_payload["n_real"] == 1
    assert dry_payload["n_fake"] == 1

    # 2. Strict mode refuses opencv_haar_fallback with exit code 2
    rc_strict = external_eval_main([
        "--dataset", "dfdc",
        "--manifest", str(manifest_csv),
        "--backend", "opencv_haar_fallback",
        "--output-json", str(tmp_path / "strict_fail.json"),
    ])
    assert rc_strict == 2

    # 3. End-to-end run with --allow-fallback produces full calibration & metric contract
    out_json = tmp_path / "eval_report.json"
    out_csv = tmp_path / "eval_features.csv"
    with pytest.warns(UserWarning, match="TRAIN/INFERENCE FEATURE SKEW"):
        rc_eval = external_eval_main([
            "--dataset", "celeb-df-v2",
            "--manifest", str(manifest_csv),
            "--backend", "opencv_haar_fallback",
            "--allow-fallback",
            "--frame-step", "20",
            "--max-frames", "3",
            "--bootstrap-iters", "0",
            "--output-json", str(out_json),
            "--output-csv", str(out_csv),
        ])
    assert rc_eval == 0
    assert out_csv.exists()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "evaluated"
    assert report["landmarks_available_all"] is False
    assert report["feature_skew_warning"] is not None
    for block in ("metrics_at_05", "metrics_at_oof_threshold"):
        for k in ("auc", "pr_auc", "brier", "ece", "balanced_accuracy", "confusion_matrix"):
            assert k in report[block]


def test_phase3_and_4_reports_present():
    fa_path = PROJECT_ROOT / "logs" / "failure_analysis.json"
    if not fa_path.exists():
        pytest.skip("failure_analysis.json not generated yet")
    fa = json.loads(fa_path.read_text(encoding="utf-8"))
    assert "by_manipulation_type" in fa
    assert "top_5_false_positives" in fa

    crf_path = PROJECT_ROOT / "logs" / "phase6e_ffmpeg_stress_log.json"
    if not crf_path.exists():
        pytest.skip("phase6e_ffmpeg_stress_log.json not generated yet")
    crf = json.loads(crf_path.read_text(encoding="utf-8"))
    assert len(crf["crf_summary"]) >= 1
