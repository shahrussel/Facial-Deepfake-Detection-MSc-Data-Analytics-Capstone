"""
app.py — Facial Deepfake Detection Demo (v2 Actor-Disjoint, CPU-Only)

Reads all canonical metrics from logs/results_summary.json and loads the
persisted best model from models/best_model.joblib. Includes:
  - Actor-disjoint benchmark & calibration tables
  - Interactive Stage-1 Pre-Filter Cost-Sensitive Triage Simulator (real OOF/test curves)
  - Live MP4 analyzer with explicit strict-mode guard against Haar feature skew
  - Generalisation & H.264 CRF stress tests
  - SHAP explainability & visual failure-mode breakdown (why 3 eye-geometry features
    miss FaceSwap and NeuralTextures)
  - EU AI Act Model Card
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from src.data.loading import build_actor_groups, load_feature_table
from src.features.video_extractor import (
    LANDMARK_BACKEND_REQUIREMENTS,
    LandmarkBackendUnavailableError,
    extract_video_features_cpu,
    get_landmark_backend_status,
)
from src.models.triage import evaluate_triage_at_threshold, simulate_triage_curve
from src.utils.config import (
    BEST_MODEL_JOBLIB,
    BEST_MODEL_META_JSON,
    CV_FOLDS,
    FIGURES_DIR,
    GROUP_COL,
    LABEL_COL,
    LOGS_DIR,
    PHASE4_MODELS_LOG,
    POSITIVE_CLASS,
    PROJECT_ROOT,
    RESULTS_SUMMARY_JSON,
)

st.set_page_config(
    page_title="Deepfake Detection — v2 Interpretable Pipeline",
    page_icon="🔍",
    layout="wide",
)


@st.cache_data
def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@st.cache_resource
def load_persisted_model():
    if BEST_MODEL_JOBLIB.exists() and BEST_MODEL_META_JSON.exists():
        return joblib.load(BEST_MODEL_JOBLIB), json.loads(
            BEST_MODEL_META_JSON.read_text(encoding="utf-8")
        )
    return None, None


@st.cache_data
def load_csv_data() -> pd.DataFrame:
    return load_feature_table(from_csv=True)


@st.cache_data
def compute_real_oof_and_test_curves() -> dict | None:
    """Compute exact actor-disjoint test & 5-fold grouped OOF probabilities."""
    p4 = load_json_if_exists(PHASE4_MODELS_LOG)
    _model, _meta = load_persisted_model()
    if p4 is None or _model is None or _meta is None:
        return None

    full_df = load_csv_data()
    feats = list(_meta["features"])
    train_idx = np.asarray(p4["train_idx"], dtype=int)
    test_idx = np.asarray(p4["test_idx"], dtype=int)

    X_all = full_df[feats].to_numpy(dtype=float)
    y_all = (full_df[LABEL_COL].values == POSITIVE_CLASS).astype(int)

    # Exact persisted model predictions on the actor-disjoint test split (n=200)
    y_test = y_all[test_idx]
    p_test = _model.predict_proba(X_all[test_idx])[:, 1]

    # Exact 5-fold actor-disjoint OOF predictions on train split (n=800)
    df_train = full_df.iloc[train_idx].reset_index(drop=True)
    X_train = df_train[feats].to_numpy(dtype=float)
    y_train = (df_train[LABEL_COL].values == POSITIVE_CLASS).astype(int)
    groups_train = build_actor_groups(df_train)

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    oof_prob = np.zeros(len(df_train), dtype=float)
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS)
    for tr_f, va_f in cv.split(X_train, y_train, groups_train):
        est = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        )
        est.fit(X_train[tr_f], y_train[tr_f])
        oof_prob[va_f] = est.predict_proba(X_train[va_f])[:, 1]

    return {
        "y_test": y_test,
        "p_test": p_test,
        "y_oof": y_train,
        "p_oof": oof_prob,
        "test_idx": test_idx,
        "oof_threshold": float(_meta["oof_tuned_threshold"]),
        "model_name": str(_meta["best_model"]),
    }


summary = load_json_if_exists(RESULTS_SUMMARY_JSON)
failure = load_json_if_exists(LOGS_DIR / "failure_analysis.json")
ffmpeg_log = load_json_if_exists(LOGS_DIR / "phase6e_ffmpeg_stress_log.json")
model, model_meta = load_persisted_model()
df = load_csv_data()

st.sidebar.title("🔍 Deepfake Detector v2")
st.sidebar.caption("Actor-disjoint · Leak-free · CPU-only")
page = st.sidebar.radio(
    "Navigate",
    [
        "📊 Benchmark & Calibration",
        "🎯 Stage-1 Triage Simulator",
        "🎬 Live MP4 Analyzer",
        "🧪 Generalisation & Stress Tests",
        "🧠 SHAP & Failure Analysis",
        "📄 Model Card (EU AI Act)",
    ],
)
st.sidebar.warning(
    "Stage-1 pre-filter proof of concept only. ROC-AUC ≈ 0.686 is **not** suitable "
    "for standalone or high-stakes forensic decisions."
)

# ── PAGE 1: BENCHMARK & CALIBRATION ──────────────────────────────────────────
if page == "📊 Benchmark & Calibration":
    st.title("Actor-Disjoint Benchmark & Calibration Results")
    if not summary:
        st.error("Missing `logs/results_summary.json`. Run `python -m src.build_summary`.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model (CV AUC)", summary["best_model"], f"CV {summary['best_cv_auc']:.4f}")
    c2.metric("Test ROC-AUC", f"{summary['best_test_auc']:.4f}", "95% CI: 0.59–0.77")
    c3.metric("Identity Overlap", "0 actors / 0 IDs", "Union-Find grouped")
    c4.metric("Fold Stability", "5 / 5 folds", "ear_min, ear_std, lm_ratio_var")

    st.info(
        "**Why accuracy is de-emphasized:** With 80% fake videos in the test split, "
        "`DummyMajority` achieves **80.0% accuracy** and **0.8889 F1** by predicting `fake` every time."
    )

    rows = []
    for name, m in summary["models"].items():
        rows.append({
            "Model": name,
            "CV AUC": m["cv_auc"],
            "Test AUC": m["test_auc"],
            "PR-AUC": m["test_pr_auc"],
            "Brier": m["test_brier"],
            "ECE": m["test_ece"],
            "Bal. Acc @0.50": m["test_bal_acc_05"],
            "Tuned Thr (OOF)": m["oof_tuned_threshold"],
            "Bal. Acc @Tuned": m["test_bal_acc_tuned"],
        })
    st.subheader("Model Comparison (Actor-Disjoint Test Set, n = 200)")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Feature-Set Ablation (5-Fold Grouped CV, RandomForest)")
    ab_rows = [
        {"Feature Set": k, **v} for k, v in summary["feature_ablation_cv"].items()
    ]
    st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    for col, fname, caption in [
        (col_a, "roc_curves_all_models.png", "ROC Curves (Actor-Disjoint Test Split)"),
        (col_b, "calibration_curves_all_models.png", "Reliability / Calibration Curves"),
    ]:
        p = FIGURES_DIR / fname
        if p.exists():
            col.image(str(p), caption=caption, use_container_width=True)

# ── PAGE 2: STAGE-1 PRE-FILTER COST-SENSITIVE TRIAGE SIMULATOR ───────────────
elif page == "🎯 Stage-1 Triage Simulator":
    st.title("Stage-1 Pre-Filter Cost-Sensitive Triage Simulator")
    st.markdown(
        "A lightweight CPU model (ROC-AUC **0.6863**) cannot make standalone forensic verdicts, "
        "but can act as a **Stage-1 pre-filter** that auto-clears low-risk clips and routes "
        "suspicious videos to expensive **Stage-2 GPU detectors or human reviewers**. "
        "Adjust deployment volume, base rate, and FN vs. FP costs below to inspect the real "
        "operating-point tradeoff."
    )

    curves = compute_real_oof_and_test_curves()
    if curves is None:
        st.error("Missing Phase 4 logs or persisted model. Run `python -m src.phase4_models` first.")
        st.stop()

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        curve_source = st.radio(
            "Empirical Operating Curve",
            [
                "Actor-Disjoint Test (n=200, AUC=0.6863)",
                "5-Fold Grouped OOF (n=800, AUC=0.6941)",
            ],
            help="TPR(t) and FPR(t) are taken directly from real FF++ c40 predictions.",
        )
        n_videos = st.slider(
            "Incoming Daily Video Volume",
            min_value=1_000,
            max_value=100_000,
            value=10_000,
            step=1_000,
        )
    with ctrl2:
        base_rate_pct = st.slider(
            "Deployment Deepfake Base Rate (%)",
            min_value=0.5,
            max_value=50.0,
            value=5.0,
            step=0.5,
            help="FF++ c40 test prevalence is 80%; real-world platforms typically see 0.5%–10%.",
        )
        cost_fn = st.slider(
            "False Negative Cost (Missed Deepfake)",
            min_value=1.0,
            max_value=50.0,
            value=10.0,
            step=1.0,
        )
    with ctrl3:
        cost_fp = st.slider(
            "False Positive Cost (Stage-2 GPU / Human Review)",
            min_value=0.5,
            max_value=20.0,
            value=1.0,
            step=0.5,
        )
        manual_override = st.checkbox("Compare against a custom threshold", value=False)
        custom_thr = st.slider(
            "Custom Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(curves["oof_threshold"]),
            step=0.01,
            disabled=not manual_override,
        )

    use_test = curve_source.startswith("Actor-Disjoint Test")
    y_eval = curves["y_test"] if use_test else curves["y_oof"]
    p_eval = curves["p_test"] if use_test else curves["p_oof"]

    sim = simulate_triage_curve(
        y_true=y_eval,
        y_prob=p_eval,
        n_videos=n_videos,
        base_rate=base_rate_pct / 100.0,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )
    opt = sim["optimal"]
    youden_pt = evaluate_triage_at_threshold(
        y_eval, p_eval, curves["oof_threshold"], n_videos, base_rate_pct / 100.0, cost_fn, cost_fp
    )
    active_pt = (
        evaluate_triage_at_threshold(
            y_eval, p_eval, custom_thr, n_videos, base_rate_pct / 100.0, cost_fn, cost_fp
        )
        if manual_override
        else opt
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Optimal Threshold t*",
        f"{opt['threshold']:.2f}",
        f"Youden OOF: {curves['oof_threshold']:.2f}",
    )
    k2.metric(
        "Stage-2 Review Queue",
        f"{active_pt['review_queue']:,.0f} clips",
        f"{active_pt['review_queue_pct']:.1f}% of volume",
    )
    k3.metric(
        "Recall (Deepfakes Caught)",
        f"{active_pt['tpr_recall']*100:.1f}%",
        f"{active_pt['expected_fn']:,.0f} missed / day",
    )
    k4.metric(
        "Precision (PPV @ Base Rate)",
        f"{active_pt['precision_ppv']*100:.1f}%",
        f"Base rate: {base_rate_pct:.1f}%",
    )
    k5.metric(
        "Expected Daily Cost",
        f"{active_pt['expected_cost']:,.0f}",
        f"Saves {sim['cost_savings_vs_best_trivial']:,.0f} vs best trivial",
    )

    df_curve = pd.DataFrame(sim["curve"])
    ch1, ch2 = st.columns(2)

    with ch1:
        fig_cost = go.Figure()
        fig_cost.add_trace(
            go.Scatter(
                x=df_curve["threshold"],
                y=df_curve["expected_cost"],
                mode="lines",
                name="Expected Total Cost",
                line={"color": "#01696f", "width": 2.5},
            )
        )
        fig_cost.add_vline(
            x=opt["threshold"],
            line_dash="dash",
            line_color="#964219",
            annotation_text=f"Optimal t*={opt['threshold']:.2f}",
        )
        fig_cost.add_vline(
            x=curves["oof_threshold"],
            line_dash="dot",
            line_color="#555555",
            annotation_text=f"OOF Youden={curves['oof_threshold']:.2f}",
            annotation_position="bottom right",
        )
        fig_cost.update_layout(
            title="Expected Total Cost vs. Decision Threshold",
            xaxis_title="Decision Threshold P(fake)",
            yaxis_title="Expected Daily Cost (Cost Units)",
            height=380,
            margin={"l": 20, "r": 20, "t": 45, "b": 20},
        )
        st.plotly_chart(fig_cost, use_container_width=True)

    with ch2:
        fig_q = go.Figure()
        fig_q.add_trace(
            go.Scatter(
                x=df_curve["threshold"],
                y=df_curve["review_queue_pct"],
                mode="lines",
                name="Stage-2 Queue (% of Volume)",
                line={"color": "#964219", "width": 2.5},
            )
        )
        fig_q.add_trace(
            go.Scatter(
                x=df_curve["threshold"],
                y=df_curve["tpr_recall"] * 100.0,
                mode="lines",
                name="Deepfake Recall (%)",
                line={"color": "#01696f", "width": 2.5},
            )
        )
        fig_q.add_vline(
            x=opt["threshold"],
            line_dash="dash",
            line_color="#333333",
            annotation_text=f"t*={opt['threshold']:.2f}",
        )
        fig_q.update_layout(
            title="Stage-2 Queue Size & Recall vs. Threshold",
            xaxis_title="Decision Threshold P(fake)",
            yaxis_title="Percentage (%)",
            yaxis_range=[0, 105],
            height=380,
            margin={"l": 20, "r": 20, "t": 45, "b": 20},
        )
        st.plotly_chart(fig_q, use_container_width=True)

    st.subheader("Policy Comparison")
    comp_rows = [
        {
            "Policy": f"Cost-Optimal Stage-1 Triage (t* = {opt['threshold']:.2f})",
            "Stage-2 Queue": f"{opt['review_queue']:,.0f} ({opt['review_queue_pct']:.1f}%)",
            "Recall": f"{opt['tpr_recall']*100:.1f}%",
            "Precision (PPV)": f"{opt['precision_ppv']*100:.1f}%",
            "Missed Deepfakes (FN)": f"{opt['expected_fn']:,.1f}",
            "False Alarms (FP)": f"{opt['expected_fp']:,.1f}",
            "Expected Cost": f"{opt['expected_cost']:,.1f}",
        },
        {
            "Policy": f"Default OOF Youden (t = {curves['oof_threshold']:.2f})",
            "Stage-2 Queue": f"{youden_pt['review_queue']:,.0f} ({youden_pt['review_queue_pct']:.1f}%)",
            "Recall": f"{youden_pt['tpr_recall']*100:.1f}%",
            "Precision (PPV)": f"{youden_pt['precision_ppv']*100:.1f}%",
            "Missed Deepfakes (FN)": f"{youden_pt['expected_fn']:,.1f}",
            "False Alarms (FP)": f"{youden_pt['expected_fp']:,.1f}",
            "Expected Cost": f"{youden_pt['expected_cost']:,.1f}",
        },
        {
            "Policy": sim["baseline_full_review"]["policy"],
            "Stage-2 Queue": f"{sim['baseline_full_review']['review_queue']:,.0f} (100.0%)",
            "Recall": "100.0%",
            "Precision (PPV)": f"{base_rate_pct:.1f}%",
            "Missed Deepfakes (FN)": "0.0",
            "False Alarms (FP)": f"{sim['baseline_full_review']['expected_fp']:,.1f}",
            "Expected Cost": f"{sim['baseline_full_review']['expected_cost']:,.1f}",
        },
        {
            "Policy": sim["baseline_no_filter"]["policy"],
            "Stage-2 Queue": "0 (0.0%)",
            "Recall": "0.0%",
            "Precision (PPV)": "0.0%",
            "Missed Deepfakes (FN)": f"{sim['baseline_no_filter']['expected_fn']:,.1f}",
            "False Alarms (FP)": "0.0",
            "Expected Cost": f"{sim['baseline_no_filter']['expected_cost']:,.1f}",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.caption(
        "Methodological note: TPR(t) and FPR(t) are taken directly from the FF++ c40 empirical "
        "predictions and projected via Bayes' rule onto the chosen base rate. Real-world "
        "deployment requires validating class-conditional score stability on external datasets "
        "(see `src/phase6g_external_eval_template.py`)."
    )

# ── PAGE 3: LIVE MP4 ANALYZER ────────────────────────────────────────────────
elif page == "🎬 Live MP4 Analyzer":
    st.title("Live MP4 Upload & CPU Feature Extraction")
    st.caption(
        "Runs `src/features/video_extractor.py` on CPU and scores valid landmark features "
        "with the persisted v2 model (`models/best_model.joblib`)."
    )

    if model is None or model_meta is None:
        st.error("Persisted model not found. Run `python -m src.phase4_models` first.")
        st.stop()

    backend_status = get_landmark_backend_status()
    if not backend_status["landmarks_available"]:
        st.error(
            "**Landmark backend unavailable (`opencv_haar_fallback` only).** "
            "The persisted model was trained on `dlib` 68-point facial landmarks (`ear_std`, `ear_min`, "
            "`lm_ratio_var`). OpenCV Haar cascades cannot measure eye landmarks (`ear_std = 0`, "
            "`ear_min = 0`), so **model scoring is blocked in strict mode** to prevent silent "
            "train/inference feature skew."
        )
        with st.expander("How to enable valid facial landmark extraction"):
            st.code(LANDMARK_BACKEND_REQUIREMENTS, language="text")
    elif backend_status["training_parity"] == "approx_mediapipe_468":
        st.warning(backend_status["feature_skew_warning"])
    else:
        st.success(
            f"Active backend: **`{backend_status['preferred_backend']}`** "
            "(exact 68-point dlib training parity)."
        )

    strict_mode = st.checkbox(
        "Strict landmark mode (block scoring when dlib / MediaPipe landmarks are unavailable)",
        value=True,
        help="Recommended. Uncheck only to inspect non-landmark boundary/DCT/latency features via Haar fallback.",
    )

    uploaded = st.file_uploader("Upload a short MP4 video clip", type=["mp4", "mov", "avi"])
    sample_btn = st.button("Or test a sample demo video (004.mp4)")

    video_path_to_run: Path | None = None

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_file.write(uploaded.read())
            tmp_file.flush()
            video_path_to_run = Path(tmp_file.name)
    elif sample_btn:
        cand = PROJECT_ROOT / "demo_videos" / "real" / "004.mp4"
        if cand.exists():
            video_path_to_run = cand
        else:
            st.warning("Sample video not found in `demo_videos/real/004.mp4`.")

    if video_path_to_run is not None:
        try:
            with st.spinner("Extracting facial & boundary features on CPU..."):
                feats = extract_video_features_cpu(
                    video_path_to_run,
                    frame_step=5,
                    max_frames=60,
                    strict=strict_mode,
                )
        except LandmarkBackendUnavailableError as exc:
            st.error(f"Blocked by strict landmark mode:\n\n{exc}")
            st.stop()

        model_feats = model_meta["features"]
        thr = float(model_meta["oof_tuned_threshold"])

        if not feats["inference_reliable"]:
            st.error(feats["feature_skew_warning"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prediction", "BLOCKED (Feature Skew)")
            c2.metric("Training Parity", feats["training_parity"])
            c3.metric("Face Detection Rate", f"{feats['face_detection_rate']*100:.1f}%")
            c4.metric("CPU Latency", f"{feats['latency_ms_per_frame']:.1f} ms/frame", feats["backend"])
            st.info(
                "Exploratory non-landmark features (boundary color/sharpness, DCT high-frequency "
                "energy, brightness, and CPU latency) are shown below. Canonical eye-geometry "
                "features (`ear_std`, `ear_min`, `lm_ratio_var`) are NOT valid for scoring."
            )
        else:
            X = np.array([[feats[c] for c in model_feats]], dtype=float)
            prob_fake = float(model.predict_proba(X)[0, 1])
            pred_label = "ESCALATE TO STAGE-2 (weak signal)" if prob_fake >= thr else "LOW-RISK / CLEAR (weak signal)"

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Stage-1 Triage", pred_label)
            c2.metric("P(fake)", f"{prob_fake:.3f}", f"threshold = {thr:.2f}")
            c3.metric("Face Detection Rate", f"{feats['face_detection_rate']*100:.1f}%")
            c4.metric("CPU Latency", f"{feats['latency_ms_per_frame']:.1f} ms/frame", feats["backend"])

            if feats.get("feature_skew_warning"):
                st.warning(feats["feature_skew_warning"])

            st.info(
                "Reminder: This model was trained on dlib-extracted FaceForensics++ c40 features "
                "(test AUC 0.6863). Treat live predictions as Stage-1 triage exploration only."
            )

        st.subheader("Extracted Features (Canonical + Extended Phase 3)")
        st.json(feats)

# ── PAGE 4: GENERALISATION & STRESS TESTS ────────────────────────────────────
elif page == "🧪 Generalisation & Stress Tests":
    st.title("Generalisation & Compression Robustness")

    col1, col2 = st.columns(2)
    lomo_fig = FIGURES_DIR / "holdout_by_type.png"
    noise_fig = FIGURES_DIR / "compression_stress_auc_curve.png"
    if lomo_fig.exists():
        col1.image(str(lomo_fig), caption="Actor-Disjoint LOMO (FF++ c40 internal)", use_container_width=True)
    if noise_fig.exists():
        col2.image(str(noise_fig), caption="Gaussian Feature-Noise Stress Test (proxy)", use_container_width=True)

    st.subheader("Real H.264 CRF Re-Compression Stress Test (ffmpeg)")
    if ffmpeg_log:
        st.caption(
            f"Backend: `{ffmpeg_log['backend']}` · "
            f"Mean CPU latency: **{ffmpeg_log['mean_latency_ms_per_frame']} ms/frame** · "
            f"Transcoded clips per CRF: **{ffmpeg_log['n_demo_clips_transcoded_per_crf']}**"
        )
        st.dataframe(pd.DataFrame(ffmpeg_log["crf_summary"]), use_container_width=True, hide_index=True)
        crf_fig = FIGURES_DIR / "ffmpeg_crf_stress.png"
        if crf_fig.exists():
            st.image(str(crf_fig), caption="Real H.264 CRF Drift & Detector Stability", use_container_width=True)
    else:
        st.info("Run `python -m src.phase6e_ffmpeg_stress` to generate real H.264 CRF results.")

    st.subheader("External Dataset Evaluation Scaffold (Celeb-DF v2 / DFDC)")
    st.markdown(
        "All results above are internal to FaceForensics++ c40. To benchmark external datasets "
        "with the exact same feature extractor, strict landmark check, and calibration metrics "
        "(AUC, PR-AUC, Brier, ECE) without refitting, run:"
    )
    st.code(
        "python -m src.phase6g_external_eval_template \\\n"
        "    --dataset celeb-df-v2 \\\n"
        "    --data-dir /path/to/celeb_df_v2_eval \\\n"
        "    --output-json logs/phase6g_celeb_df_v2.json",
        language="bash",
    )

# ── PAGE 5: SHAP & FAILURE ANALYSIS ──────────────────────────────────────────
elif page == "🧠 SHAP & Failure Analysis":
    st.title("SHAP Explainability & Visual Failure-Mode Breakdown")
    st.caption(
        "RF SHAP values are in **probability space**; XGBoost native `pred_contribs` "
        "are in **log-odds margin space**. Compare rankings rather than raw magnitudes."
    )
    c1, c2 = st.columns(2)
    for col, fname, cap in [
        (c1, "shap_rf_summary.png", "RF SHAP Summary (probability space)"),
        (c2, "shap_xgb_summary.png", "XGB SHAP Summary (log-odds space)"),
    ]:
        p = FIGURES_DIR / fname
        if p.exists():
            col.image(str(p), caption=cap, use_container_width=True)

    st.divider()
    st.subheader("Why 3 Eye-Geometry Features Miss `FaceSwap` and `NeuralTextures`")
    st.markdown(
        "The model relies solely on **`lm_ratio_var`**, **`ear_std`**, and **`ear_min`** "
        "(eye-aperture dynamics and global face-proportion variance). That creates a predictable "
        "blind spot across FF++ manipulation families:"
    )

    mechanisms_df = pd.DataFrame([
        {
            "Manipulation": "Deepfakes",
            "Test FN Rate": "17.5% (7/40)",
            "LOMO AUC": "0.7812",
            "What It Modifies": "Full-face autoencoder synthesis",
            "Why 3 Eye-Geometry Features Succeed / Fail": "Autoencoder decoding frequently distorts blink cadence (EAR) and global facial geometry.",
            "Missing Stage-2 Signal": "Blending seam & temporal flicker",
        },
        {
            "Manipulation": "Face2Face",
            "Test FN Rate": "22.5% (9/40)",
            "LOMO AUC": "0.7087",
            "What It Modifies": "Dense 3D expression reenactment",
            "Why 3 Eye-Geometry Features Succeed / Fail": "Expression transfer alters global face aspect ratios and eyelid motion variance.",
            "Missing Stage-2 Signal": "Inner-mouth & teeth texture",
        },
        {
            "Manipulation": "NeuralTextures",
            "Test FN Rate": "37.5% (15/40)",
            "LOMO AUC": "0.6250",
            "What It Modifies": "Learned neural texture mainly in mouth / lower face",
            "Why 3 Eye-Geometry Features Succeed / Fail": "Leaves the eyes and upper-face geometry mostly intact — EAR and face ratio closely match authentic clips.",
            "Missing Stage-2 Signal": "Mouth-region frequency / texture & lip-sync cues",
        },
        {
            "Manipulation": "FaceSwap",
            "Test FN Rate": "37.5% (15/40)",
            "LOMO AUC": "0.5916",
            "What It Modifies": "3D graphics landmark-aligned face warping",
            "Why 3 Eye-Geometry Features Succeed / Fail": "Explicitly warps the source face onto the target's 68-point landmarks, preserving eye-opening and macro geometry.",
            "Missing Stage-2 Signal": "Boundary colour/lighting seams & high-frequency noise",
        },
    ])
    st.dataframe(mechanisms_df, use_container_width=True, hide_index=True)

    v1, v2 = st.columns(2)
    with v1:
        if failure and summary:
            lomo_map = summary.get("holdout_lomo", {}).get("by_type", {})
            plot_rows = []
            for mt in ("Deepfakes", "Face2Face", "NeuralTextures", "FaceSwap"):
                if mt in failure["by_manipulation_type"]:
                    row = failure["by_manipulation_type"][mt]
                    plot_rows.append({
                        "Manipulation": mt,
                        "FN Rate (%)": round(row["error_rate"] * 100.0, 1),
                        "LOMO AUC (%)": round(lomo_map.get(mt, {}).get("auc", 0.0) * 100.0, 1),
                        "Mean P(fake)": row["mean_pred_prob"],
                    })
            df_fm = pd.DataFrame(plot_rows)
            fig_fm = go.Figure()
            fig_fm.add_trace(
                go.Bar(
                    name="Test False Negative Rate (%)",
                    x=df_fm["Manipulation"],
                    y=df_fm["FN Rate (%)"],
                    marker_color=["#01696f", "#01696f", "#964219", "#964219"],
                    text=[f"{v:.1f}%" for v in df_fm["FN Rate (%)"]],
                    textposition="outside",
                )
            )
            fig_fm.add_trace(
                go.Scatter(
                    name="LOMO ROC-AUC (×100)",
                    x=df_fm["Manipulation"],
                    y=df_fm["LOMO AUC (%)"],
                    mode="lines+markers",
                    line={"color": "#222222", "width": 2.5},
                )
            )
            fig_fm.update_layout(
                title="FN Rate vs. LOMO AUC Across Manipulation Families",
                yaxis_title="Percentage (%)",
                yaxis_range=[0, 95],
                height=380,
                legend={"orientation": "h", "y": -0.2},
                margin={"l": 20, "r": 20, "t": 45, "b": 40},
            )
            st.plotly_chart(fig_fm, use_container_width=True)

    with v2:
        feat_choice = st.selectbox(
            "Inspect real FF++ c40 feature overlap with `original`",
            ["lm_ratio_var", "ear_std", "ear_min"],
            index=0,
        )
        order_types = ["original", "FaceSwap", "NeuralTextures", "Face2Face", "Deepfakes"]
        df_plot = df[df[GROUP_COL].isin(order_types)].copy()
        fig_dist = px.box(
            df_plot,
            x=GROUP_COL,
            y=feat_choice,
            category_orders={GROUP_COL: order_types},
            color=GROUP_COL,
            color_discrete_map={
                "original": "#555555",
                "FaceSwap": "#964219",
                "NeuralTextures": "#c45b28",
                "Face2Face": "#2a8c82",
                "Deepfakes": "#01696f",
            },
            points=False,
            title=f"Distribution of `{feat_choice}` (Notice FaceSwap/NeuralTextures ≈ original)",
        )
        fig_dist.update_layout(
            showlegend=False,
            xaxis_title="Manipulation Type",
            height=340,
            margin={"l": 20, "r": 20, "t": 45, "b": 20},
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    if failure:
        with st.expander("Full Failure-Mode Table (Actor-Disjoint Test Set, n = 200)"):
            fa_rows = [{"Manipulation": k, **v} for k, v in failure["by_manipulation_type"].items()]
            st.dataframe(pd.DataFrame(fa_rows), use_container_width=True, hide_index=True)
            st.write(failure["key_takeaway"])
    else:
        st.info("Run `python -m src.phase6f_failure_analysis` to generate failure analysis.")

# ── PAGE 6: MODEL CARD ───────────────────────────────────────────────────────
elif page == "📄 Model Card (EU AI Act)":
    st.title("Model Card — Interpretable CPU-Only Deepfake Detector (v2)")
    st.caption("Structured with EU AI Act Article 13 transparency considerations.")
    if summary:
        st.markdown(f"""
- **Selected model:** `{summary['best_model']}` (chosen by 5-fold actor-disjoint CV ROC-AUC: `{summary['best_cv_auc']:.4f}`)
- **Test ROC-AUC:** `{summary['best_test_auc']:.4f}` (95% CI: `0.59–0.77`) · **OOF threshold:** `{summary['best_oof_threshold']:.4f}`
- **Inputs:** `{', '.join(summary['selected_features'])}` (requires `dlib_68` for exact parity or `mediapipe_facemesh` for approximate landmarks; `opencv_haar_fallback` is blocked in strict mode)
- **Intended use:** Academic proof-of-concept and **Stage-1 CPU pre-filter / triage** under heavy compression (FaceForensics++ c40).
- **Out-of-scope uses:** Standalone forensic, legal, journalism, or high-stakes automated decisions.
- **Known failure modes:** High false-negative rates (`37.5%`) on `FaceSwap` (landmark-aligned 3D warp) and `NeuralTextures` (mouth-focused texture synthesis).
- **Fairness limitation:** FaceForensics++ lacks demographic labels (skin tone, age, gender presentation); disparate impact could not be audited.
- **Dataset scope:** Internal to FaceForensics++ c40 only; external generalisation (DFDC, Celeb-DF v2) is unverified (benchmarking scaffold provided in `src/phase6g_external_eval_template.py`).
""")
    else:
        st.info("Run `python -m src.build_summary` to populate model summary details.")
