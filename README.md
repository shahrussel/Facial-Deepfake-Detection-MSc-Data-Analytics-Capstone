# Facial Deepfake Detection — Interpretable Stage-1 CPU Pre-Filter

**MSc Data Analytics · CCT College Dublin · 2026**
**Author:** Russel Prashant Shah · **Supervisor:** Kislay Raj

---

## Executive Summary

A CPU-only, actor-disjoint pipeline testing whether three video-level facial geometry features (`lm_ratio_var`, `ear_std`, `ear_min`) can detect deepfakes on heavily compressed **FaceForensics++ c40** videos (1,000 clips: 800 fake, 200 real).

- **Bottom line:** Discrimination is **modest** (best actor-disjoint test ROC-AUC **0.6863**, 95% CI **0.59–0.77**). This is **not** standalone forensic accuracy.
- **Practical framing (Stage-1 Triage):** At ~33 ms/frame on CPU, the model functions as a cheap, interpretable **Stage-1 pre-filter** that auto-clears low-risk clips and routes suspicious videos to expensive Stage-2 GPU detectors or human review. The interactive **Stage-1 Triage Simulator** in `app.py` models review-queue size, precision/recall, and expected cost across realistic base rates (0.5%–50%) using the real OOF/test curves.

---

## System Architecture

```text
Raw Video (.mp4)
   │
   ▼
CPU Feature Extractor (src/features/video_extractor.py)
   ├─ dlib_68 (exact training parity)  ──► Valid for scoring
   ├─ mediapipe_facemesh (approx.)     ──► Scored with cross-backend note
   └─ opencv_haar_fallback             ──► BLOCKED in strict mode (no eye landmarks)
   │
   ▼
Actor-Disjoint Split & Leak-Free Selection (src/data/loading.py, src/features/selection.py)
   ├─ Union-Find connected-component actor grouping (0 actor / 0 video overlap)
   └─ Train-fold Mann-Whitney U + BH FDR + Cohen's d + Spearman pruning (3/24 features)
   │
   ▼
Stage-1 Classifier + Calibration (src/phase4_models.py, src/models/evaluation.py)
   ├─ Selected strictly by 5-fold grouped CV ROC-AUC (LogisticRegression: CV 0.6941)
   └─ OOF threshold tuning (thr = 0.5247) + cost-sensitive Stage-1 triage (src/models/triage.py)
   │
   ▼
Stage-2 Escalation (GPU detector / human review for flagged clips)
```

---

## Canonical Results (Actor-Disjoint Test Set, n = 200)

*Test split: 160 fake (80%) · 40 real (20%) · `video_id_overlap = 0` · `actor_id_overlap = 0`.*
Accuracy is **not** a primary metric: predicting `fake` for every clip achieves **80.0% accuracy** and **0.8889 F1**.

| Model | CV AUC | Test AUC (95% CI) | PR-AUC | Brier | ECE | Bal. Acc @0.50 | Tuned Thr (OOF) | Bal. Acc @Tuned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyMajority | 0.5000 | 0.5000 | 0.8000 | 0.2000 | 0.2000 | 0.5000 | 0.50 | 0.5000 |
| **LogisticRegression** | **0.6941** | **0.6863** (0.59–0.77) | **0.8966** | 0.2197 | 0.2595 | 0.5781 | 0.52 | 0.6062 |
| RandomForest | 0.6739 | 0.6622 (0.57–0.75) | 0.8877 | 0.2107 | 0.2354 | **0.6219** | 0.56 | **0.6250** |
| XGBoost | 0.6596 | 0.6277 (0.53–0.72) | 0.8707 | 0.2247 | 0.2603 | 0.5687 | 0.53 | 0.6031 |
| XGBoostCalibrated | 0.6710 | 0.6268 (0.53–0.73) | 0.8639 | **0.1544** | **0.0133** | 0.5000 | 0.79 | 0.5688 |
| LightGBM | 0.6387 | 0.6354 (0.53–0.73) | 0.8707 | 0.2220 | 0.2324 | 0.5781 | 0.57 | 0.6062 |
| Soft-Voting Ensemble | 0.6591 | 0.6495 (0.55–0.74) | 0.8792 | 0.2167 | 0.2414 | 0.5813 | 0.55 | 0.6156 |

**Key findings:**
1. **Simple wins:** `LogisticRegression` leads on both grouped CV (`0.6941`) and actor-disjoint test ROC-AUC (`0.6863`).
2. **Soft voting did not help:** Ensemble CV AUC (`0.6591`) trailed both `LogisticRegression` and `RandomForest`.
3. **Calibration vs. threshold:** Sigmoid calibration cuts XGBoost Brier (`0.2247 → 0.1544`) and ECE (`0.2603 → 0.0133`). Under 80% fake prevalence, calibrated probabilities cluster near `0.80`, so `thr = 0.50` collapses to the majority class while OOF tuning recovers `thr = 0.79`.

---

## Feature Selection & Ablation (Train Split Only)

24 non-confound features were screened strictly on the 800-video training split (frame-count columns excluded). Three survived and were selected in **5/5** grouped CV folds:

| Feature | Train Cohen's *d* | BH *p*-value | RF SHAP (prob) | XGB SHAP (log-odds) |
|---|---:|---:|---:|---:|
| `lm_ratio_var` | 0.5638 | 1.34e-12 | 0.09318 | 0.38070 |
| `ear_std` | 0.4651 | 5.80e-06 | 0.03996 | 0.07733 |
| `ear_min` | 0.2722 | 7.40e-03 | 0.03766 | 0.10938 |

*RF SHAP is in probability space; XGBoost `pred_contribs` is in log-odds space (compare rankings, not raw magnitudes).*
*Confound check:* Spearman |*r*| vs. `total_frames` is low (`lm_ratio_var: 0.002`, `ear_min: 0.049`, `ear_std: -0.099`).

| Feature Set (5-Fold Grouped CV, RF) | # Features | CV AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| `validated_3` (train-selected) | 3 | 0.6739 | 0.8926 | 0.2131 |
| `nested_inside_fold_selection` | dynamic | 0.6739 | 0.8926 | 0.2131 |
| `shap_top8` | 8 | 0.6838 | 0.8990 | 0.2093 |
| `non_confound_24` | 24 | 0.6899 | 0.9001 | 0.2103 |
| `all_27_with_confounds` | 27 | 0.7004 | 0.9017 | 0.2081 |

---

## Generalisation, Robustness & Failure Modes

### Why 3 Eye-Geometry Features Miss `FaceSwap` and `NeuralTextures`

Actor-disjoint test set (`thr = 0.5247`, n = 200) and Leave-One-Manipulation-Out (LOMO, internal to FF++ c40):

| Manipulation Type | n | Test Error | FP / FN | Mean P(fake) | LOMO AUC | Mechanistic Reason |
|---|---:|---:|---:|---:|---:|---|
| `original` | 40 | 50.0% | 20 / 0 | 0.470 | — | Natural blinking & head motion overlap with weak fake signal |
| `Deepfakes` | 40 | 17.5% | 0 / 7 | 0.602 | 0.7812 ± 0.0450 | Full-face autoencoder distorts blink cadence & face proportions |
| `Face2Face` | 40 | 22.5% | 0 / 9 | 0.577 | 0.7087 ± 0.0202 | Dense 3D reenactment shifts global geometry variance |
| `NeuralTextures` | 40 | **37.5%** | 0 / 15 | 0.534 | 0.6250 ± 0.0144 | Synthesizes mainly mouth/lower-face texture; eyes stay mostly intact |
| `FaceSwap` | 40 | **37.5%** | 0 / 15 | 0.524 | 0.5916 ± 0.0209 | 3D warp aligns directly to target 68-point landmarks; artefacts live in seams/lighting |

### Compression & Feature-Noise Stress Tests

- **Gaussian feature noise (RF, synthetic proxy):** AUC degrades gradually from **0.6622** (clean) to **0.5648** (2.0× SD).
- **Real H.264 CRF re-compression (`ffmpeg`, 15 demo clips):** Mean CPU latency **32.6 ms/frame**, face detection rate **0.978** across demo clips, and **1.000** face detection stability across CRF 23, 30, 40, and 45 (`reports/figures/ffmpeg_crf_stress.png`).

---

## Landmark Backend Parity & Strict Mode

The saved model (`models/best_model.joblib`) was trained on **68-point `dlib`** facial landmarks. To prevent silent train/inference feature skew:

1. **Exact training parity (`dlib_68`):** Install `dlib==19.24.6`, download `shape_predictor_68_face_landmarks.dat`, and set `DEEPFAKE_SHAPE_PREDICTOR=/path/to/shape_predictor_68_face_landmarks.dat`.
2. **Approximate CPU landmark backend (`mediapipe_facemesh`):** Install a MediaPipe version exposing `mp.solutions.face_mesh` (e.g., `pip install "mediapipe<0.10.30"`). Minor coordinate shift vs. `dlib` is flagged automatically.
3. **Strict-mode guard (`strict=True`):** `opencv_haar_fallback` only detects a square face bounding box (`ear_std = 0.0`, `ear_min = 0.0`). Both `src/features/video_extractor.py` (when `strict=True`), `app.py` (strict mode enabled by default), and `src/phase6g_external_eval_template.py` block invalid Haar scoring instead of silently passing it off as `dlib`-equivalent features.

---

## External Benchmarking (Celeb-DF v2 / DFDC)

All metrics above are internal to FaceForensics++ c40. To benchmark external datasets zero-shot (zero refitting, same extractor, same AUC / PR-AUC / Brier / ECE diagnostics):

```bash
# Dry-run contract & backend check
python -m src.phase6g_external_eval_template \
    --dataset celeb-df-v2 \
    --manifest /path/to/celeb_df_v2_manifest.csv \
    --dry-run

# Full evaluation from a directory with real/ and fake/ subdirectories
python -m src.phase6g_external_eval_template \
    --dataset dfdc \
    --data-dir /path/to/dfdc_eval \
    --output-json logs/phase6g_dfdc_eval.json \
    --output-csv logs/phase6g_dfdc_features.csv
```

---

## Limitations

1. **Modest ceiling:** Test ROC-AUC ~0.686 is insufficient for standalone or high-stakes deployment.
2. **Narrow feature set:** Three eye/geometry scalars cannot detect mouth-only neural textures or blending-boundary seams.
3. **No demographic fairness audit:** FaceForensics++ lacks demographic labels (skin tone, age, gender presentation); disparate impact could not be evaluated.
4. **Single benchmark:** External generalisation on DFDC / Celeb-DF v2 is unverified until run via `src/phase6g_external_eval_template.py`.
5. **Small real test sample:** 40 real clips in the test split yield wide 95% confidence intervals (`0.59–0.77`).

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS only (for XGBoost/LightGBM OpenMP):
# brew install libomp

# Run full leak-free pipeline (uses committed feature CSV; no raw videos needed)
python -m src.phase3_statistical_validation
python -m src.phase4_models
python -m src.phase5_shap
python -m src.phase6a_holdout
python -m src.phase6b_compression_stress
python -m src.phase6c_roc_curves
python -m src.phase6d_eda
python -m src.build_summary

# Lint & test
ruff check src/data src/features src/models src/utils tests app.py src/phase3_statistical_validation.py src/phase4_models.py src/phase5_shap.py src/phase6a_holdout.py src/phase6b_compression_stress.py src/phase6c_roc_curves.py src/phase6d_eda.py src/phase6e_ffmpeg_stress.py src/phase6f_failure_analysis.py src/phase6g_external_eval_template.py src/build_summary.py
PYTHONPATH=. pytest -v

# Launch interactive Streamlit app (Benchmark, Stage-1 Triage Simulator, Live MP4, Failure Modes)
streamlit run app.py
```

See `Dockerfile` for containerized deployment.

---

## Citation

> Shah, R. P. (2026). *Interpretable CPU-Only Deepfake Detection Using Engineered Video-Level Features on FaceForensics++ c40.* MSc Data Analytics Dissertation, CCT College Dublin.
