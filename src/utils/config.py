"""
src/utils/config.py

Single source of truth for all paths, constants, and hyperparameters.
No absolute paths. Every path resolves from PROJECT_ROOT or an env var.

On a machine with raw FaceForensics++ videos:
    export DEEPFAKE_DATA_ROOT=/path/to/deepfake-data
    export DEEPFAKE_SHAPE_PREDICTOR=/path/to/shape_predictor_68_face_landmarks.dat

On any other machine (CSV-only mode, no raw data needed):
    leave both env vars unset — all modelling phases run from the committed CSV.
"""

from __future__ import annotations

import os
from pathlib import Path

# Project root: two levels up from this file (src/utils/config.py).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# External data root (raw videos, parquet, shape predictor).
# Falls back to PROJECT_ROOT/data so CSV-only machines work without any setup.
_env_data_root = os.environ.get("DEEPFAKE_DATA_ROOT")
DATA_ROOT: Path = Path(_env_data_root) if _env_data_root else PROJECT_ROOT / "data"

# ── Feature tables ────────────────────────────────────────────────────────────
FEATURE_TABLE_CSV: Path = (
    PROJECT_ROOT / "data" / "features" / "feature_table_augmented.csv"
)
FEATURE_TABLE_PARQUET: Path = (
    DATA_ROOT / "processed" / "parquet" / "feature_table_augmented.parquet"
)
DATASET_MANIFEST: Path = (
    PROJECT_ROOT / "data" / "features" / "dataset_manifest.json"
)

# ── dlib shape predictor ──────────────────────────────────────────────────────
_env_sp = os.environ.get("DEEPFAKE_SHAPE_PREDICTOR")
SHAPE_PREDICTOR_PATH: Path = (
    Path(_env_sp)
    if _env_sp
    else DATA_ROOT / "shape_predictor_68_face_landmarks.dat"
)

# ── Metadata ──────────────────────────────────────────────────────────────────
METADATA_CSV: Path = DATA_ROOT / "metadata" / "metadata_ffpp.csv"

# ── Output directories (all relative to project root) ────────────────────────
REPORTS_DIR: Path   = PROJECT_ROOT / "reports"
FIGURES_DIR: Path   = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR: Path    = PROJECT_ROOT / "reports" / "tables"
LOGS_DIR: Path      = PROJECT_ROOT / "logs"
MODELS_DIR: Path    = PROJECT_ROOT / "models"
SPLITS_DIR: Path    = PROJECT_ROOT / "data" / "splits"

# ── Canonical artifacts ───────────────────────────────────────────────────────
PHASE3_SURVIVING_JSON: Path = LOGS_DIR / "phase3_surviving_features.json"
PHASE3_LOG_JSON: Path       = LOGS_DIR / "phase3_statistical_validation_log.json"
PHASE3_STATS_CSV: Path      = LOGS_DIR / "phase3_feature_stats_table.csv"
PHASE4_MODELS_LOG: Path     = LOGS_DIR / "phase4_models_log.json"
PHASE4_BEST_MODEL: Path     = LOGS_DIR / "phase4_best_model.json"
PHASE5_SHAP_LOG: Path       = LOGS_DIR / "phase5_shap_log.json"
PHASE6A_LOG: Path           = LOGS_DIR / "phase6a_holdout_log.json"
PHASE6B_LOG: Path           = LOGS_DIR / "phase6b_compression_log.json"
PHASE6C_LOG: Path           = LOGS_DIR / "phase6c_roc_log.json"
PHASE6D_LOG: Path           = LOGS_DIR / "phase6d_eda_log.json"
RESULTS_SUMMARY_JSON: Path  = LOGS_DIR / "results_summary.json"
BEST_MODEL_JOBLIB: Path     = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_JSON: Path  = MODELS_DIR / "best_model_metadata.json"

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED: int = 42

# ── Column roles ──────────────────────────────────────────────────────────────
LABEL_COL: str      = "class_label"
ID_COL: str         = "video_id"
GROUP_COL: str      = "manipulation_type"
POSITIVE_CLASS: str = "fake"

# ── Feature sets ──────────────────────────────────────────────────────────────
# Raw frame-count metadata columns that correlate with FF++ manipulation type.
CONFOUND_FEATURES: list[str] = [
    "total_frames", "frames_sampled", "frames_with_face",
]

# All 27 numeric predictor columns in feature_table_augmented.csv.
ALL_FEATURES: list[str] = [
    "total_frames", "frames_sampled", "frames_with_face", "face_detection_rate",
    "brightness_mean", "brightness_std", "brightness_min", "brightness_max",
    "optical_flow_mean", "optical_flow_std", "optical_flow_min", "optical_flow_max",
    "ear_mean", "ear_std", "ear_min", "ear_max",
    "landmark_disp_mean", "landmark_disp_std", "landmark_disp_min", "landmark_disp_max",
    "dct_low_mean", "dct_low_std", "dct_high_mean", "dct_high_std",
    "lm_ratio_var", "lm_face_asym", "lbp_chi_dist",
]

# 24 numeric features excluding frame-count confounds.
NON_CONFOUND_FEATURES: list[str] = [
    c for c in ALL_FEATURES if c not in CONFOUND_FEATURES
]

# 3 features that survived thesis Phase 3 statistical validation.
VALIDATED_FEATURES: list[str] = ["ear_std", "ear_min", "lm_ratio_var"]

# SHAP top-8 features (used in ablation).
SHAP_TOP8_FEATURES: list[str] = [
    "lm_ratio_var", "ear_std", "ear_min", "ear_max",
    "landmark_disp_mean", "optical_flow_std", "dct_high_std", "lm_face_asym",
]

# ── Statistical feature selection defaults ────────────────────────────────────
P_THRESHOLD: float  = 0.05
COHEN_D_MIN: float  = 0.20
SPEARMAN_CUT: float = 0.85

# ── ETL pipeline constants ────────────────────────────────────────────────────
FRAME_STEP: int = 5
MAX_FRAMES: int = 100
BATCH_SIZE: int = 50

# ── Default model hyperparameters ─────────────────────────────────────────────
# NOTE: scale_pos_weight = n_negative / n_positive = 200 / 800 = 0.25
# (Previous config incorrectly set this to 4.0.)
SCALE_POS_WEIGHT_DEFAULT: float = 0.25

RF_PARAMS: dict = {
    "n_estimators":     500,
    "max_depth":        3,
    "max_features":     "sqrt",
    "min_samples_leaf": 10,
    "class_weight":     "balanced",
    "random_state":     RANDOM_SEED,
}

XGB_PARAMS: dict = {
    "n_estimators":     100,
    "max_depth":        3,
    "learning_rate":    0.01,
    "subsample":        1.0,
    "colsample_bytree": 1.0,
    "eval_metric":      "logloss",
    "scale_pos_weight": SCALE_POS_WEIGHT_DEFAULT,
    "random_state":     RANDOM_SEED,
}

LGBM_PARAMS: dict = {
    "n_estimators":      100,
    "max_depth":         3,
    "learning_rate":     0.05,
    "min_child_samples": 15,
    "class_weight":      "balanced",
    "random_state":      RANDOM_SEED,
    "verbosity":         -1,
}

# ── Evaluation constants ──────────────────────────────────────────────────────
BOOTSTRAP_N_ITERS: int = 1000
BOOTSTRAP_CI: int      = 95
CV_FOLDS: int          = 5
TEST_SIZE: float       = 0.20

# ── Phase 6b robustness test constants ───────────────────────────────────────
NOISE_FRACTIONS: list[float] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
NOISE_TRIALS: int            = 20

# ── Ensure output dirs helper ────────────────────────────────────────────────
def ensure_dirs() -> None:
    for d in (FIGURES_DIR, TABLES_DIR, LOGS_DIR, MODELS_DIR, SPLITS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def validate_paths(raise_on_missing: bool = False) -> dict[str, bool]:
    """Check which key paths exist and return a {label: exists} dict."""
    checks: dict[str, bool] = {
        "FEATURE_TABLE_CSV":     FEATURE_TABLE_CSV.exists(),
        "DATASET_MANIFEST":      DATASET_MANIFEST.exists(),
        "LOGS_DIR":              LOGS_DIR.exists(),
        "PHASE4_LOG":            PHASE4_MODELS_LOG.exists(),
        "BEST_MODEL_JOBLIB":     BEST_MODEL_JOBLIB.exists(),
        "SHAPE_PREDICTOR":       SHAPE_PREDICTOR_PATH.exists(),
        "FEATURE_TABLE_PARQUET": FEATURE_TABLE_PARQUET.exists(),
        "METADATA_CSV":          METADATA_CSV.exists(),
    }

    for label, ok in checks.items():
        status = "OK     " if ok else "MISSING"
        print(f"  {status}  {label}")

    if raise_on_missing:
        critical = ["FEATURE_TABLE_CSV", "LOGS_DIR"]
        for label in critical:
            if not checks[label]:
                raise FileNotFoundError(
                    f"Critical path missing: {label}. "
                    "Clone the repo fully and ensure data/features/ is present."
                )

    return checks
