"""
src/data/loading.py

Data loading, connected-component actor grouping, and leak-free split utilities.
All paths resolve exclusively through src/utils/config.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.config import (
    ALL_FEATURES,
    FEATURE_TABLE_CSV,
    FEATURE_TABLE_PARQUET,
    ID_COL,
    LABEL_COL,
    PHASE4_MODELS_LOG,
    POSITIVE_CLASS,
    RANDOM_SEED,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)

PHASE4_LOG_PATH: Path = PHASE4_MODELS_LOG


# ── Connected-component actor grouping (Union-Find) ───────────────────────────
def extract_actor_ids(video_id: str) -> tuple[str, ...]:
    """
    Parse FaceForensics++ video_id into normalized 3-digit actor ID(s).

    Examples:
        "4"       -> ("004",)
        "004"     -> ("004",)
        "004_982" -> ("004", "982")
    """
    raw = str(video_id).replace(".mp4", "").strip()
    parts = [p.strip().zfill(3) for p in raw.split("_") if p.strip()]
    if not parts:
        raise ValueError(f"Could not parse actor ID(s) from video_id={video_id!r}")
    return tuple(parts)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic root ordering
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_actor_groups(df: pd.DataFrame, id_col: str = ID_COL) -> np.ndarray:
    """
    Assign each row to a connected component over all actor IDs appearing in
    video_id pairs (e.g., '004_982' links actor '004' and actor '982').

    Guarantees that if two rows share ANY source or target actor ID, they
    receive the exact same group label and can never be split across train/test.
    """
    uf = _UnionFind()
    row_actors: list[tuple[str, ...]] = []
    for vid in df[id_col].astype(str):
        actors = extract_actor_ids(vid)
        row_actors.append(actors)
        first = actors[0]
        uf.find(first)
        for other in actors[1:]:
            uf.union(first, other)

    return np.array([f"comp_{uf.find(actors[0])}" for actors in row_actors])


def verify_no_identity_leakage(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    id_col: str = ID_COL,
) -> dict[str, int]:
    """
    Assert zero actor/video-ID overlap between train_idx and test_idx.

    Raises AssertionError if ANY normalized actor ID (source OR target) or
    raw video_id overlaps across the split.
    """
    train_ids = set(df.iloc[train_idx][id_col].astype(str))
    test_ids = set(df.iloc[test_idx][id_col].astype(str))
    id_overlap = train_ids & test_ids

    train_actors: set[str] = set()
    for vid in train_ids:
        train_actors.update(extract_actor_ids(vid))

    test_actors: set[str] = set()
    for vid in test_ids:
        test_actors.update(extract_actor_ids(vid))

    actor_overlap = train_actors & test_actors

    if id_overlap or actor_overlap:
        raise AssertionError(
            f"Identity leakage detected! "
            f"video_id overlap={len(id_overlap)} (e.g. {sorted(id_overlap)[:5]}), "
            f"actor_id overlap={len(actor_overlap)} (e.g. {sorted(actor_overlap)[:5]})"
        )

    return {
        "n_train_rows": int(len(train_idx)),
        "n_test_rows": int(len(test_idx)),
        "n_train_actors": int(len(train_actors)),
        "n_test_actors": int(len(test_actors)),
        "video_id_overlap": 0,
        "actor_id_overlap": 0,
    }


def make_grouped_train_test_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    id_col: str = ID_COL,
    label_col: str = LABEL_COL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a deterministic, actor-disjoint stratified train/test split using
    connected-component grouping + StratifiedGroupKFold.

    Returns (train_idx, test_idx, groups).
    """
    groups = build_actor_groups(df, id_col=id_col)
    y = (df[label_col].values == POSITIVE_CLASS).astype(int)
    n_splits = max(2, int(round(1.0 / test_size)))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    target_pos_rate = float(y.mean())

    best_split = None
    best_score = float("inf")
    for tr_idx, te_idx in sgkf.split(df, y, groups):
        size_err = abs(len(te_idx) / len(df) - test_size)
        rate_err = abs(float(y[te_idx].mean()) - target_pos_rate)
        score = size_err + rate_err
        if score < best_score:
            best_score = score
            best_split = (tr_idx, te_idx)

    assert best_split is not None
    train_idx, test_idx = best_split
    verify_no_identity_leakage(df, train_idx, test_idx, id_col=id_col)
    return train_idx, test_idx, groups


# ── Loading helpers ───────────────────────────────────────────────────────────
def load_feature_table(from_csv: bool = True) -> pd.DataFrame:
    """Load the augmented feature table from committed CSV or external Parquet."""
    if from_csv:
        if not FEATURE_TABLE_CSV.exists():
            raise FileNotFoundError(
                f"Feature CSV not found: {FEATURE_TABLE_CSV}\n"
                "Ensure the repository is cloned correctly."
            )
        df = pd.read_csv(FEATURE_TABLE_CSV)
        logger.info("Loaded feature table from CSV: %s  shape=%s", FEATURE_TABLE_CSV, df.shape)
    else:
        if not FEATURE_TABLE_PARQUET.exists():
            raise FileNotFoundError(
                f"Parquet not found: {FEATURE_TABLE_PARQUET}\n"
                "Set DEEPFAKE_DATA_ROOT or use from_csv=True."
            )
        import pyarrow.parquet as pq
        df = pq.read_table(FEATURE_TABLE_PARQUET).to_pandas()
        logger.info("Loaded feature table from Parquet: %s  shape=%s", FEATURE_TABLE_PARQUET, df.shape)

    required = {ID_COL, "manipulation_type", LABEL_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Feature table missing required columns: {missing}")

    return df


def load_phase4_indices(
    log_path: Path = PHASE4_LOG_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Read train/test positional row indices from the Phase 4 log."""
    if not log_path.exists():
        raise FileNotFoundError(f"Phase 4 log not found: {log_path}")

    with open(log_path, "r") as f:
        payload = json.load(f)

    train_idx = payload.get("train_idx")
    test_idx = payload.get("test_idx")
    if train_idx is None or test_idx is None:
        raise ValueError(f"train_idx or test_idx missing from {log_path}")

    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def _verify_row_order(df: pd.DataFrame, log_path: Path = PHASE4_LOG_PATH) -> None:
    """Verify video_id + manipulation_type row order against Phase 4 log."""
    with open(log_path, "r") as f:
        payload = json.load(f)

    recorded_ids = payload.get("video_ids")
    if recorded_ids is None:
        logger.warning("Phase 4 log lacks 'video_ids'; row order cannot be verified.")
        return

    current_ids = [
        f"{v}::{m}"
        for v, m in zip(df[ID_COL].astype(str), df["manipulation_type"].astype(str))
    ]
    # Support both plain video_id list and composite video_id::manipulation_type list
    if recorded_ids and "::" not in str(recorded_ids[0]):
        current_ids = df[ID_COL].astype(str).tolist()

    if current_ids != [str(x) for x in recorded_ids]:
        mismatches = sum(a != b for a, b in zip(current_ids, recorded_ids))
        raise ValueError(
            f"Row order mismatch ({mismatches} positions) between feature table and Phase 4 log."
        )


def build_phase4_split(
    feature_columns: Optional[list[str]] = None,
    from_csv: bool = True,
    verify_order: bool = True,
    log_path: Path = PHASE4_LOG_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_test, y_test) using the saved Phase 4 split."""
    df = load_feature_table(from_csv=from_csv)
    train_idx, test_idx = load_phase4_indices(log_path=log_path)

    if verify_order:
        _verify_row_order(df, log_path=log_path)

    if feature_columns is None:
        feature_columns = ALL_FEATURES

    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Requested feature columns not in table: {missing_cols}")

    X = df[feature_columns].to_numpy(dtype=float)
    y = (df[LABEL_COL].values == POSITIVE_CLASS).astype(int)

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
