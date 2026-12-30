"""
src/features/selection.py

Leak-free statistical feature selector usable inside scikit-learn Pipelines.

Fits Shapiro-Wilk normality checks, Mann-Whitney U tests, Benjamini-Hochberg
FDR correction, Cohen's d effect-size filtering, and Spearman collinearity
pruning strictly on the training fold passed to fit(X, y).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, shapiro
from sklearn.base import BaseEstimator, TransformerMixin
from statsmodels.stats.multitest import multipletests

from src.utils.config import COHEN_D_MIN, P_THRESHOLD, SPEARMAN_CUT


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute pooled-SD Cohen's d between two 1D samples."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled_std = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled_std == 0:
        return 0.0
    return float(abs((np.mean(a) - np.mean(b)) / pooled_std))


class StatisticalFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible feature selector implementing the thesis statistical
    pipeline strictly on training data to prevent data leakage.
    """

    def __init__(
        self,
        p_threshold: float = P_THRESHOLD,
        cohen_d_min: float = COHEN_D_MIN,
        spearman_cut: float = SPEARMAN_CUT,
        feature_names: Optional[list[str]] = None,
        min_features: int = 1,
    ) -> None:
        self.p_threshold = p_threshold
        self.cohen_d_min = cohen_d_min
        self.spearman_cut = spearman_cut
        self.feature_names = feature_names
        self.min_features = min_features

    def _to_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        arr = np.asarray(X, dtype=float)
        names = (
            list(self.feature_names)
            if self.feature_names is not None
            else [f"f{i}" for i in range(arr.shape[1])]
        )
        return pd.DataFrame(arr, columns=names)

    def fit(self, X, y):
        df = self._to_dataframe(X)
        y_arr = np.asarray(y).astype(int)
        cols = list(df.columns)

        self.feature_names_in_ = np.array(cols)
        self.medians_ = df.median(axis=0).to_dict()
        df = df.fillna(self.medians_)

        real = df.loc[y_arr == 0]
        fake = df.loc[y_arr == 1]

        rows = []
        for col in cols:
            r_vals = real[col].to_numpy(dtype=float)
            f_vals = fake[col].to_numpy(dtype=float)

            # Shapiro-Wilk supports up to 5000 samples cleanly
            try:
                _, sw_p_r = shapiro(r_vals[:5000])
            except Exception:
                sw_p_r = 0.0
            try:
                _, sw_p_f = shapiro(f_vals[:5000])
            except Exception:
                sw_p_f = 0.0

            both_normal = bool(sw_p_r >= self.p_threshold and sw_p_f >= self.p_threshold)
            mw_stat, mw_p = mannwhitneyu(r_vals, f_vals, alternative="two-sided")
            d = cohens_d(r_vals, f_vals)

            rows.append({
                "feature": col,
                "sw_p_real": round(float(sw_p_r), 6),
                "sw_p_fake": round(float(sw_p_f), 6),
                "both_normal": both_normal,
                "mw_stat": round(float(mw_stat), 2),
                "mw_p": float(mw_p),
                "cohens_d": round(float(d), 4),
                "retain_naive": bool(mw_p < self.p_threshold and d >= self.cohen_d_min),
            })

        stats_df = pd.DataFrame(rows)
        reject_bh, p_bh, _, _ = multipletests(
            stats_df["mw_p"].to_numpy(), alpha=self.p_threshold, method="fdr_bh"
        )
        stats_df["mw_p_bh_corrected"] = p_bh
        stats_df["retain_bh"] = reject_bh & (stats_df["cohens_d"] >= self.cohen_d_min)

        retained = stats_df.loc[stats_df["retain_bh"], "feature"].tolist()

        # Fallback if a very small fold yields too few surviving features
        if len(retained) < self.min_features:
            retained = (
                stats_df.sort_values("cohens_d", ascending=False)["feature"]
                .head(self.min_features)
                .tolist()
            )

        # Spearman collinearity pruning (drop lower Cohen's d feature in pair)
        collinear_pairs = []
        to_drop: set[str] = set()
        if len(retained) > 1:
            corr = df[retained].corr(method="spearman").abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            d_map = dict(zip(stats_df["feature"], stats_df["cohens_d"]))
            for col in upper.columns:
                for row in upper.index:
                    val = upper.loc[row, col]
                    if pd.notna(val) and val > self.spearman_cut:
                        collinear_pairs.append({
                            "feature_a": row,
                            "feature_b": col,
                            "spearman_r": round(float(val), 4),
                        })
                        drop_target = row if d_map[row] <= d_map[col] else col
                        to_drop.add(drop_target)

        selected = [f for f in retained if f not in to_drop]
        if not selected:
            selected = [retained[0]]

        self.stats_df_ = stats_df
        self.collinear_pairs_ = collinear_pairs
        self.collinear_dropped_ = sorted(to_drop)
        self.selected_features_ = selected
        self.selected_indices_ = [cols.index(f) for f in selected]
        return self

    def transform(self, X):
        df = self._to_dataframe(X).fillna(self.medians_)
        return df.iloc[:, self.selected_indices_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.selected_features_)
