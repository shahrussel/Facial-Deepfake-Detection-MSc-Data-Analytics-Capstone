"""
src/models/evaluation.py

Evaluation metrics, calibration diagnostics (Brier score, ECE),
OOF threshold tuning, and bootstrap confidence intervals.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.config import BOOTSTRAP_CI, BOOTSTRAP_N_ITERS, RANDOM_SEED


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_pred_proba, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if not np.any(mask):
            continue
        acc_bin = float(np.mean(y_true[mask]))
        conf_bin = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "youden",
) -> float:
    """
    Find classification threshold on out-of-fold validation predictions.

    Supports:
        - "youden": maximizes TPR - FPR (equivalently balanced accuracy)
        - "f1_macro": maximizes macro-averaged F1
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_pred_proba, dtype=float)

    if metric == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        j = tpr - fpr
        best_idx = int(np.argmax(j))
        thr = float(thresholds[best_idx])
        return float(np.clip(thr, 0.01, 0.99))

    if metric == "f1_macro":
        candidates = np.linspace(0.05, 0.95, 181)
        best_thr, best_val = 0.5, -1.0
        for thr in candidates:
            y_pred = (y_prob >= thr).astype(int)
            val = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            if val > best_val:
                best_val = val
                best_thr = float(thr)
        return best_thr

    raise ValueError(f"Unknown threshold metric: {metric!r}")


def compute_binary_metrics(
    y_true,
    y_pred_proba,
    threshold: float = 0.5,
) -> dict:
    """Compute comprehensive binary classification & calibration metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float)

    if y_true.shape[0] != y_pred_proba.shape[0]:
        raise ValueError("y_true and y_pred_proba must have the same length")

    y_pred = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    try:
        auc_val = float(roc_auc_score(y_true, y_pred_proba))
    except ValueError:
        auc_val = float("nan")

    try:
        pr_auc_val = float(average_precision_score(y_true, y_pred_proba))
    except ValueError:
        pr_auc_val = float("nan")

    return {
        "threshold": round(float(threshold), 4),
        "auc": auc_val,
        "pr_auc": pr_auc_val,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "specificity": specificity,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_pred_proba)),
        "ece": expected_calibration_error(y_true, y_pred_proba),
        "confusion_matrix": cm.tolist(),
    }


def _bootstrap_once(y_true, y_pred_proba, rng, threshold: float):
    n = len(y_true)
    idx = rng.integers(0, n, size=n)
    return compute_binary_metrics(y_true[idx], y_pred_proba[idx], threshold=threshold)


def bootstrap_confidence_intervals(
    y_true,
    y_pred_proba,
    n_iters: int = BOOTSTRAP_N_ITERS,
    ci_percent: int = BOOTSTRAP_CI,
    threshold: float = 0.5,
    seed: int = RANDOM_SEED,
) -> dict:
    """Bootstrap test metrics to obtain mean and percentile confidence intervals."""
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float)

    rng = np.random.default_rng(seed)

    metric_names = [
        "auc", "pr_auc", "balanced_accuracy", "specificity",
        "recall", "precision", "f1", "f1_macro", "brier",
    ]
    collected = {m: [] for m in metric_names}

    for _ in range(n_iters):
        m = _bootstrap_once(y_true, y_pred_proba, rng, threshold=threshold)
        for name in metric_names:
            collected[name].append(m[name])

    lower_q = (100 - ci_percent) / 2
    upper_q = 100 - lower_q

    summary = {}
    for name in metric_names:
        vals = np.asarray(collected[name], dtype=float)
        summary[name] = {
            "mean": round(float(np.nanmean(vals)), 4),
            "lower": round(float(np.nanpercentile(vals, lower_q)), 4),
            "upper": round(float(np.nanpercentile(vals, upper_q)), 4),
        }

    return summary
