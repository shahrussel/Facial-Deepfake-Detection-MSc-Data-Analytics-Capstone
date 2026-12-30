"""
src/models/triage.py

Cost-sensitive Stage-1 pre-filter triage simulation using empirical OOF or
actor-disjoint test ROC operating points.

Because TPR(t) and FPR(t) are invariant to class prevalence shifts (under
class-conditional score stability), we can project real FF++ c40 operating
curves onto realistic deployment base rates (e.g., 1%–10% deepfakes instead
of FF++'s 80%) and asymmetric FN vs. FP costs.
"""

from __future__ import annotations

import numpy as np


def evaluate_triage_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_videos: int,
    base_rate: float,
    cost_fn: float,
    cost_fp: float,
) -> dict:
    """Project empirical TPR/FPR at `threshold` onto deployment volume & costs."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    pos_mask = y_true_arr == 1
    neg_mask = y_true_arr == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        raise ValueError("y_true must contain both positive (1) and negative (0) samples.")

    y_pred = (y_prob_arr >= threshold).astype(int)
    tpr = float(np.mean(y_pred[pos_mask] == 1))
    fpr = float(np.mean(y_pred[neg_mask] == 1))
    specificity = 1.0 - fpr

    n_fake = float(n_videos) * float(base_rate)
    n_real = float(n_videos) * (1.0 - float(base_rate))

    tp = n_fake * tpr
    fn = n_fake * (1.0 - tpr)
    fp = n_real * fpr
    tn = n_real * specificity

    review_queue = tp + fp
    auto_cleared = tn + fn
    precision = float(tp / review_queue) if review_queue > 1e-9 else 0.0
    expected_cost = float(cost_fn * fn + cost_fp * fp)

    return {
        "threshold": round(float(threshold), 4),
        "tpr_recall": round(tpr, 4),
        "fpr": round(fpr, 4),
        "specificity": round(specificity, 4),
        "precision_ppv": round(precision, 4),
        "expected_tp": round(tp, 1),
        "expected_fn": round(fn, 1),
        "expected_fp": round(fp, 1),
        "expected_tn": round(tn, 1),
        "review_queue": round(review_queue, 1),
        "review_queue_pct": round(100.0 * review_queue / max(1, n_videos), 2),
        "auto_cleared": round(auto_cleared, 1),
        "auto_cleared_pct": round(100.0 * auto_cleared / max(1, n_videos), 2),
        "expected_cost": round(expected_cost, 2),
    }


def simulate_triage_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_videos: int = 10_000,
    base_rate: float = 0.05,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    n_thresholds: int = 99,
) -> dict:
    """
    Sweep thresholds across [0.01, 0.99] using real empirical (y_true, y_prob)
    predictions to find the cost-minimizing Stage-1 triage operating point.
    """
    if n_videos <= 0:
        raise ValueError("n_videos must be positive.")
    if not (0.0 < base_rate < 1.0):
        raise ValueError("base_rate must be strictly between 0 and 1.")
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError("cost_fn and cost_fp must be non-negative.")

    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    curve = [
        evaluate_triage_at_threshold(
            y_true=y_true,
            y_prob=y_prob,
            threshold=float(thr),
            n_videos=n_videos,
            base_rate=base_rate,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )
        for thr in thresholds
    ]

    optimal = min(curve, key=lambda r: (r["expected_cost"], r["review_queue"]))

    n_fake = float(n_videos) * float(base_rate)
    n_real = float(n_videos) * (1.0 - float(base_rate))
    baseline_no_filter = {
        "policy": "Auto-clear all (no detector)",
        "review_queue": 0.0,
        "review_queue_pct": 0.0,
        "expected_fn": round(n_fake, 1),
        "expected_fp": 0.0,
        "expected_cost": round(float(cost_fn * n_fake), 2),
    }
    baseline_full_review = {
        "policy": "Escalate 100% to Stage-2 GPU/human",
        "review_queue": float(n_videos),
        "review_queue_pct": 100.0,
        "expected_fn": 0.0,
        "expected_fp": round(n_real, 1),
        "expected_cost": round(float(cost_fp * n_real), 2),
    }

    best_trivial_cost = min(baseline_no_filter["expected_cost"], baseline_full_review["expected_cost"])
    cost_savings_vs_trivial = round(best_trivial_cost - optimal["expected_cost"], 2)
    queue_reduction_pct = round(100.0 - optimal["review_queue_pct"], 2)

    return {
        "inputs": {
            "n_videos": int(n_videos),
            "base_rate": float(base_rate),
            "cost_fn": float(cost_fn),
            "cost_fp": float(cost_fp),
        },
        "optimal": optimal,
        "baseline_no_filter": baseline_no_filter,
        "baseline_full_review": baseline_full_review,
        "cost_savings_vs_best_trivial": cost_savings_vs_trivial,
        "queue_reduction_pct": queue_reduction_pct,
        "curve": curve,
    }
