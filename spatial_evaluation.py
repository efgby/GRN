"""SVGRN-compatible evaluation for spot-specific TF-target scores."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_one_spot(scores: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Match the official SVGRN top-K, EPR and AUPRC-ratio definitions."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.int8).reshape(-1)
    if scores.shape != truth.shape:
        raise ValueError("scores and truth must have the same shape")
    positives = int(truth.sum())
    candidates = int(truth.size)
    if positives <= 0:
        raise ValueError("a spot must contain at least one positive truth edge")
    if candidates <= positives:
        raise ValueError("evaluation requires at least one negative candidate edge")

    # Official eval.py uses absolute score ranking and K=num_truth_edges.
    top_k = np.argsort(np.abs(scores))[::-1][:positives]
    tp = int(truth[top_k].sum())
    ep_rate = tp / positives
    epr = tp / ((positives ** 2) / candidates)

    auprc = float(average_precision_score(truth, scores))
    prevalence = float(truth.mean())
    auprc_ratio = auprc / prevalence
    auroc = float(roc_auc_score(truth, scores))
    return {
        "TP": float(tp),
        "EP_rate": float(ep_rate),
        "EPR": float(epr),
        "AUPRC": auprc,
        "AUPRC_Ratio": float(auprc_ratio),
        "AUROC": auroc,
    }


def evaluate_spots(scores: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Evaluate every spot independently and average, never pool truth edges."""
    scores = np.asarray(scores)
    truth = np.asarray(truth)
    if scores.ndim != 2 or truth.ndim != 2 or scores.shape != truth.shape:
        raise ValueError("scores and truth must both have shape [spots, candidate_edges]")
    rows = [evaluate_one_spot(pred, label) for pred, label in zip(scores, truth)]
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}
