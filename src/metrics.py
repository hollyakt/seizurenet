"""
Shared binary-classification metrics for seizure detection.

Centralizes the sensitivity / specificity / F1 / AUC computation that was
previously duplicated across baselines.py and compare_models.py. In the
clinical setting sensitivity (seizure recall) is the headline metric, so it is
computed explicitly alongside specificity rather than relying only on F1.
"""

from typing import Dict

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                   threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute clinical binary-classification metrics from probabilities.

    Args:
        y_true:    Ground-truth labels {0, 1}, shape [N].
        y_prob:    Predicted positive-class probabilities in [0, 1], shape [N].
        threshold: Decision threshold for hard predictions.

    Returns:
        Dict with sensitivity, specificity, f1, auc. AUC falls back to 0.0
        when only one class is present in y_true (undefined otherwise).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    preds = (y_prob > threshold).astype(int)

    tp = int(((preds == 1) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)

    both_classes = y_true.min() != y_true.max()
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if both_classes else 0.0,
    }


def aggregate_folds(per_fold: Dict[str, list]) -> Dict[str, Dict[str, float]]:
    """Reduce a {metric: [per-fold values]} dict to {metric: {mean, std}}."""
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k, v in per_fold.items()}
