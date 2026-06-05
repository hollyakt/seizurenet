"""Tests for the shared binary_metrics / aggregate_folds helpers."""

import numpy as np
import pytest

from metrics import binary_metrics, aggregate_folds


def test_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.9, 0.8])
    m = binary_metrics(y, prob)
    assert m["sensitivity"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["auc"] == pytest.approx(1.0)


def test_all_negative_predictions():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.4])  # all below threshold
    m = binary_metrics(y, prob)
    assert m["sensitivity"] == pytest.approx(0.0)   # missed every seizure
    assert m["specificity"] == pytest.approx(1.0)   # no false alarms


def test_auc_undefined_single_class():
    y = np.array([1, 1, 1])
    prob = np.array([0.6, 0.7, 0.8])
    m = binary_metrics(y, prob)
    assert m["auc"] == 0.0              # AUC undefined -> safe fallback


def test_threshold_shifts_predictions():
    y = np.array([0, 1])
    prob = np.array([0.4, 0.6])
    assert binary_metrics(y, prob, threshold=0.5)["sensitivity"] == pytest.approx(1.0)
    assert binary_metrics(y, prob, threshold=0.7)["sensitivity"] == pytest.approx(0.0)


def test_aggregate_folds():
    agg = aggregate_folds({"auc": [0.8, 1.0]})
    assert agg["auc"]["mean"] == 0.9
    assert np.isclose(agg["auc"]["std"], 0.1)
