"""Tests for the SeizureNet CNN forward/inference contract."""

import torch

from model import SeizureNet, count_parameters


def test_forward_output_shape():
    model = SeizureNet(n_channels=8)
    out = model(torch.randn(4, 8, 1024))
    assert out.shape == (4, 1)


def test_predict_proba_in_unit_interval():
    model = SeizureNet(n_channels=8)
    p = model.predict_proba(torch.randn(5, 8, 1024))
    assert p.shape == (5, 1)
    assert (p >= 0).all() and (p <= 1).all()


def test_predict_returns_binary():
    model = SeizureNet(n_channels=8)
    preds = model.predict(torch.randn(5, 8, 1024))
    assert set(preds.unique().tolist()) <= {0, 1}


def test_variable_channel_count():
    model = SeizureNet(n_channels=23)
    assert model(torch.randn(2, 23, 1024)).shape == (2, 1)


def test_count_parameters_positive():
    assert count_parameters(SeizureNet()) > 0
