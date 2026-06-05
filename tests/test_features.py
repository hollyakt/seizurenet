"""Tests for handcrafted EEG feature extraction."""

import numpy as np

from features import (
    bandpower, spectral_entropy, hjorth_params,
    extract_channel_features, extract_features, BANDS, SFREQ,
)


def _sine(freq, seconds=2.0, fs=SFREQ):
    t = np.arange(int(seconds * fs)) / fs
    return np.sin(2 * np.pi * freq * t)


def test_bandpower_peaks_in_correct_band():
    """A 10 Hz sine should have most power in the alpha band (8-13 Hz)."""
    x = _sine(10.0)
    powers = {name: bandpower(x, band) for name, band in BANDS.items()}
    assert max(powers, key=powers.get) == "alpha"


def test_spectral_entropy_pure_tone_below_noise():
    """A pure tone is far less spectrally uniform than white noise."""
    tone = _sine(10.0)
    noise = np.random.default_rng(0).standard_normal(len(tone))
    assert spectral_entropy(tone) < spectral_entropy(noise)


def test_hjorth_activity_is_variance():
    x = _sine(8.0)
    activity, mobility, complexity = hjorth_params(x)
    assert np.isclose(activity, np.var(x))
    assert mobility > 0 and complexity > 0


def test_extract_channel_features_length():
    # 5 statistical + len(BANDS) bandpowers + 1 entropy + 3 Hjorth
    expected = 5 + len(BANDS) + 1 + 3
    feats = extract_channel_features(_sine(10.0))
    assert feats.shape == (expected,)


def test_extract_features_shape():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4, 3, 512))  # 4 windows, 3 channels
    feats = extract_features(X)
    per_channel = 5 + len(BANDS) + 1 + 3
    assert feats.shape == (4, 3 * per_channel)
    assert np.isfinite(feats).all()
