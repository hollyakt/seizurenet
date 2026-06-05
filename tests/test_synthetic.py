"""Tests for the synthetic EEG generator."""

import numpy as np

from synthetic import generate_dataset, generate_window, SFREQ


def test_dataset_shape_and_balance():
    X, y = generate_dataset(n_per_class=20, n_channels=4, seconds=2.0, seed=0)
    assert X.shape == (40, 4, int(2.0 * SFREQ))
    assert y.sum() == 20 and (y == 0).sum() == 20


def test_deterministic_with_seed():
    X1, y1 = generate_dataset(n_per_class=10, seed=7)
    X2, y2 = generate_dataset(n_per_class=10, seed=7)
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)


def test_seed_changes_output():
    X1, _ = generate_dataset(n_per_class=10, seed=1)
    X2, _ = generate_dataset(n_per_class=10, seed=2)
    assert not np.array_equal(X1, X2)


def test_seizure_windows_more_rhythmic():
    """Ictal windows carry more theta/alpha (4-10 Hz) power than background.

    Amplitudes deliberately overlap between classes, so the discriminator is
    spectral structure rather than raw magnitude.
    """
    from features import bandpower

    rng = np.random.default_rng(3)
    sz = np.array([generate_window(1, 4, 4.0, rng) for _ in range(20)])
    rng = np.random.default_rng(3)
    bg = np.array([generate_window(0, 4, 4.0, rng) for _ in range(20)])

    def low_power(batch):
        return np.mean([bandpower(w[c], (4, 10))
                        for w in batch for c in range(w.shape[0])])

    assert low_power(sz) > low_power(bg)
