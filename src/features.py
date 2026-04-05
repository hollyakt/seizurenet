"""
Handcrafted EEG features for traditional ML baselines.

Feature set per channel:
- Statistical: mean, std, skewness, kurtosis, line length
- Spectral: band power (delta, theta, alpha, beta, gamma), spectral entropy
- Nonlinear: Hjorth parameters (activity, mobility, complexity)

Final feature vector: n_channels × n_features_per_channel (flattened)
"""

import numpy as np
from scipy import signal, stats


# EEG frequency bands (Hz)
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 40),
}
SFREQ = 256


def bandpower(x: np.ndarray, band: tuple, fs: int = SFREQ) -> float:
    """Compute average power in a frequency band using Welch's method."""
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(len(x), 256))
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return float(np.trapz(psd[idx], freqs[idx]))


def spectral_entropy(x: np.ndarray, fs: int = SFREQ) -> float:
    """Normalized spectral entropy."""
    _, psd = signal.welch(x, fs=fs, nperseg=min(len(x), 256))
    psd_norm = psd / (psd.sum() + 1e-10)
    return float(-np.sum(psd_norm * np.log2(psd_norm + 1e-10)))


def hjorth_params(x: np.ndarray) -> tuple:
    """Hjorth activity, mobility, and complexity."""
    activity = np.var(x)
    diff1 = np.diff(x)
    diff2 = np.diff(diff1)
    mobility = np.sqrt(np.var(diff1) / (activity + 1e-10))
    complexity = np.sqrt(np.var(diff2) / (np.var(diff1) + 1e-10)) / (mobility + 1e-10)
    return float(activity), float(mobility), float(complexity)


def extract_channel_features(x: np.ndarray) -> np.ndarray:
    """Extract all features for a single EEG channel."""
    feats = []

    # Statistical features
    feats.extend([
        np.mean(x),
        np.std(x),
        float(stats.skew(x)),
        float(stats.kurtosis(x)),
        np.sum(np.abs(np.diff(x))),  # line length
    ])

    # Spectral features
    for band in BANDS.values():
        feats.append(bandpower(x, band))
    feats.append(spectral_entropy(x))

    # Hjorth parameters
    feats.extend(hjorth_params(x))

    return np.array(feats, dtype=np.float32)


def extract_features(X: np.ndarray) -> np.ndarray:
    """
    Extract features for a batch of EEG windows.

    Args:
        X: EEG windows [N, C, T]

    Returns:
        Feature matrix [N, C * n_features]
    """
    n_samples, n_channels, _ = X.shape
    feature_list = []

    for i in range(n_samples):
        ch_feats = [extract_channel_features(X[i, c]) for c in range(n_channels)]
        feature_list.append(np.concatenate(ch_feats))

    return np.stack(feature_list)
