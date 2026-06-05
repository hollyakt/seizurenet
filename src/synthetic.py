"""
Synthetic EEG generator for reproducible pipeline validation.

The real CHB-MIT experiments require a PhysioNet download and per-patient
training. This module provides a self-contained, deterministic alternative so
the feature-extraction + baseline pipeline can be validated end-to-end on any
machine with no external data.

Seizure windows are modelled with the well-documented hallmarks of ictal scalp
EEG: elevated broadband amplitude, a dominant rhythmic component in the
theta/alpha range, and higher line length. Normal windows are dominated by
lower-amplitude background activity. The two classes overlap substantially so
the task is non-trivial (a perfect classifier would be a red flag).
"""

from typing import Tuple

import numpy as np

SFREQ = 256


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Approximate 1/f (pink) background EEG noise via spectral shaping."""
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SFREQ)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 1.0))
    shaped = np.fft.irfft(spectrum * scale, n=n)
    return shaped / (shaped.std() + 1e-8)


def generate_window(label: int, n_channels: int, seconds: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Generate a single [n_channels, T] EEG window for the given label."""
    n = int(seconds * SFREQ)
    t = np.arange(n) / SFREQ
    window = np.empty((n_channels, n), dtype=np.float32)

    # Per-window amplitude jitter so the two classes overlap in absolute scale
    # and cannot be separated by amplitude alone — the model must use the
    # rhythmic / spectral structure. This keeps the task non-trivial.
    gain = rng.uniform(0.8, 1.4)

    for c in range(n_channels):
        background = _pink_noise(n, rng)
        if label == 1:
            # Ictal: rhythmic theta/alpha burst, only modestly above background.
            f0 = rng.uniform(4.0, 10.0)
            phase = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.9, 1.6)
            rhythmic = amp * np.sin(2 * np.pi * f0 * t + phase)
            envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)  # waxing/waning
            sig = rhythmic * envelope + 1.8 * background
        else:
            # Interictal background; occasionally a weak alpha component, and
            # rarely a short burst that mimics ictal activity (hard negatives).
            f0 = rng.uniform(8.0, 12.0)
            amp = rng.uniform(0.3, 0.9)
            sig = amp * np.sin(2 * np.pi * f0 * t) + 1.8 * background
            if rng.random() < 0.15:
                burst = rng.uniform(0.6, 1.0) * np.sin(2 * np.pi * rng.uniform(5, 9) * t)
                sig += burst * (t < seconds / 3)
        window[c] = gain * sig
    return window


def generate_dataset(n_per_class: int = 150, n_channels: int = 8,
                     seconds: float = 4.0, seed: int = 42
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a balanced synthetic EEG dataset.

    Args:
        n_per_class: Windows per class (seizure / normal).
        n_channels:  EEG channels per window.
        seconds:     Window length in seconds (T = seconds * 256).
        seed:        RNG seed for reproducibility.

    Returns:
        X [2*n_per_class, n_channels, T], y [2*n_per_class] with labels {0, 1}.
    """
    rng = np.random.default_rng(seed)
    labels = np.array([0] * n_per_class + [1] * n_per_class)
    rng.shuffle(labels)

    X = np.stack([generate_window(int(lab), n_channels, seconds, rng)
                  for lab in labels])
    return X.astype(np.float32), labels.astype(np.int64)
