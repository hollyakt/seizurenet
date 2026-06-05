"""
Reproducible synthetic-EEG benchmark.

Generates a deterministic synthetic EEG dataset (no external download), runs the
traditional ML baselines and a lightweight version of the SeizureNet CNN under
the same 5-fold stratified cross-validation, and writes a results table + figure.

This validates that the handcrafted-feature pipeline and the CNN both learn the
synthetic seizure signature, and that the full evaluation harness runs end to end.

Usage:
    python experiments/run_synthetic_benchmark.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from synthetic import generate_dataset  # noqa: E402
from features import extract_features  # noqa: E402
from baselines import BASELINES, evaluate_baseline  # noqa: E402
from metrics import binary_metrics, aggregate_folds  # noqa: E402
from model import SeizureNet  # noqa: E402

RESULTS_DIR = ROOT / "results"
N_SPLITS = 5
SEED = 42


def _zscore(X: np.ndarray) -> np.ndarray:
    """Per-window, per-channel z-score (matches EEGDataset.normalize)."""
    mu = X.mean(axis=-1, keepdims=True)
    sigma = X.std(axis=-1, keepdims=True) + 1e-8
    return ((X - mu) / sigma).astype(np.float32)


def cnn_cross_val(X: np.ndarray, y: np.ndarray, epochs: int = 25) -> dict:
    """Lightweight CNN 5-fold CV on normalized synthetic windows (CPU-friendly)."""
    torch.manual_seed(SEED)
    X = _zscore(X)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    per_fold = {"sensitivity": [], "specificity": [], "f1": [], "auc": []}

    for tr, va in cv.split(X, y):
        model = SeizureNet(n_channels=X.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.BCEWithLogitsLoss()

        ds = TensorDataset(torch.tensor(X[tr]),
                           torch.tensor(y[tr]).float().unsqueeze(1))
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()

        model.eval()
        probs = model.predict_proba(torch.tensor(X[va])).squeeze(1).numpy()
        fold = binary_metrics(y[va], probs)
        for k in per_fold:
            per_fold[k].append(fold[k])
    return aggregate_folds(per_fold)


def main():
    print("Generating synthetic EEG dataset...")
    X, y = generate_dataset(n_per_class=150, n_channels=8, seconds=4.0, seed=SEED)
    print(f"  X={X.shape}, seizure={int(y.sum())}, normal={int((y == 0).sum())}")

    print("Extracting handcrafted features...")
    X_feat = extract_features(X)

    results = {}
    for name, pipe in BASELINES.items():
        print(f"Evaluating {name}...")
        results[name] = evaluate_baseline(name, pipe, X_feat, y, n_splits=N_SPLITS)

    print("Evaluating SeizureNet CNN...")
    results["SeizureNet CNN"] = cnn_cross_val(X, y)

    rows = []
    for model_name, m in results.items():
        rows.append({
            "Model": model_name,
            "Sensitivity": f"{m['sensitivity']['mean']:.3f} ± {m['sensitivity']['std']:.3f}",
            "Specificity": f"{m['specificity']['mean']:.3f} ± {m['specificity']['std']:.3f}",
            "F1": f"{m['f1']['mean']:.3f} ± {m['f1']['std']:.3f}",
            "AUC": f"{m['auc']['mean']:.3f} ± {m['auc']['std']:.3f}",
        })
    df = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / "synthetic_benchmark.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n{df.to_string(index=False)}")
    print(f"\nSaved {csv_path}")

    # Bar chart of mean AUC / F1 per model.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    models = list(results.keys())
    x = np.arange(len(models))
    width = 0.35
    auc_means = [results[m]["auc"]["mean"] for m in models]
    f1_means = [results[m]["f1"]["mean"] for m in models]
    ax.bar(x - width / 2, auc_means, width, label="AUC")
    ax.bar(x + width / 2, f1_means, width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (5-fold mean)")
    ax.set_title("Synthetic EEG benchmark: CNN vs. traditional baselines")
    ax.legend()
    fig.tight_layout()
    fig_path = RESULTS_DIR / "synthetic_benchmark.png"
    fig.savefig(fig_path, dpi=120)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
