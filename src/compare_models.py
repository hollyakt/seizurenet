"""
Full model comparison: SeizureNet CNN vs. traditional ML baselines.

Usage:
    python src/compare_models.py \\
        --data_dir data/processed \\
        --checkpoint checkpoints/best_model.pth \\
        --output results/comparison.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader

from model import SeizureNet
from dataset import load_all_patients
from baselines import run_all_baselines, print_comparison_table
from train import evaluate


def cnn_cross_val(data_dir: str, n_splits: int = 5, epochs: int = 30, device: str = "cpu"):
    """Quick 5-fold CV estimate for CNN (lighter than full training)."""
    from sklearn.model_selection import StratifiedKFold
    from torch.optim import Adam
    import torch.nn as nn

    all_ds = load_all_patients(data_dir)
    X_all = np.stack([all_ds[i][0].numpy() for i in range(len(all_ds))])
    y_all = np.array([all_ds[i][1].item() for i in range(len(all_ds))])

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    metrics = {"sensitivity": [], "specificity": [], "f1": [], "auc": []}

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_all, y_all)):
        from torch.utils.data import TensorDataset
        X_tr = torch.tensor(X_all[tr_idx])
        y_tr = torch.tensor(y_all[tr_idx]).float().unsqueeze(1)
        X_val = torch.tensor(X_all[val_idx])
        y_val_np = y_all[val_idx]

        tr_ds = TensorDataset(X_tr, y_tr)
        val_ds = TensorDataset(X_val, torch.tensor(y_val_np).float().unsqueeze(1))

        model = SeizureNet().to(device)
        opt = Adam(model.parameters(), lr=1e-3)
        crit = nn.BCEWithLogitsLoss()
        loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

        for ep in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()

        val_loader = DataLoader(val_ds, batch_size=128)
        val_auc, val_f1, probs, labels = evaluate(model, val_loader, device)
        preds = (probs > 0.5).astype(int)

        tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        metrics["sensitivity"].append(float((preds[labels == 1] == 1).mean()))
        metrics["specificity"].append(float(tn / (tn + fp + 1e-8)))
        metrics["f1"].append(val_f1)
        metrics["auc"].append(val_auc)
        print(f"  Fold {fold+1}: AUC={val_auc:.3f}, F1={val_f1:.3f}")

    return {k: {"mean": np.mean(v), "std": np.std(v)} for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default="results/comparison.csv")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    all_ds = load_all_patients(args.data_dir)
    X_all = np.stack([all_ds[i][0].numpy() for i in range(len(all_ds))])
    y_all = np.array([all_ds[i][1].item() for i in range(len(all_ds))])

    results = run_all_baselines(X_all, y_all)

    print("\nRunning CNN cross-validation...")
    results["SeizureNet CNN"] = cnn_cross_val(args.data_dir, device=args.device)

    print_comparison_table(results)

    rows = []
    for model, metrics in results.items():
        row = {"Model": model}
        for k, v in metrics.items():
            row[k] = f"{v['mean']:.3f} ± {v['std']:.3f}"
        rows.append(row)

    df = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nSaved comparison to {args.output}")


if __name__ == "__main__":
    main()
