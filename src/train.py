"""
Train SeizureNet CNN on CHB-MIT EEG data.

Patient-level training: train on all-but-one patient, validate on held-out patient.

Usage:
    python src/train.py \\
        --data_dir data/processed \\
        --patient chb01 \\
        --epochs 50 \\
        --output_dir checkpoints/
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import numpy as np
from tqdm import tqdm

from model import SeizureNet
from dataset import EEGDataset, load_all_patients, compute_class_weight


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--patient", type=str, default=None,
                        help="Held-out patient for validation (e.g. chb01). If None, use last 20%.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def get_sampler(dataset):
    """Oversample minority class (seizure windows) during training."""
    labels = np.array([dataset[i][1].item() for i in range(len(dataset))])
    class_counts = np.bincount(labels.astype(int))
    weights = 1.0 / class_counts[labels.astype(int)]
    return WeightedRandomSampler(weights, len(weights), replacement=True)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        probs = torch.sigmoid(model(X)).cpu().numpy()
        all_probs.extend(probs.flatten())
        all_labels.extend(y.cpu().numpy().flatten())

    probs = np.array(all_probs)
    labels = np.array(all_labels)
    preds = (probs > 0.5).astype(int)
    auc = roc_auc_score(labels, probs) if labels.sum() > 0 else 0.0
    f1 = f1_score(labels, preds, zero_division=0)
    return auc, f1, probs, labels


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # Datasets
    if args.patient:
        val_path = Path(args.data_dir) / f"{args.patient}.npz"
        val_ds = EEGDataset(str(val_path))
        train_ds = load_all_patients(args.data_dir, exclude=[args.patient])
    else:
        all_ds = load_all_patients(args.data_dir)
        n = len(all_ds)
        train_ds, val_ds = torch.utils.data.random_split(all_ds, [int(n * 0.8), n - int(n * 0.8)])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               sampler=get_sampler(train_ds), num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Model
    model = SeizureNet(n_channels=23).to(device)
    pos_weight = torch.tensor([compute_class_weight(train_ds)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_auc = 0.0
    history = {"train_loss": [], "val_auc": [], "val_f1": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_auc, val_f1, _, _ = evaluate(model, val_loader, device)
        scheduler.step(1 - val_auc)

        history["train_loss"].append(train_loss)
        history["val_auc"].append(val_auc)
        history["val_f1"].append(val_f1)

        print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | AUC: {val_auc:.4f} | F1: {val_f1:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), output_dir / "best_model.pth")

    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nBest AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
