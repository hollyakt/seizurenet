"""CHB-MIT EEG Dataset loader for PyTorch."""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset


class EEGDataset(Dataset):
    """
    Dataset for one patient's preprocessed EEG windows.

    Args:
        npz_path:  Path to .npz file with X [N, C, T] and y [N] arrays.
        normalize: If True, z-score normalize each window independently.
    """

    def __init__(self, npz_path: str, normalize: bool = True):
        data = np.load(npz_path)
        self.X = data["X"].astype(np.float32)  # [N, C, T]
        self.y = data["y"].astype(np.float32)  # [N]
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        if self.normalize:
            mu = x.mean(axis=-1, keepdims=True)
            sigma = x.std(axis=-1, keepdims=True) + 1e-8
            x = (x - mu) / sigma
        return torch.tensor(x), torch.tensor(self.y[idx]).unsqueeze(0)

    @property
    def n_seizure(self) -> int:
        return int(self.y.sum())

    @property
    def n_normal(self) -> int:
        return int((self.y == 0).sum())


def load_all_patients(data_dir: str, exclude: List[str] = None) -> ConcatDataset:
    """Load all patient .npz files and concatenate into one dataset."""
    data_dir = Path(data_dir)
    npz_files = sorted(data_dir.glob("chb*.npz"))
    datasets = []
    for f in npz_files:
        if exclude and f.stem in exclude:
            continue
        datasets.append(EEGDataset(str(f)))
    return ConcatDataset(datasets)


def compute_class_weight(dataset: Dataset) -> float:
    """Compute pos_weight for BCEWithLogitsLoss to handle class imbalance."""
    labels = []
    for _, y in dataset:
        labels.append(y.item())
    labels = np.array(labels)
    n_neg = (labels == 0).sum()
    n_pos = (labels == 1).sum()
    return float(n_neg / (n_pos + 1e-8))
