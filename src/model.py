"""
SeizureNet: 1D CNN for EEG Seizure Detection.

Input:  [B, C, T] — B=batch, C=EEG channels (23), T=time samples
Output: [B, 1]    — seizure probability (sigmoid)

Architecture: Hierarchical 1D CNN with batch normalization and dropout.
Each conv block extracts temporal features at increasing time scales.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv1d + BatchNorm + ReLU + MaxPool block."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, pool: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x):
        return self.block(x)


class SeizureNet(nn.Module):
    """
    1D CNN for binary seizure classification from multi-channel EEG.

    Args:
        n_channels:  Number of EEG channels (default 23 for CHB-MIT).
        dropout:     Dropout probability in fully connected layers.
    """

    def __init__(self, n_channels: int = 23, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(n_channels, 32, kernel=7, pool=2),
            ConvBlock(32, 64, kernel=5, pool=2),
            ConvBlock(64, 128, kernel=3, pool=2),
            ConvBlock(128, 256, kernel=3, pool=2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        return (self.predict_proba(x) > threshold).long()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = SeizureNet(n_channels=23)
    # 30s at 256Hz
    x = torch.randn(8, 23, 7680)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    print(f"Parameters: {count_parameters(model):,}")
