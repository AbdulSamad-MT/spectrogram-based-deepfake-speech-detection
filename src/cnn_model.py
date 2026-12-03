"""CNN classifier for spectrogram images (PyTorch).

Input: (batch, 1, frequency bins, time frames). Output: one logit per image;
sigmoid(logit) is P(AI-generated). The model ends in global average pooling,
so the same network handles 128-bin mel and 257-bin linear spectrograms.
"""
from __future__ import annotations

from torch import nn


def conv_block(c_in: int, c_out: int, pool: bool = True) -> nn.Sequential:
    layers = [
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class SpectrogramCNN(nn.Module):
    """Four conv-BN-ReLU blocks (16-32-64-128 channels, max pooling after the first three),
    global average pooling and a two-layer classifier with dropout."""

    def __init__(self, channels=(16, 32, 64, 128), hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        blocks, c_in = [], 1
        for i, c in enumerate(channels):
            blocks.append(conv_block(c_in, c, pool=i < len(channels) - 1))
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x))).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
