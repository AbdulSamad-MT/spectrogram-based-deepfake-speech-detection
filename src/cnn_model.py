"""CNN classifiers for spectrogram images (PyTorch).

Input: (batch, 1, frequency bins, time frames). Output: one logit per image;
sigmoid(logit) is P(AI-generated). Both models end in global average pooling,
so the same code handles 128-bin mel and 257-bin linear spectrograms.
"""
from __future__ import annotations

import torch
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


def resnet18_spectrogram(pretrained: bool = False, dropout: float = 0.3) -> nn.Module:
    """torchvision ResNet-18 with a single-channel first layer and one output logit.

    With pretrained ImageNet weights, the first-layer filters are averaged over
    the RGB channels so a grayscale spectrogram can use them directly.
    """
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    old = model.conv1
    model.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                            padding=old.padding, bias=False)
    if pretrained:
        with torch.no_grad():
            model.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, 1))
    return _SqueezeOutput(model)


class _SqueezeOutput(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).squeeze(1)


def build_model(arch: str = "cnn", dropout: float = 0.3, pretrained: bool = False) -> nn.Module:
    if arch == "cnn":
        return SpectrogramCNN(dropout=dropout)
    if arch == "resnet18":
        return resnet18_spectrogram(pretrained=pretrained, dropout=dropout)
    raise ValueError(f"Unknown architecture '{arch}' (expected 'cnn' or 'resnet18')")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
