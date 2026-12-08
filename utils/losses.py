"""Loss functions for binary segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs = probs.flatten(1)
        target = target.flatten(1)
        inter = (probs * target).sum(1)
        denom = probs.sum(1) + target.sum(1)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return (1 - dice).mean()


class DiceBCELoss(nn.Module):
    """Combined Dice + BCE-with-logits loss (the project default)."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, target) + self.dice_weight * self.dice(logits, target)


def build_loss(name: str = "dice_bce", **kwargs) -> nn.Module:
    name = name.lower()
    if name in ("dice_bce", "dicebce", "bce_dice"):
        return DiceBCELoss(**kwargs)
    if name == "dice":
        return DiceLoss()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"Unknown loss '{name}'")
