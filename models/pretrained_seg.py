"""ImageNet-pretrained reference models (SegFormer-MiT-B2, EfficientNet-B4 U-Net).

Thin wrapper around `segmentation_models_pytorch` (smp). smp is imported lazily
so that runs using only the from-scratch models do not need it installed.
"""
from __future__ import annotations

import torch.nn as nn


class SMPSeg(nn.Module):
    """Wrapper around an smp architecture. Ignores the text prompt."""

    def __init__(self, arch: str = "unet", encoder: str = "efficientnet-b4",
                 encoder_weights: str = "imagenet", in_channels: int = 3,
                 num_classes: int = 1, **kwargs):
        super().__init__()
        import segmentation_models_pytorch as smp
        ew = None if str(encoder_weights).lower() in ("none", "scratch", "") else encoder_weights
        self.net = smp.create_model(
            arch, encoder_name=encoder, encoder_weights=ew,
            in_channels=in_channels, classes=num_classes,
        )
        self.arch = arch
        self.encoder_name = encoder

    def forward(self, x, prompt=None):
        return self.net(x)
