"""Rotation-aware convolution.

A single base kernel is shared across a set of orientations (0/90/180/270 deg
by default). Each orientation is obtained by rotating the *weight* tensor with
``torch.rot90`` (exact, parameter-free for multiples of 90 deg), the input is
convolved against every rotated kernel, and the per-orientation responses are
fused (mean / max / gated).

Because rotation robustness is baked into the weights, the model needs far less
heavy rotation augmentation at training time — the data-centric efficiency
claim of the paper. Sharing one kernel across K orientations also keeps the
parameter count K-times smaller than learning K independent kernels.

Note (approximation): only multiples of 90 deg are exact via ``rot90``. For
arbitrary angles we fall back to bilinear grid-sampling of the kernel, which is
approximate for small kernels; this is documented as a limitation in the paper.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_weight(weight: torch.Tensor, angle: int) -> torch.Tensor:
    """Rotate conv weight (O, I, kH, kW) by ``angle`` degrees about its center."""
    a = angle % 360
    if a == 0:
        return weight
    if a in (90, 180, 270):
        k = a // 90
        return torch.rot90(weight, k, dims=(2, 3))
    # Arbitrary angle: approximate via affine grid sampling (documented limitation).
    theta = math.radians(a)
    cos, sin = math.cos(theta), math.sin(theta)
    o, i, kh, kw = weight.shape
    mat = weight.new_tensor([[cos, -sin, 0.0], [sin, cos, 0.0]]).unsqueeze(0).repeat(o * i, 1, 1)
    grid = F.affine_grid(mat, (o * i, 1, kh, kw), align_corners=False)
    rot = F.grid_sample(weight.reshape(o * i, 1, kh, kw), grid, align_corners=False, padding_mode="zeros")
    return rot.reshape(o, i, kh, kw)


class RotationAwareConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None,
                 angles: List[int] = (0, 90, 180, 270), fusion: str = "mean", bias=True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.angles = list(angles)
        self.fusion = fusion
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        if fusion == "gated":
            # One scalar gate per orientation, predicted from global context.
            self.gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, len(self.angles), 1),
                nn.Softmax(dim=1),
            )

    def forward(self, x):
        # Single conv over all stacked orientation kernels (one launch vs K).
        w_all = torch.cat([_rotate_weight(self.weight, ang) for ang in self.angles], dim=0)  # (K*O,I,k,k)
        bias = self.bias.repeat(len(self.angles)) if self.bias is not None else None
        out = F.conv2d(x, w_all, bias, stride=self.stride, padding=self.padding)  # (B, K*O, H, W)
        b, _, h, w = out.shape
        stacked = out.view(b, len(self.angles), self.weight.shape[0], h, w)  # (B, K, O, H, W)

        if self.fusion == "mean":
            out = stacked.mean(dim=1)
        elif self.fusion == "max":
            out = stacked.max(dim=1).values
        elif self.fusion == "gated":
            g = self.gate(x)                      # (B, K, 1, 1)
            g = g.unsqueeze(2)                    # (B, K, 1, 1, 1)
            out = (stacked * g).sum(dim=1)
        else:
            raise ValueError(f"Unknown fusion '{self.fusion}'")
        return out


class RotationAwareStem(nn.Module):
    """Rotation-aware stem: RotConv -> BN -> ReLU -> Conv -> BN -> ReLU."""

    def __init__(self, in_channels, out_channels, angles=(0, 90, 180, 270), fusion="mean"):
        super().__init__()
        self.rot = RotationAwareConv2d(in_channels, out_channels, 3, angles=angles, fusion=fusion, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.bn1(self.rot(x)))
        x = self.act(self.bn2(self.conv(x)))
        return x
