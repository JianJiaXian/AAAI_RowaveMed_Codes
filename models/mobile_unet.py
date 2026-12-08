"""MobileNet-style lightweight U-Net baseline.

A depthwise-separable U-Net (MobileNet-style inverted-residual-flavoured encoder)
included as a modern lightweight-CNN baseline for the accuracy/efficiency
comparison. Implemented from scratch (no pretrained
download) so it runs offline; ``prompt`` is accepted and ignored.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DWSepConv(nn.Module):
    """Depthwise-separable conv: depthwise 3x3 + pointwise 1x1."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class DWBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b = nn.Sequential(DWSepConv(in_ch, out_ch), DWSepConv(out_ch, out_ch))

    def forward(self, x):
        return self.b(x)


class MobileUNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_channels=24, **kwargs):
        super().__init__()
        c = base_channels
        self.inc = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True), DWSepConv(c, c))
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DWBlock(c, c * 2)
        self.enc2 = DWBlock(c * 2, c * 4)
        self.enc3 = DWBlock(c * 4, c * 8)
        self.bott = DWBlock(c * 8, c * 8)
        self.up3 = DWBlock(c * 8 + c * 8, c * 4)
        self.up2 = DWBlock(c * 4 + c * 4, c * 2)
        self.up1 = DWBlock(c * 2 + c * 2, c)
        self.up0 = DWBlock(c + c, c)
        self.outc = nn.Conv2d(c, num_classes, 1)

    def _up(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x, prompt=None):
        x0 = self.inc(x)
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        xb = self.bott(self.pool(x3))
        x = self.up3(self._up(xb, x3))
        x = self.up2(self._up(x, x2))
        x = self.up1(self._up(x, x1))
        x = self.up0(self._up(x, x0))
        return self.outc(x)
