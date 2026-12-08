"""C4 group-equivariant convolutions (rigorous rotation equivariance).

This module replaces the approximate weight-sharing stem with a *provably*
rotation-equivariant operator over the cyclic group C4 = {0,90,180,270 deg}.

Theory (sketch). Let L_r denote rotation of an image by r*90 deg. A standard
2D conv layer is translation-equivariant but not rotation-equivariant. A C4
group convolution is equivariant: for the lifting layer phi (Z^2 -> C4),
    phi(L_r x)(g) = phi(x)(r^{-1} g)         (feature on the group is permuted)
and for a group conv psi (C4 -> C4) the same intertwining holds. Therefore the
composition is C4-equivariant, and a final group-pooling over the C4 axis yields
a feature map that is invariant to which of the four cardinal rotations was
applied (up to the corresponding spatial rotation). Concretely:
    GroupPool(Stem(L_r x)) = L_r GroupPool(Stem(x))      for r in {0,1,2,3}.
This makes robustness to 90 deg-multiple rotations a structural guarantee rather
than something approximated by data augmentation. (Equivariance is exact for the
C4 subgroup; arbitrary angles are handled approximately, a documented limitation.)

Implementation follows Cohen & Welling (2016), "Group Equivariant CNNs":
rotations act on filters by spatial rotation; for group->group layers the input
group axis is additionally cyclically permuted.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ROT = 4  # C4


class LiftingConv2d(nn.Module):
    """Z^2 -> C4 lifting convolution. Output: (B, Cout, 4, H, W)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=None, bias=True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.out_channels = out_channels

    def forward(self, x):
        # Vectorized lifting: stack the 4 rotated kernels and run a SINGLE conv2d
        # (one kernel launch instead of four). Identical math to the per-rotation
        # loop, so exact C4 equivariance is preserved, but far better batch-1
        # throughput. (rot90 acts on the small weights, not the feature map.)
        w_all = torch.cat([torch.rot90(self.weight, r, dims=(2, 3)) for r in range(NUM_ROT)], dim=0)
        bias = self.bias.repeat(NUM_ROT) if self.bias is not None else None
        out = F.conv2d(x, w_all, bias, padding=self.padding)            # (B, 4*Cout, H, W)
        b, _, h, w = out.shape
        return out.view(b, NUM_ROT, self.out_channels, h, w).transpose(1, 2)  # (B, Cout, 4, H, W)


class GroupConv2d(nn.Module):
    """C4 -> C4 group convolution. In/out: (B, C, 4, H, W).

    For output rotation r, the filter is rotated spatially by r and its input
    group axis is cyclically shifted by r, then a standard conv is applied over
    the flattened (Cin*4) input channels.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=None, bias=True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.padding = padding
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, NUM_ROT, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        b, c, g, h, w = x.shape
        x_flat = x.reshape(b, c * g, h, w)
        # Build the 4 output-rotation filters and convolve in a SINGLE grouped
        # call (one kernel launch). The weight-side rot90/roll are cheap small-
        # tensor ops; the math is identical to the per-rotation loop, so exact
        # C4 equivariance is preserved.
        ws = []
        for r in range(NUM_ROT):
            w_rot = torch.rot90(self.weight, r, dims=(3, 4))            # spatial rotation
            w_perm = torch.roll(w_rot, shifts=r, dims=2)               # permute input-group axis
            ws.append(w_perm.reshape(self.out_channels, self.in_channels * NUM_ROT, *w_rot.shape[3:]))
        w_all = torch.cat(ws, dim=0)                                    # (4*Cout, Cin*4, k, k)
        bias = self.bias.repeat(NUM_ROT) if self.bias is not None else None
        out = F.conv2d(x_flat, w_all, bias, padding=self.padding)      # (B, 4*Cout, H, W)
        return out.view(b, NUM_ROT, self.out_channels, h, w).transpose(1, 2)  # (B, Cout, 4, H, W)


class GroupBatchNorm2d(nn.Module):
    """BatchNorm over the group feature (shared across the 4 orientations)."""

    def __init__(self, channels):
        super().__init__()
        self.bn = nn.BatchNorm3d(channels)  # treat group axis as depth

    def forward(self, x):
        return self.bn(x)


def group_pool(x, mode="max"):
    """C4 -> Z^2 invariant pooling over the group axis. (B,C,4,H,W)->(B,C,H,W)."""
    if mode == "max":
        return x.max(dim=2).values
    return x.mean(dim=2)


class EquivariantC4Stem(nn.Module):
    """Rotation-equivariant stem.

    Drop-in replacement for the approximate RotationAwareStem, producing a
    (B, out_channels, H, W) feature map with structural C4 robustness.

    The equivariance guarantee (Eq.~equiv) holds for the lifting + group-pooling
    sub-block: ``GroupPool(Lift(L_r x)) = L_r GroupPool(Lift(x))``. By default we
    use the *light* variant (lifting -> group-pool -> two regular convs), which
    keeps this guarantee while avoiding the costly full-resolution group
    convolution. Setting ``group_conv=True`` inserts an extra C4->C4 group conv
    before pooling (more capacity, ~4x more stem FLOPs).
    """

    def __init__(self, in_channels, out_channels, pool="max", group_conv=False):
        super().__init__()
        self.lift = LiftingConv2d(in_channels, out_channels, 3, bias=False)
        self.bn1 = GroupBatchNorm2d(out_channels)
        self.use_group_conv = group_conv
        if group_conv:
            self.gconv = GroupConv2d(out_channels, out_channels, 3, bias=False)
            self.bn2 = GroupBatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.pool = pool
        # Post-pool refinement (standard conv on the rotation-pooled features).
        self.post = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def equivariant_features(self, x):
        """The provably C4-equivariant sub-block: lifting (+ group conv) + pool.

        Satisfies ``equivariant_features(L_r x) = L_r equivariant_features(x)``
        for r in Z_4 (exact in the map interior; small zero-padding border error).
        """
        x = self.act(self.bn1(self.lift(x)))     # (B,C,4,H,W) -- equivariant
        if self.use_group_conv:
            x = self.act(self.bn2(self.gconv(x)))
        return group_pool(x, self.pool)          # (B,C,H,W) -- rotation-equivariant

    def forward(self, x):
        # Equivariant feature extraction, then standard refinement.
        return self.post(self.equivariant_features(x))
