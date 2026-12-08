"""Learned C4 canonicalization for rotation robustness *without* a capacity cost.

Motivation. The group-equivariant stem in :mod:`models.equivariant_conv` pools
over the four orientations at the stem (``group_pool``) and is followed by a
non-equivariant U-Net, so it (i) discards orientation-discriminative
information, (ii) caps stem capacity, and (iii) provides no equivariance past
the stem. Empirically this *costs* accuracy (5-fold ablation) while giving only a
marginal rotation-robustness gain.

Learned canonicalization removes this trade-off. Following

    Kaba, Mondal, Zhang, Bengio, Ravanbakhsh.
    "Equivariance with Learned Canonicalization Functions." ICML 2023.
    Mondal et al. "EquiAdapt." NeurIPS 2023.

a *tiny* C4-equivariant network predicts the cardinal orientation of the input.
We rotate the image to a canonical pose, run a **fully expressive, standard**
backbone, and rotate the predicted mask back. Because the (predicted rotation ->
un-rotate output) wrapper is applied around the whole network, the model is
exactly C4-equivariant for dense prediction, yet the backbone pays *no* capacity
penalty -- so accuracy is preserved while cardinal-rotation robustness becomes a
structural property of the whole model (not just the stem).

The canonicalizer itself is C4-equivariant: rotating the input by ``s*90`` deg
cyclically permutes its per-orientation scores by ``s`` (Lifting conv permutes
the group axis; spatial global pooling removes the spatial rotation; a *shared*
linear scores each orientation slot with identical weights). Hence its argmax
orientation shifts by exactly ``s``, so ``L_s x`` maps to the *same* canonical
pose and yields the same (un-rotated) mask.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.equivariant_conv import LiftingConv2d, NUM_ROT


def batched_rot90(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Rotate each sample of ``x`` (B,C,H,W) by ``k[i]*90`` deg CCW.

    ``k`` is a length-B integer tensor (taken mod 4). Differentiable w.r.t. ``x``
    (boolean-masked ``rot90`` assignment). Requires square H==W for k in {1,3}.
    """
    k = (k % NUM_ROT).long()
    out = x.clone()
    for kk in (1, 2, 3):
        m = k == kk
        if bool(m.any()):
            out[m] = torch.rot90(x[m], int(kk), dims=(2, 3))
    return out


class C4Canonicalizer(nn.Module):
    """Predict a per-sample C4 orientation with a tiny C4-equivariant net.

    Returns per-orientation logits of shape ``(B, 4)`` that permute cyclically
    when the input is rotated by a cardinal angle.
    """

    def __init__(self, in_channels: int = 3, hidden: int = 16):
        super().__init__()
        self.lift = LiftingConv2d(in_channels, hidden, 3, bias=False)  # (B,hid,4,H,W)
        self.bn = nn.BatchNorm3d(hidden)                                # shared over group axis
        self.score = nn.Linear(hidden, 1, bias=False)                   # shared across orientations

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = F.relu(self.bn(self.lift(x)))          # (B, hid, 4, H, W) -- equivariant
        e = f.mean(dim=(3, 4))                      # (B, hid, 4)  spatial GAP removes rotation
        logits = self.score(e.transpose(1, 2)).squeeze(-1)  # (B, 4) per-orientation score
        return logits


class Canonicalization(nn.Module):
    """Whole-model C4 canonicalization wrapper (input rotate-in / output rotate-back).

    Usage inside a segmentation model::

        r, ste = self.canon.canonicalize(x)   # rotate input to canonical pose
        x = self.canon.apply_in(x, r, ste)
        ... backbone produces logits ...
        logits = self.canon.apply_out(logits, r)

    ``ste`` is a numerically-identity (value 1.0) straight-through scalar that
    routes gradient into the canonicalizer through the backbone, so the
    orientation predictor is trained end-to-end by the task loss (no extra loss
    term required). ``last_orientation`` exposes the chosen rotation for logging.
    """

    def __init__(self, in_channels: int = 3, hidden: int = 16):
        super().__init__()
        self.net = C4Canonicalizer(in_channels, hidden)
        self.last_orientation = None  # (B,) int, for attribution / logging

    def canonicalize(self, x):
        logits = self.net(x)                        # (B,4)
        p = F.softmax(logits, dim=1)
        r = torch.argmax(logits, dim=1)             # (B,) hard orientation
        self.last_orientation = r.detach()
        w = p.gather(1, r.unsqueeze(1)).view(-1, 1, 1, 1)  # (B,1,1,1) chosen prob
        ste = w / w.detach()                        # value == 1.0, carries gradient
        return r, ste

    def apply_in(self, x, r, ste):
        # rotate to canonical pose (-r) and attach the straight-through scalar
        return batched_rot90(x, -r) * ste

    def apply_out(self, y, r):
        # un-rotate the dense prediction back to the original frame (+r)
        return batched_rot90(y, r)


# --------------------------------------------------------------------------- #
# Orbit-scoring canonicalization for a general discrete group (C4 or D4).
#
# Exactness argument: the orbit {tau_i(x)} of x under the (closed) group is an
# identical *set* for x and for any group-transformed input tau_h(x). Selecting
# the orbit element of maximal score therefore yields the SAME canonical
# representative regardless of which group element was applied, so wrapping a
# backbone with (select tau_i -> apply -> apply tau_i^{-1}) is exactly
# equivariant to the whole group -- including reflections for D4. The score net
# need not itself be symmetric; equivariance comes from orbit closure.
# --------------------------------------------------------------------------- #

def _rot(x, k):
    return torch.rot90(x, k, dims=(2, 3))

def _flip(x):
    return torch.flip(x, dims=(3,))

def _c4_orbit():
    fwd = [lambda x: x, lambda x: _rot(x, 1), lambda x: _rot(x, 2), lambda x: _rot(x, 3)]
    inv = [lambda y: y, lambda y: _rot(y, 3), lambda y: _rot(y, 2), lambda y: _rot(y, 1)]
    return fwd, inv

def _d4_orbit():
    # 4 rotations + 4 rotation-reflections = the full dihedral group D4.
    fwd = [lambda x: x, lambda x: _rot(x, 1), lambda x: _rot(x, 2), lambda x: _rot(x, 3),
           lambda x: _flip(x), lambda x: _flip(_rot(x, 1)),
           lambda x: _flip(_rot(x, 2)), lambda x: _flip(_rot(x, 3))]
    inv = [lambda y: y, lambda y: _rot(y, 3), lambda y: _rot(y, 2), lambda y: _rot(y, 1),
           lambda y: _flip(y), lambda y: _rot(_flip(y), 3),
           lambda y: _rot(_flip(y), 2), lambda y: _rot(_flip(y), 1)]
    return fwd, inv


class OrbitCanonicalization(nn.Module):
    """Whole-model canonicalization over a discrete group (``'C4'`` or ``'D4'``).

    A tiny (downsampled) score net rates each of the ``|G|`` transformed views of
    the input; the highest-scoring view defines the canonical pose. The backbone
    runs on that view and its prediction is mapped back by the inverse transform,
    giving exact equivariance to the whole group (rotations, and for D4 also
    reflections). Trained end-to-end via a straight-through scalar.
    """

    def __init__(self, in_channels: int = 3, group: str = "D4", hidden: int = 16):
        super().__init__()
        self.fwd, self.inv = (_d4_orbit() if group.upper() == "D4" else _c4_orbit())
        self.n = len(self.fwd)
        self.group = group.upper()
        self.score = nn.Sequential(
            nn.AvgPool2d(4),                                             # score at 1/4 res (cheap)
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(hidden, 1),
        )
        self.last_orientation = None

    def canonicalize(self, x):
        scores = torch.cat([self.score(t(x)) for t in self.fwd], dim=1)  # (B, |G|)
        p = F.softmax(scores, dim=1)
        idx = torch.argmax(scores, dim=1)
        self.last_orientation = idx.detach()
        w = p.gather(1, idx.unsqueeze(1)).view(-1, 1, 1, 1)
        return idx, w / w.detach()                                       # (idx, straight-through 1)

    def _apply_group(self, x, idx, table):
        out = torch.empty_like(x)
        for i in range(self.n):
            m = idx == i
            if bool(m.any()):
                out[m] = table[i](x[m])
        return out

    def apply_in(self, x, idx, ste):
        return self._apply_group(x, idx, self.fwd) * ste

    def apply_out(self, y, idx):
        return self._apply_group(y, idx, self.inv)
