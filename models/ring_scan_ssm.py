"""Partial Ring-Scan State-Space module (PRiSS).

Faithful adaptation of "Partial Ring Scan: Revisiting Scan Order in Vision State
Space Models" (PRISMamba, arXiv:2602.04170). The paper's central idea -- and the
reason for its title -- is the *scan order*: instead of a raster scan that
fractures continuity and degrades under rotation, positions are organised into
concentric rings and a selective state-space model is run **along each ring's
angular loop**; the per-step SSM outputs are then averaged into a ring
descriptor, and a short **radial** SSM propagates context across rings. An
in-plane rotation maps to a cyclic shift along each ring, so averaging the
along-ring outputs makes the descriptor (approximately) rotation invariant.

This module reproduces that mechanism (rather than collapsing each ring to a raw
mean), and adds three things needed for an efficient drop-in context block:

  1. **Polar resampling.** Each position is binned into (ring r, angle bin k),
     giving a fixed (R x K) polar grid that is batchable regardless of H, W. A
     90 deg rotation is exactly a shift of K/4 angle bins (K divisible by 4), so
     ring membership is preserved and rotation becomes a cyclic angular shift.
  2. **Angular selective scan (the paper's core).** A bidirectional *circular*
     diagonal selective SSM runs along the K-axis within every ring; its outputs
     are averaged over angle into a ring descriptor. The scan is computed in
     closed form (a circular decay matrix), so there is **no Python loop over the
     sequence** -- the FPS regression of a sequential scan is removed.
  3. **Radial selective scan + partial channel filtering.** A bidirectional
     diagonal SSM mixes the R ring descriptors (centre<->edge); only the salient
     channels (GAP-based gate) traverse the ring pathway, the rest stay on a
     cheap residual branch.

The radial ring context is broadcast back per ring (a rotation-invariant
residual), giving rotation-robust global context complementary to the cardinal
guarantee of the C4-equivariant stem. Everything is pure PyTorch and fully
parallel (closed-form diagonal scans), so the module is cheap at the bottleneck.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def ring_index_map(h, w, num_rings, device):
    """Map each (y,x) position to a ring id in [0, num_rings) by its radius."""
    ys = torch.linspace(-1, 1, h, device=device).view(h, 1).expand(h, w)
    xs = torch.linspace(-1, 1, w, device=device).view(1, w).expand(h, w)
    r = torch.sqrt(ys ** 2 + xs ** 2)
    r = r / (r.max() + 1e-6)
    idx = torch.clamp((r * num_rings).long(), 0, num_rings - 1)  # (h, w)
    return idx.view(-1)  # (h*w,)


def polar_index_map(h, w, num_rings, num_angles, device):
    """Bin every position into (ring, angle) -> flat cell id in [0, R*K).

    A 90 deg rotation shifts the angle bin by exactly K/4 (when K % 4 == 0) and
    leaves the ring id unchanged, so the polar histogram of an in-plane rotation
    is a cyclic angular shift of the original -- the property PRiSS exploits.
    """
    ys = torch.linspace(-1, 1, h, device=device).view(h, 1).expand(h, w)
    xs = torch.linspace(-1, 1, w, device=device).view(1, w).expand(h, w)
    r = torch.sqrt(ys ** 2 + xs ** 2)
    r = r / (r.max() + 1e-6)
    ring = torch.clamp((r * num_rings).long(), 0, num_rings - 1)            # (h,w)
    ang = torch.atan2(ys, xs) + math.pi                                     # [0, 2pi)
    angle = torch.clamp((ang / (2 * math.pi) * num_angles).long(), 0, num_angles - 1)
    cell = (ring * num_angles + angle).view(-1)                            # (h*w,)
    return cell, ring.view(-1)


def _circular_decay(a_logit, length):
    """Symmetric circular decay matrix for a diagonal SSM of given length.

    Returns M of shape (length, length, C) with
        M[t, k] = a^{(t-k) mod L} + a^{(k-t) mod L}
    (forward + backward circular propagation, removing CW/CCW start bias),
    normalised by (1 - a^L): the steady-state circular solution of
    h_t = a h_{t-1} + x_t.  a = sigmoid(a_logit), clamped for stability.
    """
    a = torch.sigmoid(a_logit).clamp(0.02, 0.98)                           # (C,)
    dev, dt = a.device, a.dtype
    t = torch.arange(length, device=dev)
    d = (t.view(length, 1) - t.view(1, length)) % length                  # (L,L) in [0,L)
    d = d.to(dt)
    loga = torch.log(a)                                                    # (C,)
    fwd = torch.exp(d.unsqueeze(-1) * loga)                                # (L,L,C)
    bwd = torch.exp(((length - d) % length).unsqueeze(-1) * loga)         # opposite direction
    denom = (1.0 - torch.exp(length * loga)).clamp_min(1e-3)              # (C,)
    return (fwd + bwd) / denom                                            # (L,L,C)


class CircularAngularSSM(nn.Module):
    """Bidirectional circular diagonal *selective* SSM along the angular axis.

    Operates on a polar tensor (B, R, K, C): for every ring it runs a closed-form
    circular diagonal scan over the K angle bins and averages the outputs into a
    ring descriptor (B, R, C). Selective (input-dependent) input gate b_t and
    output gate c_t follow the Mamba formulation; the recurrent decay a is a
    stable per-channel parameter, which keeps the closed-form circular solution
    cheap and fully parallel (no sequence loop).
    """

    def __init__(self, channels):
        super().__init__()
        self.a_logit = nn.Parameter(torch.zeros(channels))                # a = sigmoid -> 0.5
        self.to_b = nn.Linear(channels, channels)                         # selective input gate
        self.to_c = nn.Linear(channels, channels)                         # selective output gate
        self.out = nn.Linear(channels, channels)

    def forward(self, polar):
        # polar: (B, R, K, C)
        b, r, k, c = polar.shape
        M = _circular_decay(self.a_logit, k).to(polar.dtype)              # (K,K,C)
        bgate = torch.sigmoid(self.to_b(polar))                           # (B,R,K,C)
        u = bgate * polar                                                 # selective input
        # h_t = sum_k M[t,k] * u_k   (circular, parallel over the whole ring)
        h = torch.einsum("tkc,brkc->brtc", M, u)                          # (B,R,K,C)
        y = torch.sigmoid(self.to_c(polar)) * h                          # selective output
        desc = self.out(y).mean(dim=2)                                    # avg over angle -> (B,R,C)
        return desc


class RadialSSM(nn.Module):
    """Bidirectional diagonal SSM across the R ring descriptors (centre<->edge)."""

    def __init__(self, channels):
        super().__init__()
        self.a_logit = nn.Parameter(torch.zeros(channels))
        self.b = nn.Parameter(torch.ones(channels))
        self.out = nn.Linear(channels, channels)

    def _decay(self, length, device, dtype):
        # Lower/upper-triangular decay for an open (non-circular) bidirectional scan.
        a = torch.sigmoid(self.a_logit).clamp(0.02, 0.999)               # (C,)
        t = torch.arange(length, device=device)
        diff = (t.view(length, 1) - t.view(1, length)).to(dtype)        # (R,R): t-k
        loga = torch.log(a)
        zero = torch.zeros(1, device=device, dtype=dtype)
        fwd_c = (diff >= 0).unsqueeze(-1)                                # (R,R,1)
        bwd_c = (diff <= 0).unsqueeze(-1)
        fwd = torch.where(fwd_c, torch.exp(diff.unsqueeze(-1) * loga), zero)       # (R,R,C)
        bwd = torch.where(bwd_c, torch.exp((-diff).unsqueeze(-1) * loga), zero)
        return fwd + bwd                                                  # (R,R,C)

    def forward(self, desc):
        # desc: (B, R, C)
        r = desc.shape[1]
        M = self._decay(r, desc.device, desc.dtype)                      # (R,R,C)
        u = self.b * desc
        h = torch.einsum("tkc,bkc->btc", M, u)                           # (B,R,C)
        return self.out(h)


class RingScanSSM(nn.Module):
    """Rotation-robust partial ring-scan state-space context module (PRiSS).

    Args:
        channels: feature channels.
        num_rings: number of concentric rings R.
        num_angles: angle bins per ring K (forced divisible by 4 for an exact
            90 deg angular shift).
        channel_ratio: fraction of channels routed through the ring pathway
            (partial channel filtering); the rest stay on the residual branch.
    """

    def __init__(self, channels, num_rings=6, num_angles=8, channel_ratio=0.5):
        super().__init__()
        if num_angles % 4 != 0:
            num_angles += (4 - num_angles % 4)
        self.num_rings = num_rings
        self.num_angles = num_angles
        self.ssm_channels = max(1, int(channels * channel_ratio))
        self.proj_in = nn.Conv2d(channels, self.ssm_channels, 1)
        # Salience gate (partial channel filtering): emphasise informative channels.
        self.salience = nn.Sequential(nn.Linear(self.ssm_channels, self.ssm_channels),
                                      nn.Sigmoid())
        self.angular = CircularAngularSSM(self.ssm_channels)
        self.ring_norm = nn.LayerNorm(self.ssm_channels)
        self.radial = RadialSSM(self.ssm_channels)
        self.proj_out = nn.Conv2d(self.ssm_channels, channels, 1)
        self._cache = {}

    def _polar(self, h, w, device):
        key = (h, w, device)
        if key not in self._cache:
            cell, ring = polar_index_map(h, w, self.num_rings, self.num_angles, device)
            onehot = F.one_hot(cell, self.num_rings * self.num_angles).float()  # (N, R*K)
            counts = onehot.sum(0).clamp(min=1.0)                               # (R*K,)
            self._cache[key] = (ring, onehot, counts)
        return self._cache[key]

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.proj_in(x)                                              # (B, c', H, W)
        cc = z.shape[1]
        ring, onehot, counts = self._polar(h, w, x.device)
        oh = onehot.to(z.dtype)
        z_flat = z.view(b, cc, h * w)                                    # (B, c', N)

        # Partial channel filtering: salience gate from the global descriptor.
        s = self.salience(z_flat.mean(dim=2))                           # (B, c')

        # Polar resample -> (B, R, K, c').
        polar = torch.einsum("bcn,nm->bmc", z_flat, oh) / counts.view(1, -1, 1)  # (B, R*K, c')
        polar = polar.view(b, self.num_rings, self.num_angles, cc)

        # Ring descriptor = order-aware angular selective scan + permutation-%
        # invariant ring mean. The mean over angle bins is exactly invariant to
        # the cyclic shift induced by rotation, restoring rotation stability,
        # while the scan retains along-ring order information.
        desc = self.angular(polar) + polar.mean(dim=2)                  # (B, R, c')
        desc = self.ring_norm(desc)
        # Radial scan across rings (centre<->edge).
        ring_ctx = self.radial(desc)                                    # (B, R, c')

        # Broadcast per-ring context back to positions (rotation-invariant residual).
        ctx_flat = ring_ctx.transpose(1, 2)[:, :, ring]                 # (B, c', N) gather by ring id
        ctx = (ctx_flat * s.unsqueeze(-1)).view(b, cc, h, w)
        return x + self.proj_out(ctx)                                   # residual (partial-channel)


class PlainBottleneck(nn.Module):
    """Parameter-matched plain-conv control for PRiSS (ablation).

    Drop-in replacement with the SAME proj_in / proj_out as ``RingScanSSM`` and a
    comparable parameter count, but with the ring-scan machinery (angular +
    radial selective SSMs, polar resampling) replaced by ordinary
    depthwise-separable conv blocks. Comparing PRiSS against this control
    isolates PRiSS's boundary (HD95) benefit from the effect of merely adding
    parameters/capacity at the bottleneck. Extra kwargs (num_rings, num_angles)
    are accepted and ignored so it is a signature-compatible drop-in.
    """

    def __init__(self, channels, num_rings=6, num_angles=8, channel_ratio=0.5, n_blocks=5):
        super().__init__()
        c2 = max(1, int(channels * channel_ratio))
        self.proj_in = nn.Conv2d(channels, c2, 1)
        blocks = []
        for _ in range(n_blocks):
            blocks += [nn.Conv2d(c2, c2, 3, padding=1, groups=c2), nn.GELU(),
                       nn.Conv2d(c2, c2, 1), nn.GELU()]
        self.body = nn.Sequential(*blocks)
        self.proj_out = nn.Conv2d(c2, channels, 1)

    def forward(self, x):
        return x + self.proj_out(self.body(self.proj_in(x)))


class InvariantRingPool(nn.Module):
    """PRIS-Mamba-style control for PRiSS (ablation).

    Identical to ``RingScanSSM`` except the input-gated circular angular scan is
    REMOVED: the ring descriptor is the permutation-invariant within-ring mean
    only (PRIS-style aggregation), followed by the same radial propagation and
    partial-channel salience gating. Comparing PRiSS against this control
    isolates the contribution of the angular recurrence itself from ring
    organisation, radial exchange and partial-channel filtering, which are
    inherited from prior work. Signature-compatible drop-in.
    """

    def __init__(self, channels, num_rings=6, num_angles=8, channel_ratio=0.5):
        super().__init__()
        if num_angles % 4 != 0:
            num_angles += (4 - num_angles % 4)
        self.num_rings = num_rings
        self.num_angles = num_angles
        self.ssm_channels = max(1, int(channels * channel_ratio))
        self.proj_in = nn.Conv2d(channels, self.ssm_channels, 1)
        self.salience = nn.Sequential(nn.Linear(self.ssm_channels, self.ssm_channels),
                                      nn.Sigmoid())
        self.ring_norm = nn.LayerNorm(self.ssm_channels)
        self.radial = RadialSSM(self.ssm_channels)
        self.proj_out = nn.Conv2d(self.ssm_channels, channels, 1)
        self._cache = {}

    def _polar(self, h, w, device):
        key = (h, w, device)
        if key not in self._cache:
            cell, ring = polar_index_map(h, w, self.num_rings, self.num_angles, device)
            onehot = F.one_hot(cell, self.num_rings * self.num_angles).float()
            counts = onehot.sum(0).clamp(min=1.0)
            self._cache[key] = (ring, onehot, counts)
        return self._cache[key]

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.proj_in(x)
        cc = z.shape[1]
        ring, onehot, counts = self._polar(h, w, x.device)
        oh = onehot.to(z.dtype)
        z_flat = z.view(b, cc, h * w)
        s = self.salience(z_flat.mean(dim=2))
        polar = torch.einsum("bcn,nm->bmc", z_flat, oh) / counts.view(1, -1, 1)
        polar = polar.view(b, self.num_rings, self.num_angles, cc)
        # PRIS-style: permutation-invariant within-ring mean ONLY (no angular scan).
        desc = self.ring_norm(polar.mean(dim=2))
        ring_ctx = self.radial(desc)
        ctx_flat = ring_ctx.transpose(1, 2)[:, :, ring]
        ctx = (ctx_flat * s.unsqueeze(-1)).view(b, cc, h, w)
        return x + self.proj_out(ctx)
