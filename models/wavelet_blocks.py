"""Haar wavelet blocks for wavelet-accelerated multimodal fusion.

``HaarDWT`` performs a single-level 2D Haar decomposition of a feature map into
four C-channel subbands (LL, LH, HL, HH), each at half spatial resolution.
``HaarIWT`` is the exact inverse.

``WaveletPromptFusion`` is the core efficiency idea of RoWave-Med:

* Prompt-guided (FiLM) fusion is applied **only** to the low-frequency LL
  subband, which carries coarse semantic content. Because LL is quarter-size,
  multimodal fusion costs ~4x less than full-resolution fusion.
* The high-frequency LH/HL/HH subbands (boundary detail) are refined by a cheap
  depth-wise convolution, preserving edges without expensive text fusion.
* The subbands are recombined by the inverse transform.

Config flags let the ablations toggle the high-frequency branch and the prompt
fusion location (none / low_freq / full_res).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _haar_filters(device, dtype):
    # Normalized Haar analysis filters.
    h = 0.5
    ll = torch.tensor([[h, h], [h, h]], device=device, dtype=dtype)
    lh = torch.tensor([[h, h], [-h, -h]], device=device, dtype=dtype)
    hl = torch.tensor([[h, -h], [h, -h]], device=device, dtype=dtype)
    hh = torch.tensor([[h, -h], [-h, h]], device=device, dtype=dtype)
    return torch.stack([ll, lh, hl, hh])  # (4, 2, 2)


# Cache the per-channel (4C,1,2,2) Haar conv weight so it is not rebuilt every
# DWT/IWT call (avoids repeated tensor construction at the bottleneck).
_HAAR_WCACHE = {}


def _haar_weight(c, device, dtype):
    key = (c, device, dtype)
    w = _HAAR_WCACHE.get(key)
    if w is None:
        w = _haar_filters(device, dtype).unsqueeze(1).repeat(c, 1, 1, 1)  # (4C,1,2,2)
        _HAAR_WCACHE[key] = w
    return w


class HaarDWT(nn.Module):
    """Single-level 2D Haar DWT. Input (B,C,H,W) -> 4 x (B,C,H/2,W/2)."""

    def forward(self, x):
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(x, (0, w % 2, 0, h % 2))
            _, _, h, w = x.shape
        weight = _haar_weight(c, x.device, x.dtype)        # (4C,1,2,2) cached
        out = F.conv2d(x, weight, stride=2, groups=c)      # (B, 4C, H/2, W/2)
        out = out.view(b, c, 4, h // 2, w // 2)
        ll, lh, hl, hh = out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]
        return ll, lh, hl, hh


class HaarIWT(nn.Module):
    """Inverse of :class:`HaarDWT`."""

    def forward(self, ll, lh, hl, hh):
        b, c, h, w = ll.shape
        weight = _haar_weight(c, ll.device, ll.dtype)      # (4C,1,2,2) cached
        stacked = torch.stack([ll, lh, hl, hh], dim=2).view(b, c * 4, h, w)
        out = F.conv_transpose2d(stacked, weight, stride=2, groups=c)
        return out  # (B, C, 2H, 2W)


class FiLM(nn.Module):
    """Feature-wise linear modulation from a prompt vector."""

    def __init__(self, channels, prompt_dim):
        super().__init__()
        self.to_gamma = nn.Linear(prompt_dim, channels)
        self.to_beta = nn.Linear(prompt_dim, channels)

    def forward(self, feat, pvec):
        gamma = self.to_gamma(pvec).unsqueeze(-1).unsqueeze(-1)
        beta = self.to_beta(pvec).unsqueeze(-1).unsqueeze(-1)
        return feat * (1 + gamma) + beta


class DepthwiseRefine(nn.Module):
    """Cheap high-frequency refinement (depthwise 3x3 + pointwise)."""

    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class FusedHFRefine(nn.Module):
    """Refine the three high-frequency subbands (LH, HL, HH) in ONE grouped
    depthwise-separable pass instead of three separate modules. Stacking the
    bands along the channel axis turns 3x(dw+pw+bn+relu) launches into one,
    cutting kernel-launch overhead at the bottleneck (the dominant batch-1 cost),
    while the grouped pointwise conv keeps the bands from mixing."""

    def __init__(self, channels):
        super().__init__()
        c3 = channels * 3
        self.dw = nn.Conv2d(c3, c3, 3, padding=1, groups=c3, bias=False)
        self.pw = nn.Conv2d(c3, c3, 1, groups=3, bias=False)   # per-band pointwise
        self.bn = nn.BatchNorm2d(c3)
        self.act = nn.ReLU(inplace=True)

    def forward(self, lh, hl, hh):
        x = torch.cat([lh, hl, hh], dim=1)
        x = self.act(self.bn(self.pw(self.dw(x))))
        return torch.chunk(x, 3, dim=1)


def _conv_block(in_ch, out_ch, light=False):
    """3x3 conv block. ``light=True`` uses a depthwise-separable conv, cutting a
    256->256 bottleneck conv from ~590K to ~67K params (the cost saving that
    makes the spectral bottleneck cheaper than a plain conv bottleneck)."""
    if light:
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class WaveletPromptFusion(nn.Module):
    """Wavelet-accelerated prompt fusion block.

    Args:
        channels: feature channels.
        prompt_dim: prompt vector dimension.
        high_freq_branch: refine LH/HL/HH if True.
        prompt_fusion: 'none' | 'low_freq' | 'full_res'.
    """

    def __init__(self, channels, prompt_dim=64, high_freq_branch=True, prompt_fusion="low_freq"):
        super().__init__()
        self.prompt_fusion = prompt_fusion
        self.high_freq_branch = high_freq_branch
        self.dwt = HaarDWT()
        self.iwt = HaarIWT()
        self.ll_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        if prompt_fusion != "none":
            self.film = FiLM(channels, prompt_dim)
        if high_freq_branch:
            self.hf_lh = DepthwiseRefine(channels)
            self.hf_hl = DepthwiseRefine(channels)
            self.hf_hh = DepthwiseRefine(channels)
        # Full-resolution fusion baseline (for ablation) operates on the full map.
        if prompt_fusion == "full_res":
            self.film_full = FiLM(channels, prompt_dim)
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, pvec=None):
        identity = x

        if self.prompt_fusion == "full_res" and pvec is not None:
            # Costly baseline: fuse at full resolution before wavelet processing.
            x = self.film_full(x, pvec)

        ll, lh, hl, hh = self.dwt(x)
        ll = self.ll_conv(ll)
        if self.prompt_fusion == "low_freq" and pvec is not None:
            ll = self.film(ll, pvec)

        if self.high_freq_branch:
            lh = self.hf_lh(lh)
            hl = self.hf_hl(hl)
            hh = self.hf_hh(hh)

        recon = self.iwt(ll, lh, hl, hh)
        if recon.shape[-2:] != identity.shape[-2:]:
            recon = F.interpolate(recon, size=identity.shape[-2:], mode="bilinear", align_corners=False)
        out = self.out_conv(recon) + identity
        return out


class PromptBandGate(nn.Module):
    """Prompt-conditioned frequency-band gating.

    The text prompt predicts a per-channel multiplicative gate for EACH of the
    four wavelet subbands (LL, LH, HL, HH). Thus the prompt decides *which
    frequency bands to amplify or suppress* for a given clinical query, rather
    than only shifting the low-frequency content. The mean gate magnitude per
    band (stored in ``last_gates``) gives a direct frequency-attribution signal:
    how strongly the prompt acts on each band.
    """

    def __init__(self, channels, prompt_dim):
        super().__init__()
        self.channels = channels
        self.to_gates = nn.Linear(prompt_dim, 4 * channels)
        # Init near 1.0 (sigmoid(2)~0.88) so gating starts as a mild pass-through.
        nn.init.zeros_(self.to_gates.weight)
        nn.init.constant_(self.to_gates.bias, 2.0)
        self.last_gates = None  # (B, 4) mean per-band gate, for attribution

    def forward(self, subbands, pvec):
        # subbands: tuple(LL, LH, HL, HH), each (B,C,h,w); pvec: (B, prompt_dim)
        g = torch.sigmoid(self.to_gates(pvec))                  # (B, 4C)
        g = g.view(-1, 4, self.channels)                        # (B, 4, C)
        self.last_gates = g.mean(dim=2).detach()                # (B, 4)
        out = []
        for i, sb in enumerate(subbands):
            gate = g[:, i].unsqueeze(-1).unsqueeze(-1)          # (B, C, 1, 1)
            out.append(sb * gate)
        return out


class ContentBandGate(nn.Module):
    """Content-adaptive frequency-band gating (a frequency squeeze-and-excite).

    Unlike :class:`PromptBandGate`, the per-band per-channel gate is predicted
    from the *feature content itself* -- the pooled statistics of the four
    wavelet subbands -- so it is always active and informative even when no
    (or only a semantically-empty) prompt is available. This is what makes the
    band gate net-positive: it lets the bottleneck adaptively emphasise boundary
    (LH/HL/HH) vs. smooth (LL) energy per image, in the spirit of frequency-
    channel attention (FcaNet, CVPR'20) applied to a Haar decomposition.

    When ``use_prompt`` is set and a prompt vector is supplied, a zero-init prompt
    term is *added* to the gate logits, so a real (e.g. CLIP/BiomedCLIP) prompt
    can additionally route frequencies in the multimodal setting -- but the block
    never *depends* on the prompt to function.
    """

    def __init__(self, channels, prompt_dim=None, reduction=4, use_prompt=False):
        super().__init__()
        self.channels = channels
        self.use_prompt = bool(use_prompt) and prompt_dim is not None
        hidden = max(4, (4 * channels) // reduction)
        self.fc1 = nn.Linear(4 * channels, hidden)
        self.fc2 = nn.Linear(hidden, 4 * channels)
        # Start as a mild pass-through (sigmoid(2)~0.88), like PromptBandGate.
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, 2.0)
        self.prompt = nn.Linear(prompt_dim, 4 * channels) if self.use_prompt else None
        if self.prompt is not None:
            nn.init.zeros_(self.prompt.weight)
            nn.init.zeros_(self.prompt.bias)
        self.last_gates = None  # (B, 4) mean per-band gate, for attribution

    def forward(self, subbands, pvec=None):
        stats = torch.cat([sb.mean(dim=(2, 3)) for sb in subbands], dim=1)  # (B, 4C)
        logits = self.fc2(F.relu(self.fc1(stats)))                          # (B, 4C)
        if self.prompt is not None and pvec is not None:
            logits = logits + self.prompt(pvec)
        g = torch.sigmoid(logits).view(-1, 4, self.channels)                # (B, 4, C)
        self.last_gates = g.mean(dim=2).detach()
        return [sb * g[:, i].unsqueeze(-1).unsqueeze(-1) for i, sb in enumerate(subbands)]


class SpectralPromptFusion(nn.Module):
    """Unified rotation-aware *spectral* multimodal fusion (RoWave-Med v2).

    Combines, in one coherent mechanism:
      * multi-level Haar decomposition (``levels``),
      * prompt-conditioned frequency-band gating at every level (the prompt
        chooses which bands to emphasize),
      * FiLM semantic modulation on the deepest low-frequency subband,
      * lightweight depthwise refinement of high-frequency detail bands,
      * exact inverse reconstruction with a residual connection.

    Setting ``levels=1, band_gating=False`` recovers the v1 low-frequency-only
    fusion, so the older ablations remain expressible.
    """

    def __init__(self, channels, prompt_dim=64, levels=1, band_gating=True,
                 high_freq_branch=True, ll_film=True, ring_ssm=False, num_rings=6,
                 light_convs=True, gate_mode="prompt", ring_mode="priss"):
        super().__init__()
        self.levels = int(levels)
        self.band_gating = band_gating
        self.gate_mode = gate_mode  # 'prompt' (v2) | 'content' | 'content_prompt' (v3)
        self.high_freq_branch = high_freq_branch
        self.ll_film = ll_film
        self.use_ring_ssm = ring_ssm
        self.dwt = HaarDWT()
        self.iwt = HaarIWT()

        self.ll_conv = nn.ModuleList(
            _conv_block(channels, channels, light=light_convs) for _ in range(self.levels)
        )
        if ring_ssm:
            # Rotation-robust angular+radial context applied to the shallowest
            # (largest, most informative) LL band -- see _process. ring_mode
            # "conv" swaps PRiSS for a parameter-matched plain-conv bottleneck
            # (control isolating the boundary gain from capacity).
            if ring_mode == "conv":
                from models.ring_scan_ssm import PlainBottleneck
                self.ring = PlainBottleneck(channels, num_rings=num_rings)
            elif ring_mode == "pool":
                # PRIS-style invariant-pooling control: same ring
                # organisation/radial/salience, angular scan removed.
                from models.ring_scan_ssm import InvariantRingPool
                self.ring = InvariantRingPool(channels, num_rings=num_rings)
            else:
                from models.ring_scan_ssm import RingScanSSM
                self.ring = RingScanSSM(channels, num_rings=num_rings)
        if band_gating:
            if gate_mode == "prompt":
                self.band_gates = nn.ModuleList(PromptBandGate(channels, prompt_dim) for _ in range(self.levels))
            else:  # 'content' or 'content_prompt': gate from feature content
                self.band_gates = nn.ModuleList(
                    ContentBandGate(channels, prompt_dim, use_prompt=(gate_mode == "content_prompt"))
                    for _ in range(self.levels)
                )
        if high_freq_branch:
            self.hf = nn.ModuleList(FusedHFRefine(channels) for _ in range(self.levels))
        if ll_film:
            self.film = FiLM(channels, prompt_dim)
        self.out_conv = _conv_block(channels, channels, light=light_convs)
        self.band_attribution = None  # list of (B,4) gate means per level

    def _process(self, feat, pvec, level):
        ll, lh, hl, hh = self.dwt(feat)
        # Apply PRiSS on the shallowest LL (level 0): the largest low-frequency
        # map (e.g. 8x8 at the bottleneck), where the angular ring scan is
        # meaningful, rather than on the tiny deepest LL.
        if self.use_ring_ssm and level == 0:
            ll = self.ring(ll)               # rotation-robust angular+radial context
        if level + 1 < self.levels:
            ll = self._process(ll, pvec, level + 1)            # recurse into LL
        else:
            ll = self.ll_conv[level](ll)
            if self.ll_film and pvec is not None:
                ll = self.film(ll, pvec)
        if self.high_freq_branch:
            lh, hl, hh = self.hf[level](lh, hl, hh)
        if self.band_gating and (self.gate_mode != "prompt" or pvec is not None):
            ll, lh, hl, hh = self.band_gates[level]((ll, lh, hl, hh), pvec)
            if self.band_attribution is not None:
                self.band_attribution.append(self.band_gates[level].last_gates)
        recon = self.iwt(ll, lh, hl, hh)
        if recon.shape[-2:] != feat.shape[-2:]:
            recon = F.interpolate(recon, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        return recon

    def forward(self, x, pvec=None):
        self.band_attribution = [] if (self.band_gating and (self.gate_mode != "prompt" or pvec is not None)) else None
        recon = self._process(x, pvec, 0)
        return self.out_conv(recon) + x


class WaveletDown(nn.Module):
    """Wavelet downsampling: replace strided pooling with the LL subband.

    Used in the 'wavelet vs standard pooling' ablation. Returns LL only at half
    resolution, optionally with channel projection.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dwt = HaarDWT()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        ll, _, _, _ = self.dwt(x)
        return self.proj(ll)
