"""RoWave-Med: Rotation-Aware Wavelet Fusion for efficient multimodal
medical segmentation.

Pipeline:
    image -> rotation-aware stem -> U-Net encoder
          -> wavelet-accelerated prompt fusion at the bottleneck
             (low-frequency prompt FiLM + high-frequency detail refinement)
          -> U-Net decoder with skip connections -> mask

All novel components are individually toggleable so the component / wavelet /
fusion ablations can be run from a single class:

    use_rotation_stem : swap the plain stem for the rotation-aware stem.
    use_wavelet       : enable the wavelet fusion bottleneck.
    high_freq_branch  : refine LH/HL/HH subbands.
    prompt_fusion     : 'none' | 'low_freq' | 'full_res'.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.unet import DoubleConv, Down, Up
from models.rotation_aware_conv import RotationAwareStem
from models.equivariant_conv import EquivariantC4Stem
from models.wavelet_blocks import WaveletPromptFusion, SpectralPromptFusion
from models.prompt_encoder import PromptEncoder


class RoWaveMed(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_channels=32,
                 rotation_angles=(0, 90, 180, 270), orientation_fusion="mean",
                 use_rotation_stem=True, use_wavelet=True, wavelet_high_freq_branch=True,
                 prompt_fusion="low_freq", prompt_dim=64, vocab_size=256,
                 use_equivariant_stem=False, prompt_band_gating=False,
                 wavelet_levels=1, equivariant_pool="max",
                 use_ring_ssm=False, num_rings=6, light_bottleneck=True,
                 use_canonical_stem=False, gate_mode="prompt", canon_group=None,
                 ring_mode="priss", **kwargs):
        super().__init__()
        c = base_channels
        self.use_wavelet = use_wavelet
        self.prompt_fusion = prompt_fusion
        self.use_canonical_stem = bool(use_canonical_stem)
        # v2 = rigorous equivariant stem + prompt-conditioned spectral fusion
        #      + (optional) partial ring-scan state-space context.
        self.spectral = bool(prompt_band_gating) or int(wavelet_levels) > 1 or bool(use_ring_ssm)

        # --- Stem: canonicalization (v3) > equivariant (v2) > approx rot > plain ---
        # Learned C4 canonicalization (Kaba et al., ICML'23) wraps a *fully
        # expressive* plain stem: rotation robustness with no capacity penalty.
        if self.use_canonical_stem:
            if canon_group and str(canon_group).upper() in ("C4", "D4"):
                from models.canonical_stem import OrbitCanonicalization
                self.canon = OrbitCanonicalization(in_channels, group=canon_group)
            else:
                from models.canonical_stem import Canonicalization
                self.canon = Canonicalization(in_channels)
            self.inc = DoubleConv(in_channels, c)
        elif use_equivariant_stem:
            self.inc = EquivariantC4Stem(in_channels, c, pool=equivariant_pool)
        elif use_rotation_stem:
            self.inc = RotationAwareStem(in_channels, c, angles=rotation_angles, fusion=orientation_fusion)
        else:
            self.inc = DoubleConv(in_channels, c)

        # --- Encoder ---
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.down4 = Down(c * 8, c * 8)

        # --- Prompt encoder (shared) ---
        self.prompt_encoder = PromptEncoder(vocab_size=vocab_size, embed_dim=prompt_dim, out_dim=prompt_dim)

        # --- Wavelet-accelerated prompt fusion at the bottleneck ---
        if use_wavelet and self.spectral:
            # v2: unified prompt-conditioned spectral fusion (band gating + multi-level).
            self.wavelet_fusion = SpectralPromptFusion(
                c * 8, prompt_dim=prompt_dim,
                levels=int(wavelet_levels),
                band_gating=bool(prompt_band_gating),
                high_freq_branch=wavelet_high_freq_branch,
                ll_film=(prompt_fusion != "none"),
                ring_ssm=bool(use_ring_ssm),
                num_rings=int(num_rings),
                light_convs=bool(light_bottleneck),
                gate_mode=gate_mode,
                ring_mode=ring_mode,
            )
        elif use_wavelet:
            self.wavelet_fusion = WaveletPromptFusion(
                c * 8, prompt_dim=prompt_dim,
                high_freq_branch=wavelet_high_freq_branch,
                prompt_fusion=prompt_fusion,
            )
        elif prompt_fusion != "none":
            # No wavelet: fall back to a plain bottleneck FiLM so the prompt
            # still has an effect (used by the "without wavelet" ablation).
            from models.wavelet_blocks import FiLM
            self.bottleneck_film = FiLM(c * 8, prompt_dim)

        # --- Decoder ---
        self.up1 = Up(c * 8, c * 8, c * 4)
        self.up2 = Up(c * 4, c * 4, c * 2)
        self.up3 = Up(c * 2, c * 2, c)
        self.up4 = Up(c, c, c)
        self.outc = nn.Conv2d(c, num_classes, 1)

    def forward(self, x, prompt=None):
        pvec = None
        if prompt is not None and self.prompt_fusion != "none":
            if isinstance(prompt, str):
                prompt = [prompt] * x.shape[0]
            pvec = self.prompt_encoder(prompt)

        # Canonicalize the input to a learned cardinal pose; the predicted mask
        # is rotated back at the end so the whole model is C4-equivariant.
        r = None
        if self.use_canonical_stem:
            r, ste = self.canon.canonicalize(x)
            x = self.canon.apply_in(x, r, ste)

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        if self.use_wavelet:
            x5 = self.wavelet_fusion(x5, pvec)
        elif pvec is not None and hasattr(self, "bottleneck_film"):
            x5 = self.bottleneck_film(x5, pvec)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        if self.use_canonical_stem:
            logits = self.canon.apply_out(logits, r)
        return logits
