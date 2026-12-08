"""Model registry and factory.

All models expose ``forward(image, prompt=None)`` where ``prompt`` is a list of
strings (one per sample). Image-only models ignore it.
"""
from __future__ import annotations

from models.unet import UNet
from models.attention_unet import AttentionUNet
from models.mobile_unet import MobileUNet
from models.rowave_med import RoWaveMed

# Models that consume the (optional) text prompt.
MULTIMODAL = {"rowave_med", "rowavemed", "rowave"}


def build_model(name: str, cfg: dict):
    name = name.lower()
    m = cfg.get("model", {})
    common = dict(
        in_channels=3,
        num_classes=1,
        base_channels=int(m.get("base_channels", 32)),
    )
    if name == "unet":
        return UNet(**common)
    if name in ("attention_unet", "attunet", "att_unet"):
        return AttentionUNet(**common)
    if name in ("mobile_unet", "mobileunet", "mobilenet_unet"):
        return MobileUNet(in_channels=3, num_classes=1, base_channels=int(m.get("base_channels", 24)))
    if name in ("smp", "smpseg", "pretrained_unet"):
        # ImageNet-pretrained references (SegFormer-MiT-B2, EfficientNet-B4 U-Net).
        from models.pretrained_seg import SMPSeg
        return SMPSeg(
            arch=m.get("arch", "unet"),
            encoder=m.get("encoder", "efficientnet-b4"),
            encoder_weights=m.get("encoder_weights", "imagenet"),
            in_channels=3, num_classes=1,
        )
    if name in ("rowave_med", "rowavemed", "rowave"):
        return RoWaveMed(
            rotation_angles=tuple(m.get("rotation_angles", (0, 90, 180, 270))),
            orientation_fusion=m.get("orientation_fusion", "mean"),
            use_rotation_stem=bool(m.get("use_rotation_stem", True)),
            use_wavelet=bool(m.get("use_wavelet", True)),
            wavelet_high_freq_branch=bool(m.get("wavelet_high_freq_branch", True)),
            prompt_fusion=m.get("prompt_fusion", "low_freq"),
            prompt_dim=int(m.get("prompt_dim", 64)),
            vocab_size=int(m.get("vocab_size", 256)),
            use_equivariant_stem=bool(m.get("use_equivariant_stem", False)),
            use_canonical_stem=bool(m.get("use_canonical_stem", False)),
            canon_group=m.get("canon_group", None),
            gate_mode=m.get("gate_mode", "prompt"),
            prompt_band_gating=bool(m.get("prompt_band_gating", False)),
            wavelet_levels=int(m.get("wavelet_levels", 1)),
            equivariant_pool=m.get("equivariant_pool", "max"),
            use_ring_ssm=bool(m.get("use_ring_ssm", False)),
            num_rings=int(m.get("num_rings", 6)),
            ring_mode=m.get("ring_mode", "priss"),
            light_bottleneck=bool(m.get("light_bottleneck", True)),
            **common,
        )
    raise ValueError(f"Unknown model '{name}'")


def uses_prompt(name: str) -> bool:
    return name.lower() in MULTIMODAL
