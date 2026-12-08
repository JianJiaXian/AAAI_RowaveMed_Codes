"""Parameter / FLOPs counting.

We use a dependency-free forward-hook MAC counter as the primary method, because
the rotation-aware stem performs its convolutions via the functional API
(F.conv2d on a shared, rotated weight) inside a custom module, which off-the-shelf
profilers (thop/fvcore) silently count as zero. The hook counter handles the
standard layers and adds a dedicated rule for RotationAwareConv2d so its K
orientation convolutions are counted correctly.

Haar DWT/IWT use tiny fixed 2x2 grouped kernels; their cost is negligible and is
not separately counted (FLOPs are therefore a close lower-bound approximation,
as noted in the paper).
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _conv_macs(module, out_shape):
    # out_shape: (B, outC, outH, outW)
    b, oc, oh, ow = out_shape
    kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
    in_per_group = module.in_channels // module.groups
    return b * oc * oh * ow * in_per_group * kh * kw


def _convt_macs(module, in_shape):
    # transposed conv cost scales with the input spatial size.
    b, ic, ih, iw = in_shape
    kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
    out_per_group = module.out_channels // module.groups
    return b * ic * ih * iw * out_per_group * kh * kw


@torch.no_grad()
def count_gflops(model: torch.nn.Module, forward_fn: Optional[Callable],
                 input_tensor: torch.Tensor, model_kwargs: Optional[dict] = None) -> float:
    """Return GFLOPs (= 2 x MACs) for one forward pass via forward hooks."""
    from models.rotation_aware_conv import RotationAwareConv2d
    from models.equivariant_conv import LiftingConv2d, GroupConv2d, NUM_ROT

    model_kwargs = model_kwargs or {}
    total_macs = [0]
    handles = []

    def hook_conv(m, inp, out):
        total_macs[0] += _conv_macs(m, out.shape)

    def hook_lift(m, inp, out):
        # NUM_ROT conv2d's, each output (B, Cout, H, W).
        b, co, g, h, w = out.shape
        ci, k = m.weight.shape[1], m.weight.shape[2]
        total_macs[0] += NUM_ROT * b * co * h * w * ci * k * k

    def hook_gconv(m, inp, out):
        b, co, g, h, w = out.shape
        ci, k = m.in_channels, m.weight.shape[3]
        total_macs[0] += NUM_ROT * b * co * h * w * (ci * NUM_ROT) * k * k

    def hook_convt(m, inp, out):
        total_macs[0] += _convt_macs(m, inp[0].shape)

    def hook_linear(m, inp, out):
        total_macs[0] += inp[0].shape[0] * m.in_features * m.out_features

    def hook_rot(m, inp, out):
        # K orientation convolutions against the shared weight.
        b, oc, oh, ow = out.shape
        oc_w, ic_w, kh, kw = m.weight.shape
        total_macs[0] += len(m.angles) * b * oc * oh * ow * ic_w * kh * kw

    for mod in model.modules():
        if isinstance(mod, RotationAwareConv2d):
            handles.append(mod.register_forward_hook(hook_rot))
        elif isinstance(mod, LiftingConv2d):
            handles.append(mod.register_forward_hook(hook_lift))
        elif isinstance(mod, GroupConv2d):
            handles.append(mod.register_forward_hook(hook_gconv))
        elif isinstance(mod, nn.ConvTranspose2d):
            handles.append(mod.register_forward_hook(hook_convt))
        elif isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(hook_conv))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(hook_linear))

    was_training = model.training
    model.eval()
    try:
        model(input_tensor, **model_kwargs)
    except TypeError:
        model(input_tensor)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return float(total_macs[0]) * 2 / 1e9  # MACs -> FLOPs -> giga
