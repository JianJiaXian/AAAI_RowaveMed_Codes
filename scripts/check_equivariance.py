"""Whole-model equivariance error (Table 5). No training and no data needed.

For a randomly initialised network and Gaussian-noise inputs x, the script
compares predicting a transformed input, model(L x), with transforming the
prediction, L model(x), and reports the relative error

    mean |model(L x) - L model(x)|  /  mean |L model(x)|

averaged over the three non-trivial cardinal rotations. Three stems are compared
on the same bottleneck (prompt-enabled configuration): a plain convolutional
stem, a C4 group-convolutional stem, and learned canonicalization. The D4 group
(rotations and reflections) is checked for the canonicalization wrapper.

    python scripts/check_equivariance.py          # CPU is enough
"""
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model  # noqa: E402

CFG = os.path.join(ROOT, "configs", "kvasir.yaml")
torch.manual_seed(0)


def make(**model_over):
    cfg = yaml.safe_load(open(CFG))
    cfg["model"] = dict(cfg.get("model", {}))
    cfg["model"].update(model_over)
    return build_model("rowave_med", cfg)


def nparams(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def rel_err(model, x, t_in, t_out):
    with torch.no_grad():
        ref = t_out(model(x, None))
        out = model(t_in(x), None)
    return ((out - ref).abs().mean() / (ref.abs().mean() + 1e-8)).item()


def rot(k):
    return lambda z: torch.rot90(z, k, dims=(2, 3))


def flip(z):
    return torch.flip(z, dims=(3,))


def c4_error(model, x):
    model.eval()
    return sum(rel_err(model, x, rot(k), rot(k)) for k in (1, 2, 3)) / 3


x = torch.randn(2, 3, 256, 256)

# Same bottleneck for all three stems, so the stem is the only variable.
BASE = dict(base_channels=16, use_wavelet=True, prompt_band_gating=True,
            wavelet_levels=2, use_ring_ssm=True, prompt_fusion="low_freq")
STEMS = {
    "Plain conv (under C4)": dict(use_rotation_stem=False, use_equivariant_stem=False, use_canonical_stem=False),
    "C4 group-conv+pool (under C4)": dict(use_rotation_stem=True, use_equivariant_stem=True, use_canonical_stem=False),
    "Canonicalization, C4": dict(use_rotation_stem=False, use_equivariant_stem=False, use_canonical_stem=True),
}
print(f"{'stem / mechanism':32s} {'params(M)':>10s} {'whole-model error':>18s}")
for name, over in STEMS.items():
    m = make(**{**BASE, **over})
    print(f"{name:32s} {nparams(m):10.3f} {c4_error(m, x):18.2e}")

# D4: cardinal rotations and reflections (main single-modality configuration).
D4 = dict(use_rotation_stem=False, use_equivariant_stem=False, use_canonical_stem=True,
          canon_group="D4", prompt_band_gating=False, gate_mode="content", wavelet_levels=2,
          use_ring_ssm=True, base_channels=16, prompt_fusion="none")
m = make(**D4)
m.eval()
x = torch.randn(2, 3, 256, 256)
fr = lambda z: flip(rot(1)(z))  # noqa: E731
errs = [rel_err(m, x, t, t) for t in (rot(1), rot(2), rot(3), flip, fr)]
print(f"{'Canonicalization, D4 (rot+refl)':32s} {nparams(m):10.3f} {max(errs):18.2e}")
