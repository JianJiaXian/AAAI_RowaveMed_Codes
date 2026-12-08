"""Print (or run) the exact commands behind every table of the paper.

    python scripts/reproduce.py --table 1            # print the commands
    python scripts/reproduce.py --table 4 --run      # run them one after another
    python scripts/reproduce.py --table all --folds 0   # only fold 0

Every command is one `cv_experiment.py` run (one model, one dataset, one fold).
Results are written to outputs/<exp_tag>/<run_name>.json; summarize them with
`python aggregate_cv.py --exp_tag <exp_tag>`.  Table 5 is not a training run:
use `python scripts/check_equivariance.py`.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys

# ---------------------------------------------------------------- model settings
# RoWaveMed, main single-modality configuration (Tables 1, 2, 3, 6; ~1.1M parameters).
ROWAVEMED = dict(base_channels=16, use_canonical_stem=True, use_equivariant_stem=False,
                 use_rotation_stem=False, prompt_band_gating=False, gate_mode="content",
                 wavelet_levels=2, use_ring_ssm=True, prompt_fusion="none")
# RoWaveMed, prompt-enabled configuration (Table 4; 1.34M parameters).
ROWAVEMED_PROMPT = dict(base_channels=16, use_canonical_stem=True, use_equivariant_stem=False,
                        use_rotation_stem=False, prompt_band_gating=True, gate_mode="content",
                        wavelet_levels=2, use_ring_ssm=True, prompt_fusion="low_freq")
SEGFORMER_B2 = dict(arch="segformer", encoder="mit_b2", encoder_weights="imagenet")
UNET_EFFB4 = dict(arch="unet", encoder="efficientnet-b4", encoder_weights="imagenet")

DATASETS = ["kvasir", "cvc", "isic", "ph2", "busi"]

# (tag, model, overrides, learning rate, epochs)
SCRATCH = [
    ("unet", "unet", {}, 3e-4, 80),
    ("attention_unet", "attention_unet", {}, 3e-4, 80),
    ("mobilenet_unet", "mobile_unet", {}, 3e-4, 80),
    ("rowavemed", "rowave_med", ROWAVEMED, 3e-4, 80),
]
PRETRAINED = [
    ("segformer_b2", "smp", SEGFORMER_B2, 1e-4, 60),
    ("unet_effb4", "smp", UNET_EFFB4, 1e-4, 60),
]


def cmd(dataset, tag, model, ov, lr, epochs, aug, fold, exp_tag, run_name=None):
    run_name = run_name or f"{tag}_{dataset}_{aug}_f{fold}"
    return ["python", "cv_experiment.py", "--config", f"configs/{dataset}.yaml",
            "--model", model, "--overrides", json.dumps(ov),
            "--aug", aug, "--fold", str(fold), "--n_folds", "5", "--seed", "0",
            "--epochs", str(epochs), "--lr", str(lr),
            "--exp_tag", exp_tag, "--run_name", run_name]


def table_main(datasets, folds):
    """Tables 1, 2 (Kvasir-SEG) and Table 6 (five datasets): light augmentation."""
    out = []
    for ds in datasets:
        for tag, model, ov, lr, ep in SCRATCH + PRETRAINED:
            for f in folds:
                out.append(cmd(ds, tag, model, ov, lr, ep, "light", f, "main"))
    return out


def table3(folds):
    """Table 3: no rotation augmentation vs. heavy rotation augmentation (Kvasir-SEG).

    The U-Net in this table is the width-16 U-Net (0.83M parameters), i.e. the
    same base width as RoWaveMed, not the width-32 U-Net (3.3M) of Table 1.
    """
    out = []
    for tag, model, ov in (("unet_w16", "unet", {"base_channels": 16}),
                           ("rowavemed", "rowave_med", ROWAVEMED)):
        for aug in ("none", "heavy"):
            for f in folds:
                out.append(cmd("kvasir", tag, model, ov, 3e-4, 80, aug, f, "aug"))
    return out


def table4(folds):
    """Table 4: component ablation on the prompt-enabled configuration (Kvasir-SEG)."""
    variants = [
        ("full", {}),
        ("stem_plain", dict(use_canonical_stem=False)),
        ("stem_c4_groupconv", dict(use_canonical_stem=False, use_equivariant_stem=True,
                                   use_rotation_stem=True)),
        ("no_wavelet_gate", dict(prompt_band_gating=False)),
        ("no_priss", dict(use_ring_ssm=False)),
    ]
    out = []
    for tag, change in variants:
        ov = {**ROWAVEMED_PROMPT, **change}
        for f in folds:
            out.append(cmd("kvasir", f"abl_{tag}", "rowave_med", ov, 3e-4, 80, "light", f, "ablation"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="all", choices=["1", "2", "3", "4", "6", "all"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--run", action="store_true", help="execute the commands sequentially")
    args = ap.parse_args()
    folds = [int(v) for v in args.folds.split(",")]

    cmds = []
    if args.table in ("1", "2"):
        cmds += table_main(["kvasir"], folds)
    if args.table in ("6", "all"):
        cmds += table_main(DATASETS, folds)
    if args.table in ("3", "all"):
        cmds += table3(folds)
    if args.table in ("4", "all"):
        cmds += table4(folds)

    for c in cmds:
        print(" ".join(shlex.quote(a) for a in c), flush=True)
        if args.run:
            subprocess.run([sys.executable] + c[1:], check=True)
    if not args.run:
        print(f"# {len(cmds)} runs. Table 5: python scripts/check_equivariance.py", file=sys.stderr)


if __name__ == "__main__":
    main()
