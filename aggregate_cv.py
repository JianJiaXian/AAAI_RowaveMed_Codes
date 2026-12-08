"""Aggregate cross-validation runs into mean +/- std tables with significance.

Reads all JSONs written by cv_experiment.py under <out_dir>/<exp_tag>/,
groups by (model, dataset, aug, override-key), and reports:
  * fold-level mean +/- std of Dice/IoU/HD95 (upright) and rotation drops;
  * pooled per-image vectors (every image tested exactly once across folds),
    enabling paired Wilcoxon signed-rank tests against a reference model with
    full statistical power (N = dataset size), not just 5 fold-pairs.

Usage:
  python aggregate_cv.py --exp_tag main --dataset kvasir --ref unet
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from scipy.stats import wilcoxon
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def override_key(ov):
    if not ov:
        return ""
    return ",".join(f"{k}={ov[k]}" for k in sorted(ov))


def group_id(d):
    return (d["model"], d["dataset"], d["aug"], override_key(d.get("overrides", {})))


def load_runs(exp_dir):
    runs = []
    for f in sorted(Path(exp_dir).glob("*.json")):
        if f.name.startswith("summary"):
            continue
        try:
            d = json.load(open(f))
            if isinstance(d, dict) and "dataset" in d:
                runs.append(d)
        except Exception as e:
            print("skip", f, e)
    return runs


def pooled_per_image(runs, rot="none"):
    """Pool per-image dice across folds in fold order (aligned across models)."""
    by_fold = {}
    for r in runs:
        by_fold[r["fold"]] = r["rotations"].get(rot, {}).get("dice", [])
    vec = []
    for f in sorted(by_fold):
        vec += by_fold[f]
    return np.array(vec, dtype=float)


def summarize(runs):
    folds_dice = [r["test_dice_mean"] for r in runs]
    folds_iou = [r["test_iou_mean"] for r in runs]
    folds_hd = [r["test_hd95_mean"] for r in runs]
    dcard = [r["delta_rot_cardinal"] for r in runs]
    drand = [r["delta_rot_random"] for r in runs]
    eff = runs[0]["efficiency"]
    pooled = pooled_per_image(runs, "none")
    def ms(x):
        x = [v for v in x if v == v]
        return (float(np.mean(x)), float(np.std(x))) if x else (float("nan"), float("nan"))
    return {
        "n_folds": len(runs),
        "dice": ms(folds_dice), "iou": ms(folds_iou), "hd95": ms(folds_hd),
        "delta_card": ms(dcard), "delta_rand": ms(drand),
        "pooled_dice_mean": float(np.mean(pooled)) if len(pooled) else float("nan"),
        "pooled_n": int(len(pooled)),
        "params_total_M": eff["params_total"] / 1e6,
        "params_no_prompt_M": eff["params_no_prompt"] / 1e6,
        "gflops": eff["gflops"], "latency_ms": eff["latency_ms"],
        "fps": eff["fps"], "peak_mem_MB": eff["peak_mem_MB"],
        "pooled_vec": pooled,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_tag", default="main")
    ap.add_argument("--dataset", default=None, help="filter to one dataset")
    ap.add_argument("--ref", default=None, help="model name used as significance reference")
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    exp_dir = Path(args.out_dir) / args.exp_tag
    runs = load_runs(exp_dir)
    if args.dataset:
        runs = [r for r in runs if r["dataset"] == args.dataset]
    groups = defaultdict(list)
    for r in runs:
        groups[group_id(r)].append(r)

    summ = {}
    for gid, gruns in groups.items():
        summ[gid] = summarize(gruns)

    # significance vs reference (pooled per-image, paired if same length)
    ref_vec = None
    for gid, s in summ.items():
        if args.ref and gid[0] == args.ref:
            ref_vec = s["pooled_vec"]

    print(f"\n=== exp_tag={args.exp_tag} dataset={args.dataset or 'ALL'} ===")
    header = f"{'model':<22}{'aug':<7}{'overrides':<28}{'Dice(mean±std)':<20}{'HD95':<9}{'dCard':<8}{'dRand':<8}{'Par(M)':<8}{'GFLOP':<8}{'p_vs_ref'}"
    print(header)
    rows = []
    for gid in sorted(summ, key=lambda g: -summ[g]["dice"][0] if summ[g]["dice"][0] == summ[g]["dice"][0] else 0):
        s = summ[gid]
        p = ""
        if args.ref and ref_vec is not None and _HAS_SCIPY and gid[0] != args.ref:
            v = s["pooled_vec"]
            if len(v) == len(ref_vec) and len(v) > 0 and np.any(v != ref_vec):
                try:
                    p = f"{wilcoxon(ref_vec, v).pvalue:.1e}"
                except Exception:
                    p = "n/a"
        print(f"{gid[0]:<22}{gid[2]:<7}{gid[3][:26]:<28}"
              f"{s['dice'][0]:.4f}±{s['dice'][1]:.4f}    "
              f"{s['hd95'][0]:<9.2f}{s['delta_card'][0]:<8.4f}{s['delta_rand'][0]:<8.4f}"
              f"{s['params_total_M']:<8.2f}{s['gflops']:<8.2f}{p}")
        rows.append({"model": gid[0], "dataset": gid[1], "aug": gid[2], "overrides": gid[3],
                     "dice_mean": s["dice"][0], "dice_std": s["dice"][1],
                     "iou_mean": s["iou"][0], "iou_std": s["iou"][1],
                     "hd95_mean": s["hd95"][0], "hd95_std": s["hd95"][1],
                     "delta_card_mean": s["delta_card"][0], "delta_card_std": s["delta_card"][1],
                     "delta_rand_mean": s["delta_rand"][0], "delta_rand_std": s["delta_rand"][1],
                     "params_total_M": s["params_total_M"], "params_no_prompt_M": s["params_no_prompt_M"],
                     "gflops": s["gflops"], "latency_ms": s["latency_ms"], "fps": s["fps"],
                     "peak_mem_MB": s["peak_mem_MB"], "pooled_dice_mean": s["pooled_dice_mean"],
                     "pooled_n": s["pooled_n"], "n_folds": s["n_folds"], "p_vs_ref": p})
    out_csv = exp_dir / f"summary_{args.dataset or 'all'}.json"
    out_csv.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
