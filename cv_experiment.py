"""Cross-validation experiment runner.

One process = one (model, dataset, augmentation, fold, seed) run. It trains,
selects the best-validation checkpoint, evaluates PER-IMAGE metrics
(Dice / IoU / HD95) on the held-out test fold under several rotations, measures
efficiency (parameters, GFLOPs, latency, FPS, peak memory) and writes a single
self-describing JSON to <out_dir>/<exp_tag>/<run_name>.json.
`aggregate_cv.py` then reports mean +/- std across folds.

  * k-fold CV: every image is tested exactly once.
  * per-image Dice / IoU / HD95, with the full per-image vector saved.
  * cardinal (90/180/270) and arbitrary-angle rotations are reported separately.
  * the augmentation level is chosen by the caller (--aug), so all models are
    compared under identical augmentation.

`scripts/reproduce.py` prints the exact command for every table in the paper.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets import build_dataset
from models import build_model, uses_prompt
from utils.seed import set_seed, seed_worker
from utils.losses import build_loss
from utils.metrics import dice_score, iou_score, _hd95_single
from utils.transforms import fixed_rotate_tensor, AUG_VIEWS
from utils.flops import count_parameters, count_gflops


# Arbitrary (non-cardinal) angles for the "continuous rotation" robustness test.
_RAND_ANGLES = [15, 30, 45, 60, 75, 105, 120, 135, 150, 210, 225, 240, 300, 315, 330]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--exp_tag", default="main")
    p.add_argument("--run_name", required=True)
    p.add_argument("--aug", default="light", choices=["none", "light", "c4", "heavy"])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--overrides", default="{}", help="JSON dict merged into cfg['model']")
    p.add_argument("--overrides_b64", default=None, help="base64(JSON) dict (quote-safe for arrays)")
    p.add_argument("--rotations", default="none,90,180,270,rand")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--no_hd95", action="store_true")
    return p.parse_args()


def aug_flag(aug):
    return {"none": "none", "light": "light", "c4": "c4", "heavy": "heavy_rotation"}[aug]


def build_loader(cfg, split, aug_mode, batch_size, num_workers, shuffle, seed):
    ds = build_dataset(cfg, split=split, aug_mode=aug_mode)
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                        pin_memory=True, drop_last=False, worker_init_fn=seed_worker, generator=g)
    return loader, ds


@torch.no_grad()
def per_image_metrics(logits, masks, want_hd95=True, threshold=0.5):
    """Return lists of per-image dice/iou/hd95 for a batch."""
    probs = torch.sigmoid(logits)
    dices, ious, hds = [], [], []
    B = probs.shape[0]
    for b in range(B):
        p = probs[b:b + 1]; t = masks[b:b + 1]
        dices.append(dice_score(p, t, threshold=threshold, from_logits=False))
        ious.append(iou_score(p, t, threshold=threshold, from_logits=False))
        if want_hd95:
            pb = (p > threshold).float().cpu().numpy().astype(bool)[0, 0]
            tb = (t > 0.5).float().cpu().numpy().astype(bool)[0, 0]
            hds.append(_hd95_single(pb, tb))
    return dices, ious, hds


@torch.no_grad()
def evaluate_rotation(model, loader, device, want_prompt, rotation, want_hd95, rng):
    model.eval()
    all_d, all_i, all_h = [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        if rotation == "none":
            pass
        elif rotation == "rand":
            # per-image arbitrary angle
            imgs, msks = [], []
            for b in range(images.shape[0]):
                ang = float(rng.choice(_RAND_ANGLES))
                im, mk = fixed_rotate_tensor(images[b], masks[b], ang)
                imgs.append(im); msks.append(mk)
            images = torch.stack(imgs); masks = torch.stack(msks)
        else:
            images, masks = fixed_rotate_tensor(images, masks, float(int(rotation)))
        prompts = list(batch["prompt"]) if want_prompt else None
        logits = model(images, prompts)
        d, i, h = per_image_metrics(logits, masks, want_hd95=want_hd95)
        all_d += d; all_i += i; all_h += h
    hv = [x for x in all_h if x == x]  # drop NaN
    return {
        "dice": all_d, "iou": all_i, "hd95": hv,
        "dice_mean": float(np.mean(all_d)) if all_d else float("nan"),
        "iou_mean": float(np.mean(all_i)) if all_i else float("nan"),
        "hd95_mean": float(np.mean(hv)) if hv else float("nan"),
        "n": len(all_d),
    }


def measure_efficiency(model, device, img_size, want_prompt, prompt_text):
    model.eval()
    total = count_parameters(model)
    prompt_params = 0
    for n, mod in model.named_modules():
        if n.endswith("prompt_encoder"):
            prompt_params = sum(p.numel() for p in mod.parameters())
            break
    image = torch.randn(1, 3, img_size, img_size, device=device)
    prompt = [prompt_text] if want_prompt else None
    try:
        gflops = count_gflops(model, None, image, model_kwargs={"prompt": prompt} if want_prompt else None)
    except Exception:
        gflops = float("nan")
    # latency / fps / peak mem
    is_cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(10):
            model(image, prompt)
        if is_cuda:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(50):
            model(image, prompt)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.time() - t0
    latency_ms = elapsed / 50 * 1000.0
    fps = 50 / elapsed
    peak_mem = (torch.cuda.max_memory_allocated() / 1024 ** 2) if is_cuda else float("nan")
    return {
        "params_total": int(total),
        "params_no_prompt": int(total - prompt_params),
        "prompt_encoder_params": int(prompt_params),
        "gflops": float(gflops) if gflops == gflops else float("nan"),
        "latency_ms": round(latency_ms, 3),
        "fps": round(fps, 2),
        "peak_mem_MB": round(peak_mem, 1) if peak_mem == peak_mem else float("nan"),
    }


def main():
    args = parse_args()
    done_path = Path(args.out_dir) / args.exp_tag / f"{args.run_name}.json"
    if done_path.exists():
        print(f"[SKIP] {args.run_name} already done at {done_path}")
        return
    cfg = yaml.safe_load(open(args.config))
    cfg["seed"] = args.seed
    cfg["dataset"]["n_folds"] = args.n_folds
    cfg["dataset"]["fold"] = args.fold
    # split_seed fixed so folds are identical across models/seeds (variance = init only).
    cfg["dataset"]["split_seed"] = int(cfg["dataset"].get("split_seed", 42))
    if args.overrides_b64:
        import base64
        overrides = json.loads(base64.b64decode(args.overrides_b64).decode())
    else:
        overrides = json.loads(args.overrides)
    cfg.setdefault("model", {}).update(overrides)

    set_seed(args.seed)
    tr = cfg["train"]
    epochs = args.epochs or int(tr["epochs"])
    batch_size = args.batch_size or int(tr["batch_size"])
    lr = args.lr if args.lr is not None else float(tr["lr"])
    num_workers = int(tr.get("num_workers", 4))
    want_hd95 = not args.no_hd95
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tr.get("amp", True)) and device.type == "cuda"

    tl, train_ds = build_loader(cfg, "train", aug_flag(args.aug), batch_size, num_workers, True, args.seed)
    vl, _ = build_loader(cfg, "val", "none", batch_size, num_workers, False, args.seed)
    testl, test_ds = build_loader(cfg, "test", "none", batch_size, num_workers, False, args.seed)

    model = build_model(args.model, cfg).to(device)
    want_prompt = uses_prompt(args.model)
    criterion = build_loss(tr.get("loss", "dice_bce"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tr.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    best_dice, best_state, best_epoch = -1.0, None, -1
    val_hist = []
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tl:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            prompts = list(batch["prompt"]) if want_prompt else None
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = criterion(model(images, prompts), masks)
                # Deep supervision: models that expose auxiliary logit maps are
                # trained with a matched loss term on each map.
                aux = getattr(model, "last_aux", None)
                if aux:
                    for a in aux:
                        loss = loss + criterion(a, masks)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        scheduler.step()
        # per-image val dice
        vd = evaluate_rotation(model, vl, device, want_prompt, "none", False, None)["dice_mean"]
        val_hist.append(vd)
        if vd > best_dice:
            best_dice = vd; best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    train_time = time.time() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)

    rotations = args.rotations.split(",")
    rng = np.random.RandomState(1234)
    rot_results = {}
    for rot in rotations:
        # HD95 (slow scipy EDT) only for the upright evaluation, which is what the
        # main tables need; rotated evals only need Dice/IoU for the drop analysis.
        rot_results[rot] = evaluate_rotation(model, testl, device, want_prompt, rot,
                                             want_hd95 and rot == "none", rng)

    eff = measure_efficiency(model, device, int(cfg["dataset"].get("image_size", 256)),
                             want_prompt, cfg["dataset"].get("prompt", "segment the region"))

    # rotation drop: mean over cardinal rotations vs upright
    up = rot_results.get("none", {}).get("dice_mean", float("nan"))
    card = [rot_results[r]["dice_mean"] for r in ("90", "180", "270") if r in rot_results]
    randd = rot_results.get("rand", {}).get("dice_mean", float("nan"))
    delta_card = (up - float(np.mean(card))) if card else float("nan")
    delta_rand = (up - randd) if randd == randd else float("nan")

    out = {
        "run_name": args.run_name, "exp_tag": args.exp_tag, "model": args.model,
        "dataset": cfg["dataset"]["name"], "aug": args.aug, "aug_views": AUG_VIEWS.get(aug_flag(args.aug), 1),
        "fold": args.fold, "n_folds": args.n_folds, "seed": args.seed,
        "epochs": epochs, "lr": lr, "batch_size": batch_size,
        "overrides": overrides, "best_val_dice": best_dice, "best_epoch": best_epoch,
        "train_time_s": round(train_time, 1),
        "test_dice_mean": up, "test_iou_mean": rot_results.get("none", {}).get("iou_mean", float("nan")),
        "test_hd95_mean": rot_results.get("none", {}).get("hd95_mean", float("nan")),
        "delta_rot_cardinal": delta_card, "delta_rot_random": delta_rand,
        "rotations": rot_results, "efficiency": eff, "val_hist": val_hist,
    }
    out_dir = Path(args.out_dir) / args.exp_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.run_name}.json").write_text(json.dumps(out, indent=2))
    if args.save_ckpt and best_state is not None:
        ck_dir = Path(args.out_dir) / "ckpts" / args.exp_tag
        ck_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": best_state, "config": cfg, "model_name": args.model},
                   ck_dir / f"{args.run_name}.pth")
    print(f"[DONE] {args.run_name} test_dice={up:.4f} val_dice={best_dice:.4f} "
          f"dCard={delta_card:.4f} dRand={delta_rand:.4f} params={eff['params_total']/1e6:.2f}M "
          f"gflops={eff['gflops']:.2f} time={train_time:.0f}s")


if __name__ == "__main__":
    main()
