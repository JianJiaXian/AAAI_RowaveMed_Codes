"""Kvasir-SEG polyp segmentation dataset.

Layout (either is accepted via ``image_dir`` / ``mask_dir`` in the config):
    <root>/images/*.jpg
    <root>/masks/*.jpg

Each item returns a dict with the image tensor, binary mask tensor and the
dataset prompt string, enabling lightweight prompt-guided fusion.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from utils.transforms import PairedSegTransform, TransformConfig, AUG_VIEWS

DEFAULT_PROMPT = "segment the colorectal polyp region"
_IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# Common mask filename suffixes across datasets (ISIC: _segmentation, BUSI: _mask).
_MASK_SUFFIXES = ("", "_segmentation", "_mask", "_Segmentation", "_anno", "_GT")


def _find_mask(mask_dir: Path, stem: str):
    # exact-name and suffix variants first (cheap, deterministic)
    for suf in _MASK_SUFFIXES:
        for ext in _IMG_EXTS:
            cand = mask_dir / f"{stem}{suf}{ext}"
            if cand.exists():
                return cand
    # fall back to any mask file whose name starts with the image stem
    matches = sorted(mask_dir.glob(stem + "*"))
    matches = [m for m in matches if m.suffix.lower() in _IMG_EXTS]
    return matches[0] if matches else None


def _list_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path]]:
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in _IMG_EXTS)
    pairs = []
    for img in images:
        cand = _find_mask(mask_dir, img.stem)
        if cand is not None:
            pairs.append((img, cand))
    return pairs


def _split(pairs, split, seed, ratios=(0.8, 0.1, 0.1), n_folds=None, fold=None, groups=None):
    """Deterministic train/val/test split.

    Two modes, both keyed on ``seed`` so the partition is reproducible and
    (for multi-seed init studies) decoupled from the training seed:

    * Single fixed split (default): 80/10/10 by ``ratios``.
    * K-fold cross-validation (``n_folds`` set, ``fold`` in ``[0, n_folds)``):
      fold ``f`` is the held-out TEST block (``1/n_folds`` of the data, so every
      sample is tested exactly once across the ``n_folds`` runs); a val set of
      ``ratios[1]`` of the total is carved from the remaining data and the rest
      is train. This directly addresses single-split variance / small test sets.
    """
    rng = random.Random(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n = len(idx)

    # Group-aware k-fold: whole groups (e.g. near-duplicate video frames) are
    # assigned to a single fold so correlated frames never leak across folds.
    # Enabled only when
    # a per-pair group id is supplied; otherwise the original image-level split
    # below is used unchanged.
    if groups is not None and n_folds is not None and int(n_folds) > 1 and fold is not None:
        n_folds = int(n_folds); fold = int(fold)
        if not (0 <= fold < n_folds):
            raise ValueError(f"fold must be in [0,{n_folds}), got {fold}")
        uniq = sorted(set(groups))
        rng.shuffle(uniq)
        G = len(uniq)
        sizes = [G // n_folds + (1 if i < G % n_folds else 0) for i in range(n_folds)]
        bounds = [0]
        for s in sizes:
            bounds.append(bounds[-1] + s)
        test_g = set(uniq[bounds[fold]:bounds[fold + 1]])
        rest_g = [g for g in uniq if g not in test_g]
        n_val_g = max(1, int(round(ratios[1] * G)))
        val_g = set(rest_g[:n_val_g]); train_g = set(rest_g[n_val_g:])
        pick = lambda gs: [i for i in idx if groups[i] in gs]  # idx is shuffled
        sel = {"train": pick(train_g), "val": pick(val_g), "test": pick(test_g), "all": idx}.get(split)
        if sel is None:
            raise ValueError(f"Unknown split '{split}'")
        return [pairs[i] for i in sel]

    if n_folds is not None and int(n_folds) > 1 and fold is not None:
        n_folds = int(n_folds); fold = int(fold)
        if not (0 <= fold < n_folds):
            raise ValueError(f"fold must be in [0,{n_folds}), got {fold}")
        # Contiguous (over the shuffled order) folds; sizes differ by <=1.
        sizes = [n // n_folds + (1 if i < n % n_folds else 0) for i in range(n_folds)]
        bounds = [0]
        for s in sizes:
            bounds.append(bounds[-1] + s)
        test_idx = idx[bounds[fold]:bounds[fold + 1]]
        test_set = set(test_idx)
        rest = [i for i in idx if i not in test_set]          # keeps shuffled order
        n_val = max(1, int(round(ratios[1] * n)))
        val_idx = rest[:n_val]
        train_idx = rest[n_val:]
        sel = {"train": train_idx, "val": val_idx, "test": test_idx, "all": idx}.get(split)
        if sel is None:
            raise ValueError(f"Unknown split '{split}'")
        return [pairs[i] for i in sel]

    n_train = int(ratios[0] * n)
    n_val = int(ratios[1] * n)
    if split == "train":
        sel = idx[:n_train]
    elif split == "val":
        sel = idx[n_train:n_train + n_val]
    elif split == "test":
        sel = idx[n_train + n_val:]
    elif split == "all":
        sel = idx
    else:
        raise ValueError(f"Unknown split '{split}'")
    return [pairs[i] for i in sel]


class KvasirDataset(Dataset):
    name = "Kvasir"
    modality = "Endoscopy"
    default_prompt = DEFAULT_PROMPT

    def __init__(self, cfg: dict, split: str = "train", aug_mode: str = "none"):
        ds = cfg["dataset"]
        root = Path(ds["root"])
        image_dir = Path(ds.get("image_dir", root / "images"))
        mask_dir = Path(ds.get("mask_dir", root / "masks"))
        self.prompt = ds.get("prompt", self.default_prompt)
        self.image_size = int(ds.get("image_size", 256))
        # Split seed is decoupled from the training seed so multi-seed runs share
        # the SAME train/val/test partition (variance reflects init, not split).
        seed = int(ds.get("split_seed", cfg.get("seed", 42)))

        if not image_dir.exists() or not mask_dir.exists():
            raise FileNotFoundError(
                f"Kvasir dataset not found.\n  images: {image_dir}\n  masks:  {mask_dir}\n"
                "Set dataset.root / dataset.image_dir / dataset.mask_dir in the config.\n"
                "See data/README.md for download/preparation instructions."
            )

        pairs = _list_pairs(image_dir, mask_dir)
        if not pairs:
            raise RuntimeError(f"No image/mask pairs found under {image_dir} and {mask_dir}.")
        # Optional k-fold cross-validation (set dataset.n_folds and dataset.fold).
        n_folds = ds.get("n_folds", None)
        fold = ds.get("fold", None)
        # Optional group-aware split: dataset.group_file is a JSON {stem: group_id}
        # (e.g. near-duplicate video-frame clusters). Absent -> image-level split.
        groups = None
        group_file = ds.get("group_file", None)
        if group_file and Path(group_file).exists():
            import json
            gmap = json.load(open(group_file))
            groups = [gmap.get(p.stem, p.stem) for p, _ in pairs]
        self.samples = _split(pairs, split, seed, n_folds=n_folds, fold=fold, groups=groups)
        if not self.samples:
            raise RuntimeError(f"Empty split '{split}' (total pairs={len(pairs)}).")

        tcfg = TransformConfig(image_size=self.image_size, aug_mode=aug_mode)
        self.transform = PairedSegTransform(tcfg)
        self.aug_views = AUG_VIEWS.get(aug_mode, 1)
        self.split = split
        self.aug_mode = aug_mode

        # Fast data path. JPEG-decoding every image every epoch starves the GPU
        # (the bottleneck is the CPU loader, not compute), and re-decoding once
        # per run is fragile when compute nodes are CPU-contended by other users.
        # Preferred: memory-map a pre-decoded packed array (scripts/pack_datasets.py),
        # shared across runs/workers via the OS page cache -> instant, contention
        # -immune. Fallback: decode once into an in-memory cache.
        self.cache_images = bool(ds.get("cache_images", True))
        self._cache = None
        self._packed = None
        self._idx = None
        packed_dir = Path(ds.get("packed_dir", "data/packed"))
        ds_name = str(ds.get("name", getattr(self, "name", "kvasir"))).lower()
        pimg = packed_dir / f"{ds_name}_images.npy"
        pmsk = packed_dir / f"{ds_name}_masks.npy"
        pstem = packed_dir / f"{ds_name}_stems.npy"
        if self.cache_images and pimg.exists() and pmsk.exists() and pstem.exists():
            imgs = np.load(pimg, mmap_mode="r")
            msks = np.load(pmsk, mmap_mode="r")
            stems = np.load(pstem, allow_pickle=True)
            s2i = {str(s): k for k, s in enumerate(stems)}
            missing = [p.stem for p, _ in self.samples if p.stem not in s2i]
            if not missing and imgs.shape[1] == self.image_size:
                self._idx = [s2i[p.stem] for p, _ in self.samples]
                self._packed = (imgs, msks)
        if self._packed is None and self.cache_images:
            self._cache = []
            for img_path, mask_path in self.samples:
                img = Image.open(img_path).convert("RGB").resize(
                    (self.image_size, self.image_size), Image.BILINEAR)
                msk = Image.open(mask_path).convert("L").resize(
                    (self.image_size, self.image_size), Image.NEAREST)
                self._cache.append((img, msk))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_path, mask_path = self.samples[i]
        if self._packed is not None:
            ii = self._idx[i]
            image = Image.fromarray(np.ascontiguousarray(self._packed[0][ii]))
            mask = Image.fromarray(np.ascontiguousarray(self._packed[1][ii]))
        elif self._cache is not None:
            image, mask = self._cache[i]
        else:
            image = Image.open(img_path)
            mask = Image.open(mask_path)
        image_t, mask_t = self.transform(image, mask)
        return {
            "image": image_t,
            "mask": mask_t,
            "prompt": self.prompt,
            "name": img_path.stem,
        }
