"""Paired image/mask transforms with configurable augmentation strength.

Three augmentation modes are supported, matching the paper's data-centric
efficiency study:

* ``none``  : resize + normalize only (no rotation, no flips).
* ``light`` : flips + small (+/- 15 deg) rotation + mild photometric jitter.
* ``c4``    : flips + random cardinal (0/90/180/270 deg) rotation. The discrete
  C4 rotation-augmentation baseline: the *matched* augmentation-based
  alternative to exact C4 canonicalization.
* ``heavy_rotation`` : full 0-360 deg random rotation (the costly baseline
  augmentation that RoWave-Med aims to make unnecessary), plus flips.

``aug_views`` records how many augmented views the pipeline conceptually draws
per sample, used as a cheap augmentation-cost proxy in the efficiency table.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


@dataclass
class TransformConfig:
    image_size: int = 256
    aug_mode: str = "none"  # none | light | heavy_rotation
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)


# Approximate per-mode augmentation view count (cost proxy for the paper).
AUG_VIEWS = {"none": 1, "light": 2, "c4": 4, "heavy_rotation": 8}


class PairedSegTransform:
    def __init__(self, cfg: TransformConfig):
        self.cfg = cfg
        self.size = cfg.image_size
        self.is_train_aug = cfg.aug_mode in ("light", "c4", "heavy_rotation")

    def __call__(self, image: Image.Image, mask: Image.Image):
        image = image.convert("RGB")
        mask = mask.convert("L")

        # Resize both with appropriate interpolation.
        image = TF.resize(image, [self.size, self.size], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size, self.size], interpolation=TF.InterpolationMode.NEAREST)

        if self.is_train_aug:
            image, mask = self._augment(image, mask)

        image_t = TF.to_tensor(image)
        image_t = TF.normalize(image_t, self.cfg.mean, self.cfg.std)

        mask_np = np.array(mask, dtype=np.float32) / 255.0
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)
        mask_t = (mask_t > 0.5).float()
        return image_t, mask_t

    def _augment(self, image, mask):
        mode = self.cfg.aug_mode
        # Horizontal / vertical flips (cheap, used by both light and heavy).
        if random.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        if random.random() < 0.5:
            image, mask = TF.vflip(image), TF.vflip(mask)

        if mode == "light":
            angle = random.uniform(-15, 15)
        elif mode == "c4":
            # Discrete cardinal rotation (exact 90-deg multiples): the matched
            # augmentation alternative to exact C4 canonicalization.
            angle = float(random.choice((0, 90, 180, 270)))
        elif mode == "heavy_rotation":
            angle = random.uniform(0, 360)
        else:
            angle = 0.0

        if abs(angle) > 1e-3:
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)

        if mode == "light" and random.random() < 0.5:
            image = TF.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))
        return image, mask


def fixed_rotate_tensor(image: torch.Tensor, mask: torch.Tensor, angle: float):
    """Rotate an already-tensorized (C,H,W)/(1,H,W) pair by a fixed angle.

    Used to build the rotation-robustness test sets (0/90/180/270/random).
    """
    img = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
    msk = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
    return img, msk
