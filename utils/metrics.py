"""Segmentation metrics for binary masks.

All functions accept either logits or probabilities for ``pred`` and a binary
``target``. Pass ``from_logits=True`` (default) when ``pred`` are raw network
outputs. Tensors are expected with shape (B, 1, H, W) or (B, H, W).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

try:  # optional, only for HD95
    from scipy.ndimage import distance_transform_edt

    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


def _binarize(pred: torch.Tensor, target: torch.Tensor, threshold: float, from_logits: bool):
    if from_logits:
        pred = torch.sigmoid(pred)
    pred_bin = (pred > threshold).float()
    target_bin = (target > 0.5).float()
    return pred_bin, target_bin


@torch.no_grad()
def confusion(pred_bin: torch.Tensor, target_bin: torch.Tensor):
    tp = (pred_bin * target_bin).sum()
    fp = (pred_bin * (1 - target_bin)).sum()
    fn = ((1 - pred_bin) * target_bin).sum()
    tn = ((1 - pred_bin) * (1 - target_bin)).sum()
    return tp, fp, fn, tn


@torch.no_grad()
def dice_score(pred, target, threshold=0.5, from_logits=True, eps=1e-6):
    p, t = _binarize(pred, target, threshold, from_logits)
    inter = (p * t).sum()
    return ((2 * inter + eps) / (p.sum() + t.sum() + eps)).item()


@torch.no_grad()
def iou_score(pred, target, threshold=0.5, from_logits=True, eps=1e-6):
    p, t = _binarize(pred, target, threshold, from_logits)
    inter = (p * t).sum()
    union = p.sum() + t.sum() - inter
    return ((inter + eps) / (union + eps)).item()


@torch.no_grad()
def precision_recall_f1(pred, target, threshold=0.5, from_logits=True, eps=1e-6):
    p, t = _binarize(pred, target, threshold, from_logits)
    tp, fp, fn, _ = confusion(p, t)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2 * precision * recall + eps) / (precision + recall + eps)
    return precision.item(), recall.item(), f1.item()


@torch.no_grad()
def hd95(pred, target, threshold=0.5, from_logits=True):
    """95th-percentile Hausdorff distance (pixels). Returns NaN if unavailable.

    Approximate: computed per-sample on the binarized masks. Requires scipy.
    """
    if not _HAS_SCIPY:
        return float("nan")
    p, t = _binarize(pred, target, threshold, from_logits)
    p = p.cpu().numpy().astype(bool)
    t = t.cpu().numpy().astype(bool)
    if p.ndim == 4:
        p = p[:, 0]
        t = t[:, 0]
    vals = []
    for i in range(p.shape[0]):
        vals.append(_hd95_single(p[i], t[i]))
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _hd95_single(p: np.ndarray, t: np.ndarray) -> float:
    if p.sum() == 0 and t.sum() == 0:
        return 0.0
    if p.sum() == 0 or t.sum() == 0:
        return float("nan")
    dt_t = distance_transform_edt(~t)
    dt_p = distance_transform_edt(~p)
    d_pt = dt_t[p]
    d_tp = dt_p[t]
    return float(np.percentile(np.concatenate([d_pt, d_tp]), 95))


class MetricMeter:
    """Accumulate metrics over batches and report averages."""

    def __init__(self, with_hd95: bool = False):
        self.with_hd95 = with_hd95
        self.reset()

    def reset(self):
        self._sums: Dict[str, float] = {}
        self._n = 0

    @torch.no_grad()
    def update(self, pred, target, from_logits=True):
        bs = pred.shape[0]
        d = dice_score(pred, target, from_logits=from_logits)
        i = iou_score(pred, target, from_logits=from_logits)
        pr, rc, f1 = precision_recall_f1(pred, target, from_logits=from_logits)
        batch = {"dice": d, "iou": i, "precision": pr, "recall": rc, "f1": f1}
        if self.with_hd95:
            batch["hd95"] = hd95(pred, target, from_logits=from_logits)
        for k, v in batch.items():
            if np.isnan(v):
                continue
            self._sums[k] = self._sums.get(k, 0.0) + v * bs
        self._n += bs
        return batch

    def compute(self) -> Dict[str, float]:
        if self._n == 0:
            return {}
        return {k: v / self._n for k, v in self._sums.items()}
