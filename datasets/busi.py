"""BUSI breast-ultrasound lesion segmentation dataset.

Reuses the Kvasir image/mask pairing + split machinery. BUSI masks are often
named ``<image>_mask.png``; the stem-glob fallback in ``_list_pairs`` handles
common variants. Expects ``<root>/images`` and ``<root>/masks``.
"""
from __future__ import annotations

from datasets.kvasir import KvasirDataset


class BUSIDataset(KvasirDataset):
    name = "BUSI"
    modality = "Ultrasound"
    default_prompt = "segment the breast ultrasound lesion"
