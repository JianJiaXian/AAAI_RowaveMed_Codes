"""ISIC 2018 Task 1 skin-lesion segmentation dataset.

Reuses the Kvasir image/mask pairing + split machinery; only the prompt,
display name and modality differ. Expects ``<root>/images`` and
``<root>/masks`` (configurable via the YAML).
"""
from __future__ import annotations

from datasets.kvasir import KvasirDataset


class ISICDataset(KvasirDataset):
    name = "ISIC"
    modality = "Dermoscopy"
    default_prompt = "segment the skin lesion region"
