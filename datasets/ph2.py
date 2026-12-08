"""PH2 dermoscopy skin-lesion segmentation dataset.

Reuses the Kvasir image/mask pairing + split machinery. Shares the skin-lesion
prompt with ISIC so a prompt-routed model treats "skin lesion" as one task.
"""
from __future__ import annotations

from datasets.kvasir import KvasirDataset


class PH2Dataset(KvasirDataset):
    name = "PH2"
    modality = "Dermoscopy"
    default_prompt = "segment the skin lesion region"
