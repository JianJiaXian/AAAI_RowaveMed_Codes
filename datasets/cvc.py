"""CVC-ClinicDB colon polyp segmentation dataset (endoscopy).

Reuses the Kvasir image/mask pairing + split machinery. Shares the polyp prompt
with Kvasir so a prompt-routed model treats "polyp" as one task across datasets.
"""
from __future__ import annotations

from datasets.kvasir import KvasirDataset


class CVCDataset(KvasirDataset):
    name = "CVC-ClinicDB"
    modality = "Endoscopy"
    default_prompt = "segment the colorectal polyp region"
