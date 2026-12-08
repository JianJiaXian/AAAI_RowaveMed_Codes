"""Dataset registry and factory."""
from __future__ import annotations

from datasets.kvasir import KvasirDataset
from datasets.isic import ISICDataset
from datasets.busi import BUSIDataset
from datasets.cvc import CVCDataset
from datasets.ph2 import PH2Dataset

_REGISTRY = {
    "kvasir": KvasirDataset,
    "cvc": CVCDataset,
    "isic": ISICDataset,
    "ph2": PH2Dataset,
    "busi": BUSIDataset,
}


def build_dataset(cfg: dict, split: str = "train", aug_mode: str = "none"):
    name = cfg["dataset"]["name"].lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Options: {list(_REGISTRY)}")
    return _REGISTRY[name](cfg, split=split, aug_mode=aug_mode)
