"""Lightweight text-prompt encoder.

No large language model is required. A prompt string is tokenized by
whitespace, each token hashed into a small fixed vocabulary, embedded, mean
pooled and passed through a tiny MLP to produce a compact prompt vector.

This keeps multimodal fusion cheap (a few thousand parameters) while still
letting different clinical prompts steer the segmentation, in line with the
EMA workshop's "efficient multimodal learning" theme.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


def hash_token(token: str, vocab_size: int) -> int:
    # Deterministic, dependency-free token hashing (avoids PYTHONHASHSEED issues).
    h = 0
    for ch in token:
        h = (h * 131 + ord(ch)) % vocab_size
    return h


class PromptEncoder(nn.Module):
    def __init__(self, vocab_size: int = 256, embed_dim: int = 64, out_dim: int = 64, max_len: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=vocab_size)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )
        self.out_dim = out_dim

    def tokenize(self, prompts: List[str], device) -> torch.Tensor:
        batch = []
        for p in prompts:
            toks = [hash_token(t, self.vocab_size) for t in str(p).lower().split()][: self.max_len]
            if not toks:
                toks = [self.vocab_size]  # padding/empty
            toks = toks + [self.vocab_size] * (self.max_len - len(toks))
            batch.append(toks)
        return torch.tensor(batch, dtype=torch.long, device=device)

    def forward(self, prompts) -> torch.Tensor:
        """prompts: list[str] (length B). Returns (B, out_dim)."""
        device = self.embedding.weight.device
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = self.tokenize(prompts, device)               # (B, L)
        emb = self.embedding(ids)                           # (B, L, E)
        mask = (ids != self.vocab_size).unsqueeze(-1).float()
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.mlp(pooled)                             # (B, out_dim)
