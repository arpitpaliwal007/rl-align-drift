"""Tiny decoder-only transformer. ~120k params, CPU-friendly."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from .task import VOCAB, SEQ_LEN


class TinyLM(nn.Module):
    def __init__(self, vocab=VOCAB, d=64, n_layer=2, n_head=4, max_len=SEQ_LEN + 2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_head, dim_feedforward=4 * d,
            dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layer)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len

    def forward(self, idx):
        B, T = idx.shape
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), 1)
        h = self.enc(h, mask=mask)
        return self.head(self.ln(h))          # [B, T, V]


def clone_of(model):
    import copy
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def make_drafter(model, noise=0.05, seed=0):
    """A drafter is never the target model. Perturb a clone so speculative
    decoding is a real test of the losslessness guarantee rather than a
    tautology."""
    import torch
    d = clone_of(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for q in d.parameters():
            q.add_(noise * torch.randn(q.shape, generator=g))
    return d
