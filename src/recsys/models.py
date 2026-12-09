"""SASRec backbone, structurally identical to gSASRec-pytorch (transformer_decoder.py / gsasrec.py):
pre-LN queries, un-normalised keys, no attention output projection, separate output embeddings.
Padding id is 0 (gSASRec-pytorch uses num_items + 1; this is only a convention)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SASRecAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, T, D = queries.shape
        h = self.heads

        def split(x):
            return x.view(B, T, h, D // h).transpose(1, 2)  # B h T d

        q, k, v = split(self.q(queries)), split(self.k(keys)), split(self.v(keys))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // h)  # B h T T
        causal = torch.ones(T, T, dtype=torch.bool, device=att.device).tril()
        allowed = causal[None, None] & ~pad[:, None, None, :]
        att = att.masked_fill(~allowed, float("-inf"))
        att = torch.softmax(att, dim=-1).nan_to_num(0.0)
        att = att * (~pad)[:, None, :, None]  # query masking
        att = self.dropout(att)
        out = att @ v
        return out.transpose(1, 2).reshape(B, T, D)


class SASRecBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = SASRecAttention(dim, heads, dropout)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, seq: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        q = self.norm1(seq)
        x = self.attn(q, seq, pad) + q
        x = self.norm2(x)
        y = self.dropout(self.fc2(self.dropout(F.relu(self.fc1(x)))))
        x = x + y
        return x * (~pad).unsqueeze(-1)


class SASRec(nn.Module):
    def __init__(self, n_items: int, max_len: int = 200, dim: int = 128, blocks: int = 2, heads: int = 1,
                 dropout: float = 0.5, tie_embeddings: bool = False, init_std: float = 0.02):
        super().__init__()
        self.n_items, self.max_len = n_items, max_len
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(dim, heads, dropout) for _ in range(blocks)])
        self.norm = nn.LayerNorm(dim)
        self.tie = tie_embeddings
        if not tie_embeddings:
            self.out_emb = nn.Embedding(n_items + 1, dim)
        if init_std > 0:  # 0 = torch default N(0, 1) as in gSASRec-pytorch (converges far slower)
            for emb in (self.item_emb, self.pos_emb) + (() if tie_embeddings else (self.out_emb,)):
                nn.init.trunc_normal_(emb.weight, std=init_std, a=-2 * init_std, b=2 * init_std)
            with torch.no_grad():
                self.item_emb.weight[0].zero_()

    @property
    def output_embeddings(self) -> torch.Tensor:
        """[n_items + 1, dim]; row 0 is padding and must never be scored."""
        return self.item_emb.weight if self.tie else self.out_emb.weight

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        """inp: [B, T] left-padded item ids -> hidden states [B, T, dim]."""
        pad = inp == 0
        pos = torch.arange(inp.shape[1], device=inp.device)
        x = self.item_emb(inp) + self.pos_emb(pos)[None]
        x = self.emb_dropout(x) * (~pad).unsqueeze(-1)
        for blk in self.blocks:
            x = blk(x, pad)
        return self.norm(x)

    def last_hidden(self, inp: torch.Tensor) -> torch.Tensor:
        return self.forward(inp)[:, -1, :]
