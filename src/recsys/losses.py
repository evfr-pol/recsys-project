"""All training objectives in one place.

Every loss receives the hidden states of the non-padding positions h [P, d], the positive item of
each position pos [P] and the output embedding table E [n_items + 1, d] (row 0 = padding), and
returns a scalar. Negatives are drawn inside the loss so that Q is known exactly.

Samplers:
  uniform     d ~ Unif{1..N}, own negatives for every position, Q = 1/N
  inbatch     k draws WITH replacement from the M positives of the batch, shared by all positions,
              Q_B(d) = c_B(d) / M  (exact)
  popularity  k draws with replacement from Q_pop ∝ pop^a over D_train, shared, Q = Q_pop
  mixed (MNS) k/2 uniform (per position) + k/2 in-batch (shared), Q_mix = 1/(2N) + Q_B/2

Objectives:
  bce      BCE family (BCE, gBCE via t, wBCE, focal), + H4 fixes for non-uniform Q
  softmax  full softmax over the catalogue
  ssm      sampled softmax with correction none | logq (Yi et al. 2019) | improved (Khrylchenko et al. 2025)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

Objective = Literal["bce", "softmax", "ssm"]
Sampler = Literal["uniform", "inbatch", "popularity", "mixed"]
Correction = Literal["none", "logq", "improved"]
BCEFix = Literal["none", "iw", "shift"]


@dataclass
class LossConfig:
    objective: Objective = "bce"
    """bce | softmax | ssm"""
    k: int = 256
    """negatives per positive (shared negatives: k per batch)"""
    sampler: Sampler = "uniform"
    correction: Correction = "none"
    """only for objective=ssm"""
    t: float = 0.0
    """gBCE calibration parameter; t=0 gives plain BCE (beta=1), t=1 full Theorem 5.1 correction"""
    neg_weight: Literal["one", "inv_alpha"] = "one"
    """wBCE: weight 1/alpha on negatives"""
    gamma_pos: float = 0.0
    """focal exponent on the positive term"""
    gamma_neg: float = 0.0
    """focal exponent on the negative terms"""
    bce_fix: BCEFix = "none"
    """H4: none | iw (self-normalised importance weights) | shift (logit - log(N Q))"""
    pop_power: float = 0.75
    """a in Q_pop ∝ pop^a"""
    mask_accidental_hits: bool = True
    """exclude sampled negatives equal to the positive (ablation C turns it off)"""


def gbce_beta(k: int, n_items: int, t: float) -> float:
    alpha = k / (n_items - 1)
    return alpha * (t * (1.0 - 1.0 / alpha) + 1.0 / alpha)


class SequenceLoss(torch.nn.Module):
    def __init__(self, cfg: LossConfig, n_items: int, pop: np.ndarray | None = None):
        super().__init__()
        self.cfg, self.N = cfg, n_items
        if cfg.sampler == "popularity":
            assert pop is not None
            q = np.asarray(pop, dtype=np.float64) ** cfg.pop_power
            q[0] = 0.0
            self.register_buffer("q_pop", torch.tensor(q / q.sum(), dtype=torch.float64), persistent=False)
        if cfg.objective == "bce":
            self.alpha = cfg.k / (n_items - 1)
            self.beta = gbce_beta(cfg.k, n_items, cfg.t)
        if cfg.objective != "bce" and (cfg.gamma_pos or cfg.gamma_neg or cfg.bce_fix != "none"):
            raise ValueError("focal / H4 options only apply to objective=bce")
        if cfg.objective == "bce" and cfg.correction != "none":
            raise ValueError("logQ corrections apply to objective=ssm; for BCE use bce_fix (H4)")

    # ------------------------------------------------------------------ sampling
    def sample(self, pos: torch.Tensor) -> tuple[torch.Tensor, bool, torch.Tensor | None]:
        """Returns (negatives, shared, logQ). negatives: [P, k] (per position) or [k] (shared).
        logQ: log Q(d) for the negatives with the same shape (None for uniform)."""
        cfg, N, dev = self.cfg, self.N, pos.device
        P, k = pos.shape[0], cfg.k
        if cfg.sampler == "uniform":
            return torch.randint(1, N + 1, (P, k), device=dev), False, None
        if cfg.sampler == "inbatch":
            negs = pos[torch.randint(0, P, (k,), device=dev)]
            return negs, True, None
        if cfg.sampler == "popularity":
            negs = torch.multinomial(self.q_pop, k, replacement=True)
            return negs, True, None
        if cfg.sampler == "mixed":
            ku = k // 2
            uni = torch.randint(1, N + 1, (P, ku), device=dev)
            inb = pos[torch.randint(0, P, (k - ku,), device=dev)]
            return torch.cat([uni, inb.expand(P, -1)], dim=1), False, None
        raise ValueError(cfg.sampler)

    def q_of(self, items: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Exact sampling probability Q(d) of a single draw, float64, same shape as items."""
        cfg, N = self.cfg, self.N
        if cfg.sampler == "uniform":
            return torch.full(items.shape, 1.0 / N, dtype=torch.float64, device=items.device)
        if cfg.sampler == "popularity":
            return self.q_pop[items]
        counts = torch.bincount(pos, minlength=N + 1).double()
        qb = counts[items] / pos.shape[0]
        if cfg.sampler == "inbatch":
            return qb
        if cfg.sampler == "mixed":
            return 0.5 / N + 0.5 * qb
        raise ValueError(cfg.sampler)

    # ------------------------------------------------------------------ forward
    def forward(self, h: torch.Tensor, pos: torch.Tensor, E: torch.Tensor) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg
        if cfg.objective == "softmax":
            logits = (h @ E[1:].T).float()
            return F.cross_entropy(logits, pos - 1), {}

        s_pos = (h * E[pos]).sum(-1).float()  # [P]
        negs, shared, _ = self.sample(pos)
        if shared:
            s_neg = (h @ E[negs].T).float()  # [P, k]
            negs_full = negs.expand(pos.shape[0], -1)
        else:
            s_neg = torch.einsum("pd,pkd->pk", h, E[negs]).float()
            negs_full = negs
        valid = negs_full != pos[:, None] if cfg.mask_accidental_hits else torch.ones_like(negs_full, dtype=torch.bool)
        logs = {"neg_masked_frac": 1.0 - valid.float().mean().detach()}

        if cfg.objective == "bce":
            return self._bce(s_pos, s_neg, valid, negs_full, pos), logs
        return self._ssm(s_pos, s_neg, valid, negs_full, pos), logs

    def _bce(self, s_pos, s_neg, valid, negs, pos):
        cfg = self.cfg
        sp = s_pos.double()
        pos_term = -self.beta * F.softplus(-sp)  # beta * log sigma(s+)  (gBCE: log sigma^beta)
        if cfg.gamma_pos:
            pos_term = pos_term * torch.exp(-cfg.gamma_pos * F.softplus(sp))  # (1 - sigma)^gamma
        sn = s_neg
        w = torch.ones_like(sn)
        if cfg.bce_fix != "none":
            logq = torch.log(self.q_of(negs, pos)).float()
            log_nq = logq + math.log(self.N)
            if cfg.bce_fix == "shift":
                sn = sn - log_nq
            else:  # importance weights (1/N)/Q, self-normalised over valid negatives to sum to k
                lw = (-log_nq).masked_fill(~valid, float("-inf"))
                w = cfg.k * torch.softmax(lw, dim=-1)
        if cfg.neg_weight == "inv_alpha":
            w = w / self.alpha
        neg_term = -F.softplus(sn)  # log(1 - sigma(s))
        if cfg.gamma_neg:
            neg_term = neg_term * torch.exp(-cfg.gamma_neg * F.softplus(-sn))  # sigma^gamma
        neg_term = (w * neg_term).masked_fill(~valid, 0.0).sum(-1)
        loss = -(pos_term + neg_term.double()) / (cfg.k + 1)
        return loss.mean().float()

    def _ssm(self, s_pos, s_neg, valid, negs, pos):
        cfg = self.cfg
        if cfg.correction == "none" or (cfg.sampler == "uniform" and cfg.correction == "logq"):
            logits = torch.cat([s_pos[:, None], s_neg.masked_fill(~valid, float("-inf"))], dim=1)
            return F.cross_entropy(logits, torch.zeros_like(pos))
        q_neg = self.q_of(negs, pos)
        q_pos = self.q_of(pos, pos)
        if cfg.correction == "logq":
            lp = s_pos - torch.log(q_pos).float()
            ln = (s_neg - torch.log(q_neg).float()).masked_fill(~valid, float("-inf"))
            logits = torch.cat([lp[:, None], ln], dim=1)
            return F.cross_entropy(logits, torch.zeros_like(pos))
        # improved logQ: Q'(d) = Q(d) / (1 - Q(i+)), positive excluded from the denominator,
        # loss weighted by sg(1 - P_hat)
        q_prime = q_neg / torch.clamp(1.0 - q_pos, min=1e-12)[:, None]
        ln = (s_neg - torch.log(q_prime).float()).masked_fill(~valid, float("-inf"))
        lse = torch.logsumexp(ln, dim=-1)
        n = valid.sum(-1).clamp(min=1).float()
        p_hat = torch.sigmoid(s_pos - (lse - torch.log(n)))
        w = (1.0 - p_hat).detach()
        loss = w * (lse - s_pos)
        has_neg = valid.any(-1)
        return (loss * has_neg).sum() / has_neg.sum().clamp(min=1)
