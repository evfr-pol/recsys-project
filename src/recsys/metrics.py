"""Evaluation (ranking, beyond-accuracy, calibration, slices), shared by neural models and baselines.

Usage: ev = Evaluator(data, examples, full=True, prob="sigmoid"); for each batch of examples call
ev.update(scores, idx, hist_b, hist_i, target) with RAW scores [B, n_items + 1]; then ev.compute().
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import torch

from recsys.data.splits import Examples, SplitData

KS_ACC = (1, 5, 10, 20, 50, 100)
KS_BEYOND = (10, 100)
K_CAL = 100
BUCKETS = ("head", "mid", "tail")


def popularity_buckets(pop: np.ndarray) -> np.ndarray:
    """0/1/2 = head/mid/tail: items sorted by train popularity (desc), each bucket ≈ 1/3 of train
    interactions. Index = item id; padding and unseen items go to tail."""
    order = np.argsort(-pop, kind="stable")
    cum_before = np.cumsum(pop[order]) - pop[order]
    b = np.minimum((3 * cum_before / max(pop.sum(), 1)).astype(np.int64), 2)
    out = np.full(len(pop), 2, dtype=np.int64)
    out[order] = b
    out[pop == 0] = 2
    return out


def attribute_matrix(attrs: list[list[str]]) -> np.ndarray | None:
    vocab = sorted({a for lst in attrs for a in lst})
    if not vocab:
        return None
    col = {a: j for j, a in enumerate(vocab)}
    A = np.zeros((len(attrs), len(vocab)), dtype=np.float32)
    for i, lst in enumerate(attrs):
        for a in lst:
            A[i, col[a]] = 1.0
    return A


def ranks_from_scores(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """scores already masked (-inf outside C_e). Rank with ties split in half."""
    ar = torch.arange(scores.shape[0], device=scores.device)
    st = scores[ar, target][:, None]
    gt = (scores > st).sum(1).double()
    eq = (scores == st).sum(1).double() - 1.0
    return 1.0 + gt + 0.5 * eq


def mask_scores(scores: torch.Tensor, cand: torch.Tensor, hist_b: torch.Tensor, hist_i: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
    ar = torch.arange(scores.shape[0], device=scores.device)
    st = scores[ar, target].clone()
    m = scores.masked_fill(~cand[None, :], float("-inf"))
    m[hist_b, hist_i] = float("-inf")
    m[ar, target] = st
    return m


def ndcg_from_ranks(r: np.ndarray, k: int) -> np.ndarray:
    return np.where(r <= k, 1.0 / np.log2(1.0 + r), 0.0)


class Evaluator:
    def __init__(self, data: SplitData, examples: Examples, full: bool = True,
                 prob: Literal["sigmoid", "softmax", "none"] = "none", device: torch.device | str = "cpu"):
        self.data, self.ex, self.full, self.prob = data, examples, full, prob
        self.device = torch.device(device)
        self.cand = torch.from_numpy(data.candidate_mask).to(self.device)
        self.n_cand = int(data.candidate_mask.sum())
        self.ranks = np.full(len(examples), np.nan)
        if not full:
            return
        self.pop = torch.from_numpy(data.pop).to(self.device)
        self.n_train = float(data.pop.sum())
        self.self_info = -torch.log2((self.pop + 1.0) / (self.n_train + data.n_items))
        self.bucket_np = popularity_buckets(data.pop)
        self.bucket_oh = torch.nn.functional.one_hot(torch.from_numpy(self.bucket_np), 3).double().to(self.device)
        A = attribute_matrix(data.item_attrs)
        self.A = torch.from_numpy(A).to(self.device) if A is not None else None
        self.k_top = min(max(KS_BEYOND + (K_CAL,)), self.n_cand)
        self.freq = {k: torch.zeros(data.n_items + 1, dtype=torch.float64, device=self.device) for k in KS_BEYOND}
        self.arp = {k: 0.0 for k in KS_BEYOND}
        self.nov = {k: 0.0 for k in KS_BEYOND}
        self.ild_sum, self.ild_n = 0.0, 0
        self.S_sum, self.S_abs_sum = 0.0, 0.0
        self.ptop_sum = torch.zeros(self.k_top, dtype=torch.float64, device=self.device)
        self.bucket_mass = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.n_seen = 0

    @torch.no_grad()
    def update(self, scores: torch.Tensor, idx: torch.Tensor, hist_b: torch.Tensor, hist_i: torch.Tensor,
               target: torch.Tensor) -> torch.Tensor:
        scores = scores.to(self.device, torch.float32)
        target, hist_b, hist_i = target.to(self.device), hist_b.to(self.device), hist_i.to(self.device)
        m = mask_scores(scores, self.cand, hist_b, hist_i, target)
        r = ranks_from_scores(m, target)
        self.ranks[idx.cpu().numpy()] = r.cpu().numpy()
        if not self.full:
            return r
        B = scores.shape[0]
        self.n_seen += B
        top = m.topk(self.k_top, dim=1).indices
        for k in KS_BEYOND:
            tk = top[:, :k]
            self.freq[k] += torch.bincount(tk.reshape(-1), minlength=self.data.n_items + 1).double()
            self.arp[k] += self.pop[tk].sum().item() / k
            self.nov[k] += self.self_info[tk].sum().item() / k
        if self.A is not None:
            a = self.A[top[:, :10]]  # B,10,G
            inter = a @ a.transpose(1, 2)
            sz = a.sum(-1)
            union = sz[:, :, None] + sz[:, None, :] - inter
            iu = torch.triu_indices(10, 10, 1, device=self.device)
            inter_p, union_p = inter[:, iu[0], iu[1]], union[:, iu[0], iu[1]]
            ok = union_p > 0
            dist = torch.where(ok, 1.0 - inter_p / union_p.clamp(min=1e-9), torch.zeros_like(union_p))
            n_ok = ok.sum(1)
            has = n_ok > 0
            self.ild_sum += (dist.sum(1)[has] / n_ok[has]).sum().item()
            self.ild_n += int(has.sum().item())
        if self.prob != "none":
            raw = scores.masked_fill(~self.cand[None, :], float("-inf"))
            p = torch.sigmoid(raw) if self.prob == "sigmoid" else torch.softmax(raw, dim=1)
            p = p.double()
            S = p.sum(1)
            self.S_sum += S.sum().item()
            self.S_abs_sum += (S - 1.0).abs().sum().item()
            self.ptop_sum += p.gather(1, top).sum(0)
            self.bucket_mass += (p @ self.bucket_oh).sum(0)
        return r

    # ------------------------------------------------------------------ results
    def accuracy(self, ranks: np.ndarray, users: np.ndarray, prefix: str) -> dict:
        out = {}
        per = {"mrr": 1.0 / ranks}
        for k in KS_ACC:
            hit = (ranks <= k).astype(np.float64)
            per[f"hr@{k}"] = hit
            per[f"ndcg@{k}"] = ndcg_from_ranks(ranks, k)
            per[f"prec@{k}"] = hit / k
        df = pd.DataFrame(per)
        for name, v in df.mean().items():
            out[f"{prefix}{name}"] = float(v)
        if len(np.unique(users)) != len(users):  # user-level average (differs only in temporal)
            for name, v in df.groupby(users).mean().mean().items():
                out[f"{prefix}user/{name}"] = float(v)
        return out

    def compute(self, prefix: str = "test/") -> tuple[dict, dict]:
        """Returns (scalar metrics, curves/arrays for json)."""
        ok = ~np.isnan(self.ranks)
        r, users = self.ranks[ok], self.ex.user[ok]
        out = {f"{prefix}n_examples": int(ok.sum())}
        out.update(self.accuracy(r, users, prefix))
        curves: dict = {}
        if not self.full:
            return out, curves
        n = max(self.n_seen, 1)
        N = self.n_cand
        cand_idx = torch.nonzero(self.cand).squeeze(1)
        for k in KS_BEYOND:
            f = self.freq[k][cand_idx]
            q = f / f.sum()
            out[f"{prefix}coverage@{k}"] = float((f > 0).double().mean())
            out[f"{prefix}arp@{k}"] = self.arp[k] / n
            out[f"{prefix}novelty@{k}"] = self.nov[k] / n
            nz = q[q > 0]
            out[f"{prefix}entropy@{k}"] = float(-(nz * torch.log2(nz)).sum())
            qs = torch.sort(q).values
            j = torch.arange(1, N + 1, device=qs.device, dtype=torch.float64)
            out[f"{prefix}gini@{k}"] = float(((2 * j - N - 1) * qs).sum() / max(N - 1, 1))
        if self.A is not None and self.ild_n:
            out[f"{prefix}ild@10"] = self.ild_sum / self.ild_n
        # calibration
        prec = np.array([np.mean(r <= k) / k for k in range(1, self.k_top + 1)])
        tb = self.bucket_np[self.ex.target[ok]]
        pi = np.array([np.mean(tb == b) for b in range(3)])
        curves["prec_at_k"] = prec.tolist()
        curves["target_bucket_share"] = pi.tolist()
        for b, name in enumerate(BUCKETS):
            out[f"{prefix}bucket_share/{name}"] = float(pi[b])
        if self.prob != "none":
            ptop = (self.ptop_sum / n).cpu().numpy()
            pbar = np.cumsum(ptop) / np.arange(1, len(ptop) + 1)
            out[f"{prefix}calib/S_mean"] = self.S_sum / n
            out[f"{prefix}calib/abs_S_minus_1"] = self.S_abs_sum / n
            out[f"{prefix}calib/ece"] = float(np.mean(np.abs(pbar - prec)))
            for k in (1, 10, 100):
                if k <= len(pbar):
                    out[f"{prefix}calib/pbar@{k}"] = float(pbar[k - 1])
            mass = (self.bucket_mass / n).cpu().numpy()
            for b, name in enumerate(BUCKETS):
                out[f"{prefix}calib/pred_mass/{name}"] = float(mass[b])
            curves["pbar_at_k"] = pbar.tolist()
            curves["pred_bucket_mass"] = mass.tolist()
        out.update(self.slices(r, ok, prefix))
        return out, curves

    def slices(self, r: np.ndarray, ok: np.ndarray, prefix: str) -> dict:
        out = {}
        ex = self.ex
        groups = {"pop": np.array(BUCKETS)[self.bucket_np[ex.target[ok]]]}
        rating = ex.rating[ok]
        if np.isfinite(rating).any():
            groups["rating"] = np.where(np.isfinite(rating), np.nan_to_num(rating).round().astype(int).astype(str), "na")
        hl = ex.hist_len[ok]
        qs = np.quantile(hl, [0.25, 0.5, 0.75])
        groups["histlen"] = np.array(["q1", "q2", "q3", "q4"])[np.searchsorted(qs, hl, side="left").clip(0, 3)]
        for gname, g in groups.items():
            for val in np.unique(g):
                sel = g == val
                rr = r[sel]
                key = f"{prefix}slice/{gname}={val}/"
                out[key + "n"] = int(sel.sum())
                out[key + "hr@10"] = float(np.mean(rr <= 10))
                out[key + "ndcg@10"] = float(ndcg_from_ranks(rr, 10).mean())
                out[key + "mrr"] = float(np.mean(1.0 / rr))
        return out
