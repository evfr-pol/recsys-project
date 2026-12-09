"""LOO and global temporal splits built from processed interactions.

All events live in one flat array sorted by (user, ts) stably; a user's sequence is
flat_items[user_offset[u] : user_offset[u+1]]. A training sequence is a prefix of length
train_len[u]; an evaluation example is (user, history = prefix of length hist_len, target).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from recsys.paths import processed_dir

DEFAULT_TEMPORAL_FRAC = {"ml1m": 0.10, "beauty": 0.10}


@dataclass
class Examples:
    user: np.ndarray  # int64 [E]
    hist_len: np.ndarray  # int64 [E], history = first hist_len events of the user
    target: np.ndarray  # int64 [E]
    ts: np.ndarray  # int64 [E] timestamp of the target event
    rating: np.ndarray  # float32 [E] (NaN if unknown)

    def __len__(self) -> int:
        return len(self.target)

    def subset(self, idx: np.ndarray) -> Examples:
        return Examples(self.user[idx], self.hist_len[idx], self.target[idx], self.ts[idx], self.rating[idx])


@dataclass
class SplitData:
    dataset: str
    split: str
    n_users: int
    n_items: int  # items are 1..n_items, 0 = padding
    flat_items: np.ndarray
    flat_ts: np.ndarray
    flat_rating: np.ndarray
    user_offset: np.ndarray  # [n_users + 1]
    train_len: np.ndarray  # [n_users]
    val: Examples
    test: Examples
    pop: np.ndarray  # float64 [n_items + 1], interaction counts in D_train
    candidate_mask: np.ndarray  # bool [n_items + 1], items that may be recommended
    item_attrs: list[list[str]] = field(default_factory=list)  # index = item id
    meta: dict = field(default_factory=dict)

    def train_seq(self, u: int) -> np.ndarray:
        s = self.user_offset[u]
        return self.flat_items[s : s + self.train_len[u]]

    def history(self, u: int, hist_len: int) -> np.ndarray:
        s = self.user_offset[u]
        return self.flat_items[s : s + hist_len]

    @property
    def train_users(self) -> np.ndarray:
        return np.nonzero(self.train_len >= 2)[0]

    @property
    def n_train_events(self) -> int:
        return int(self.train_len.sum())

    def train_pairs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(user, item, ts) of all training interactions."""
        users = np.repeat(np.arange(self.n_users), self.train_len)
        pos = _positions_from_lengths(self.train_len)
        idx = self.user_offset[users] + pos
        return users, self.flat_items[idx].astype(np.int64), self.flat_ts[idx]


def _positions_from_lengths(lengths: np.ndarray) -> np.ndarray:
    total = int(lengths.sum())
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.arange(total) - starts


def load_interactions(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    d = processed_dir() / dataset
    inter = pd.read_parquet(d / "interactions.parquet")
    items = pd.read_parquet(d / "items.parquet")
    stats = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else {}
    return inter, items, stats


def build_split(inter: pd.DataFrame, items: pd.DataFrame | None, dataset: str, split: str, temporal_frac: float | None = None) -> SplitData:
    # interactions are already stably sorted by (user, ts); re-assert cheaply
    u = inter["user"].to_numpy(np.int64)
    if np.any(np.diff(u) < 0):
        order = np.lexsort((inter["row"].to_numpy(), inter["ts"].to_numpy(), u))
        inter = inter.iloc[order].reset_index(drop=True)
        u = inter["user"].to_numpy(np.int64)
    flat_items = inter["item"].to_numpy(np.int64)
    flat_ts = inter["ts"].to_numpy(np.int64)
    flat_rating = inter["rating"].to_numpy(np.float32)
    n_users = int(u.max()) + 1
    n_items = int(flat_items.max())
    lengths = np.bincount(u, minlength=n_users)
    offset = np.r_[0, np.cumsum(lengths)]
    pos = np.arange(len(u)) - offset[u]
    L = lengths[u]

    meta: dict = {"dataset": dataset, "split": split}
    if split == "loo":
        train_len = np.where(lengths >= 3, lengths - 2, lengths)
        val_sel = (L >= 3) & (pos == L - 2)
        test_sel = (L >= 3) & (pos == L - 1)
    elif split == "temporal":
        if dataset == "ml1m_bert4rec":
            raise ValueError("ml1m_bert4rec has no timestamps: temporal split is undefined")
        n = temporal_frac if temporal_frac is not None else DEFAULT_TEMPORAL_FRAC[dataset]
        ts_sorted = np.sort(flat_ts, kind="stable")
        E = len(ts_sorted)
        t_val = ts_sorted[int(np.floor((1 - 2 * n) * E))]
        t_test = ts_sorted[int(np.floor((1 - n) * E))]
        meta.update(temporal_frac=n, t_val=int(t_val), t_test=int(t_test))
        # per user, training events are the prefix with ts < t_val (sequences are sorted by ts)
        train_len = np.bincount(u[flat_ts < t_val], minlength=n_users)
        val_sel = (flat_ts >= t_val) & (flat_ts < t_test) & (pos >= 1)
        test_sel = (flat_ts >= t_test) & (pos >= 1)
    else:
        raise ValueError(f"unknown split {split!r}")

    # popularity on D_train
    tr_users = np.repeat(np.arange(n_users), train_len)
    tr_idx = offset[tr_users] + _positions_from_lengths(train_len)
    pop = np.bincount(flat_items[tr_idx], minlength=n_items + 1).astype(np.float64)
    pop[0] = 0

    candidate_mask = np.ones(n_items + 1, dtype=bool)
    candidate_mask[0] = False
    if split == "temporal":
        warm = pop > 0
        candidate_mask &= warm  # cold items (absent from D_train) are neither targets nor candidates
        val_sel &= warm[flat_items]
        test_sel &= warm[flat_items]

    def mk(sel: np.ndarray) -> Examples:
        idx = np.nonzero(sel)[0]
        return Examples(u[idx], pos[idx], flat_items[idx], flat_ts[idx], flat_rating[idx])

    attrs: list[list[str]] = [[] for _ in range(n_items + 1)]
    if items is not None and "attrs" in items:
        for it, a in zip(items["item"].to_numpy(), items["attrs"]):
            attrs[int(it)] = list(a) if a is not None else []

    val, test = mk(val_sel), mk(test_sel)
    meta.update(
        n_users=n_users, n_items=n_items, n_train_events=int(train_len.sum()),
        n_val=len(val), n_test=len(test), n_candidates=int(candidate_mask.sum()),
        n_train_users=int((train_len >= 2).sum()),
    )
    return SplitData(dataset, split, n_users, n_items, flat_items, flat_ts, flat_rating, offset, train_len,
                     val, test, pop, candidate_mask, attrs, meta)


@lru_cache(maxsize=4)
def load_split(dataset: str, split: str, temporal_frac: float | None = None) -> SplitData:
    inter, items, _ = load_interactions(dataset)
    return build_split(inter, items, dataset, split, temporal_frac)
