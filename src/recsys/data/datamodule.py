"""Lightning DataModule: shifted-sequence training batches and evaluation examples."""

from __future__ import annotations

import os

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from recsys.data.splits import Examples, SplitData


def left_pad(seq: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=np.int64)
    seq = seq[-length:]
    if len(seq):
        out[-len(seq):] = seq
    return out


class TrainSequences(Dataset):
    """One item per training user: input = last max_len items before the final one,
    target = the same window shifted by one (as in SASRec / gSASRec-pytorch)."""

    def __init__(self, data: SplitData, max_len: int):
        self.data, self.max_len = data, max_len
        self.users = data.train_users

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, i: int):
        seq = self.data.train_seq(int(self.users[i]))[-(self.max_len + 1):]
        return torch.from_numpy(left_pad(seq[:-1], self.max_len)), torch.from_numpy(left_pad(seq[1:], self.max_len))


class EvalExamples(Dataset):
    def __init__(self, data: SplitData, ex: Examples, max_len: int):
        self.data, self.ex, self.max_len = data, ex, max_len

    def __len__(self) -> int:
        return len(self.ex)

    def __getitem__(self, i: int):
        hist = self.data.history(int(self.ex.user[i]), int(self.ex.hist_len[i]))
        return i, left_pad(hist, self.max_len), hist, int(self.ex.target[i])


def eval_collate(batch):
    idx, inp, hists, tgt = zip(*batch)
    hist_b = np.concatenate([np.full(len(h), j, dtype=np.int64) for j, h in enumerate(hists)])
    hist_i = np.concatenate(hists).astype(np.int64)
    return {
        "idx": torch.tensor(idx, dtype=torch.long),
        "input": torch.from_numpy(np.stack(inp)),
        "target": torch.tensor(tgt, dtype=torch.long),
        "hist_b": torch.from_numpy(hist_b),
        "hist_i": torch.from_numpy(hist_i),
    }


def resolve_workers(n: int) -> int:
    if n >= 0:
        return n
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS / Windows
        cpus = os.cpu_count() or 1
    return max(0, min(8, cpus - 1))


class SeqDataModule(L.LightningDataModule):
    def __init__(self, data: SplitData, max_len: int = 200, batch_size: int = 128, eval_batch_size: int = 512,
                 num_workers: int = 2, seed: int = 0, limit_eval_examples: int = 0, test_in_val: bool = False):
        super().__init__()
        self.data, self.max_len = data, max_len
        self.limit_eval_examples, self.test_in_val = limit_eval_examples, test_in_val
        self.batch_size, self.eval_batch_size = batch_size, eval_batch_size
        self.num_workers, self.seed = resolve_workers(num_workers), seed

    def _loader(self, ds, batch_size, shuffle=False, collate=None):
        g = torch.Generator()
        g.manual_seed(self.seed)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, collate_fn=collate,
                          num_workers=self.num_workers, persistent_workers=self.num_workers > 0,
                          pin_memory=torch.cuda.is_available(), drop_last=False)

    def train_dataloader(self):
        return self._loader(TrainSequences(self.data, self.max_len), self.batch_size, shuffle=True)

    def _eval(self, ex: Examples):
        n = self.limit_eval_examples
        if n > 0:
            ex = ex.subset(np.arange(min(n, len(ex))))
        return self._loader(EvalExamples(self.data, ex, self.max_len), self.eval_batch_size, collate=eval_collate)

    def val_dataloader(self):
        if self.test_in_val:  # ablation C: also track test NDCG per epoch (never used for selection)
            return [self._eval(self.data.val), self._eval(self.data.test)]
        return self._eval(self.data.val)

    def test_dataloader(self):
        return self._eval(self.data.test)
