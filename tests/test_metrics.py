import numpy as np
import torch

from recsys.metrics import (
    mask_scores,
    ndcg_from_ranks,
    popularity_buckets,
    ranks_from_scores,
)


def test_rank_ties_and_masking():
    s = torch.tensor([[-1e9, 0.5, 0.9, 0.5, 0.1, 0.9]])
    cand = torch.tensor([False, True, True, True, True, True])
    target = torch.tensor([1])
    # item 2 (0.9) is in history -> excluded; item 5 (0.9) beats target; item 3 ties
    m = mask_scores(s, cand, torch.tensor([0]), torch.tensor([2]), target)
    r = ranks_from_scores(m, target)
    assert r.item() == 1 + 1 + 0.5
    # target inside history must stay rankable
    m2 = mask_scores(s, cand, torch.tensor([0]), torch.tensor([1]), target)
    assert torch.isfinite(m2[0, 1])


def test_ndcg():
    r = np.array([1.0, 2.0, 11.0])
    assert np.allclose(ndcg_from_ranks(r, 10), [1.0, 1 / np.log2(3), 0.0])


def test_buckets_cover_thirds():
    pop = np.r_[0, 100, 50, 30, 10, 5, 5]
    b = popularity_buckets(pop)
    assert b[1] == 0 and b[6] == 2 and b[0] == 2
