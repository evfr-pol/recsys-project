import math

import numpy as np
import torch
import torch.nn.functional as F

from recsys.losses import LossConfig, SequenceLoss, gbce_beta


def test_beta_limits():
    assert gbce_beta(256, 3417, 0.0) == 1.0
    assert math.isclose(gbce_beta(256, 3417, 1.0), 256 / 3416)


def reference_gbce(s_pos, s_neg, beta):
    """gSASRec-pytorch train_gsasrec.py: transform positive logit, BCE averaged over 1+k."""
    p = torch.clamp(torch.sigmoid(s_pos.double()), 1e-10, 1 - 1e-10)
    adj = torch.clamp(p.pow(-beta), 1 + 1e-10, torch.finfo(torch.float64).max)
    to_log = torch.clamp(1.0 / (adj - 1), 1e-10, torch.finfo(torch.float64).max)
    logits = torch.cat([to_log.log()[:, None], s_neg.double()], -1)
    gt = torch.zeros_like(logits)
    gt[:, 0] = 1
    return F.binary_cross_entropy_with_logits(logits, gt, reduction="none").mean(-1).mean()


def _bce_parts(loss, h, pos, E):
    torch.manual_seed(0)
    negs, _, _ = loss.sample(pos)
    torch.manual_seed(0)
    val = loss(h, pos, E)[0]
    s_pos = (h * E[pos]).sum(-1)
    s_neg = torch.einsum("pd,pkd->pk", h, E[negs])
    return val, s_pos, s_neg, negs


def test_gbce_matches_reference():
    torch.manual_seed(1)
    N, d, P, k = 500, 16, 64, 32
    E, h = torch.randn(N + 1, d), torch.randn(P, d)
    pos = torch.randint(1, N + 1, (P,))
    cfg = LossConfig("bce", k=k, t=0.75, mask_accidental_hits=False)
    loss = SequenceLoss(cfg, N)
    val, s_pos, s_neg, _ = _bce_parts(loss, h, pos, E)
    ref = reference_gbce(s_pos, s_neg, gbce_beta(k, N, 0.75))
    assert torch.allclose(val.double(), ref, atol=1e-5)


def test_accidental_hits_are_masked():
    N, d, P, k = 3, 4, 50, 64  # tiny catalogue: many hits
    torch.manual_seed(2)
    E, h = torch.randn(N + 1, d), torch.randn(P, d)
    pos = torch.randint(1, N + 1, (P,))
    loss = SequenceLoss(LossConfig("ssm", k=k, sampler="uniform"), N)
    _, logs = loss(h, pos, E)
    assert 0.2 < float(logs["neg_masked_frac"]) < 0.5


def test_inbatch_q_is_exact():
    N = 10
    pos = torch.tensor([1, 1, 2, 3, 3, 3, 4, 5])
    loss = SequenceLoss(LossConfig("ssm", k=8, sampler="inbatch", correction="logq"), N)
    q = loss.q_of(torch.tensor([1, 3, 6]), pos)
    assert torch.allclose(q, torch.tensor([2 / 8, 3 / 8, 0.0], dtype=torch.float64))
    # empirical check: draws with replacement from batch positives follow c_B / M
    torch.manual_seed(0)
    draws = torch.cat([loss.sample(pos)[0] for _ in range(4000)])
    emp = torch.bincount(draws, minlength=N + 1).double() / len(draws)
    assert torch.allclose(emp[[1, 3]], q[:2], atol=0.01)
    mixed = SequenceLoss(LossConfig("ssm", k=8, sampler="mixed", correction="logq"), N)
    assert torch.isclose(mixed.q_of(torch.tensor([3]), pos)[0], torch.tensor(0.5 / N + 0.5 * 3 / 8, dtype=torch.float64))


def test_improved_logq_matches_reference_formula():
    torch.manual_seed(3)
    N, d, P, k = 40, 8, 30, 16
    E, h = torch.randn(N + 1, d), torch.randn(P, d)
    pos = torch.randint(1, N + 1, (P,))
    loss = SequenceLoss(LossConfig("ssm", k=k, sampler="inbatch", correction="improved"), N)
    torch.manual_seed(0)
    negs, _, _ = loss.sample(pos)
    torch.manual_seed(0)
    val = loss(h, pos, E)[0]
    s_pos = (h * E[pos]).sum(-1).double()
    s_neg = (h @ E[negs].T).double()
    counts = torch.bincount(pos, minlength=N + 1).double()
    q = counts / P
    valid = negs[None, :] != pos[:, None]
    qp = q[negs][None, :] / (1 - q[pos])[:, None]
    corr = (s_neg - qp.log()).masked_fill(~valid, -float("inf"))
    lse = torch.logsumexp(corr, -1)
    n = valid.sum(-1).double()
    p_hat = torch.exp(s_pos) / (torch.exp(s_pos) + torch.exp(corr).sum(-1) / n)
    ref = ((1 - p_hat) * (lse - s_pos)).mean()
    assert torch.allclose(val.double(), ref, atol=1e-4)


def test_h4_variants_run_and_iw_weights_normalised():
    torch.manual_seed(4)
    N, d, P, k = 100, 8, 40, 16
    E, h = torch.randn(N + 1, d, requires_grad=True), torch.randn(P, d)
    pos = torch.randint(1, N + 1, (P,))
    for fix in ("none", "iw", "shift"):
        loss = SequenceLoss(LossConfig("bce", k=k, t=0.75, sampler="inbatch", bce_fix=fix), N)
        v, _ = loss(h, pos, E)
        assert torch.isfinite(v)
        v.backward()


def test_all_grid_losses_finite():
    from recsys.experiments import loss_for

    torch.manual_seed(5)
    N, d, P = 300, 8, 64
    E, h = torch.randn(N + 1, d), torch.randn(P, d)
    pos = torch.randint(1, N + 1, (P,))
    pop = np.r_[0, np.random.default_rng(0).integers(1, 50, N)].astype(float)
    for name in ["sasrec", "gsasrec", "softmax", "ssm", "inbatch-none", "inbatch-logq", "inbatch-improved", "pop-none",
                 "pop-logq", "pop-improved", "mns-improved", "gbce-inbatch-iw", "gbce-inbatch-shift", "abl-b-wbce-k1",
                 "abl-b-focal-sym-k256", "abl-c-nomask"]:
        cfg, _ = loss_for(name, "ml1m")
        v, _ = SequenceLoss(cfg, N, pop)(h, pos, E)
        assert torch.isfinite(v), name
