
from recsys.data.splits import load_split


def test_loo(synth_root):
    d = load_split("ml1m", "loo")
    for e in range(len(d.test)):
        u = d.test.user[e]
        L = d.user_offset[u + 1] - d.user_offset[u]
        assert d.test.hist_len[e] == L - 1 and d.train_len[u] == L - 2
        assert d.test.target[e] == d.flat_items[d.user_offset[u] + L - 1]
    assert len(d.val) == len(d.test) == d.n_users


def test_temporal_no_leakage(synth_root):
    d = load_split("ml1m", "temporal", 0.1)
    t_val, t_test = d.meta["t_val"], d.meta["t_test"]
    u, i, ts = d.train_pairs()
    assert ts.max() < t_val
    assert (d.test.ts >= t_test).all() and ((d.val.ts >= t_val) & (d.val.ts < t_test)).all()
    assert (d.pop[d.test.target] > 0).all(), "cold targets must be dropped"
    assert (d.test.hist_len >= 1).all()
    # history of a test example = all earlier events of the user
    e = 0
    h_ts = d.flat_ts[d.user_offset[d.test.user[e]]: d.user_offset[d.test.user[e]] + d.test.hist_len[e]]
    assert (h_ts <= d.test.ts[e]).all()
    assert not d.candidate_mask[0] and (d.candidate_mask[1:] == (d.pop[1:] > 0)).all()
