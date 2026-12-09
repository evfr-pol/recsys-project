"""End-to-end smoke tests on a tiny synthetic dataset (CPU, seconds)."""

import json

import pytest

from recsys.config import DataConfig, LogConfig, OptimConfig, TrainConfig
from recsys.experiments import loss_for


@pytest.mark.parametrize("split", ["loo", "temporal"])
@pytest.mark.parametrize("name", ["gsasrec", "inbatch-improved", "softmax", "gbce-inbatch-iw"])
def test_train_smoke(synth_root, split, name):
    from recsys.train import train

    loss, _ = loss_for(name, "ml1m")
    loss.k = min(loss.k, 16)
    cfg = TrainConfig(name=name, data=DataConfig("ml1m", split, max_len=20, num_workers=0), loss=loss,
                      optim=OptimConfig(max_epochs=3, patience=2, batch_size=32, eval_batch_size=64),
                      log=LogConfig(mode="disabled", save_val_per_user=True))
    res = train(cfg)
    m = res["metrics"]
    assert 0 <= m["test/ndcg@10"] <= 1 and m["test/n_examples"] > 0
    assert "test/calib/ece" in m and "test/ild@10" in m and "test/coverage@10" in m
    assert any(k.startswith("test/slice/rating=") for k in m)
    run = synth_root / "out" / "runs" / cfg.run_id
    assert (run / "results.json").exists() and (run / "test_ranks.npz").exists() and (run / "ckpt" / "best.ckpt").exists()
    assert (run / "val_per_user.npz").exists()


@pytest.mark.parametrize("model", ["pop", "decaypop-pow", "markov", "itemknn", "ease", "ials-default", "ials", "bpr"])
def test_baselines_smoke(synth_root, model):
    from recsys.baselines.run import BaselineJob, run_baseline

    res = run_baseline(BaselineJob(model=model, dataset="ml1m", split="temporal", n_trials=2, seeds=(0,), wandb_mode="disabled"))
    assert 0 <= res[0]["metrics"]["test/ndcg@10"] <= 1


def test_aggregate_local(synth_root, tmp_path):
    from recsys.aggregate import aggregate
    from recsys.train import train

    loss, _ = loss_for("sasrec", "ml1m")
    for name, seed in (("sasrec-smoke", 0), ("sasrec-smoke", 1), ("sasrec", 0)):
        # "sasrec" s0 is a grid run id trained with a different config than the grid's: must not be counted
        train(TrainConfig(name=name, seed=seed, data=DataConfig("ml1m", "loo", max_len=20, num_workers=0), loss=loss,
                          optim=OptimConfig(max_epochs=2, patience=2, batch_size=32), log=LogConfig(mode="disabled")))
    aggregate(local_dir=str(synth_root / "out"), out=str(tmp_path / "res"))
    import pandas as pd

    runs = pd.read_csv(tmp_path / "res" / "runs.csv")
    assert sorted(runs.run_id) == ["ml1m-loo-sasrec-smoke-s0", "ml1m-loo-sasrec-smoke-s1"]
    assert (tmp_path / "res" / "summary.csv").exists()


def test_grid_size():
    from recsys.experiments import grid, group_of

    g = grid()
    counts = {}
    for c in g.values():
        counts[group_of(c)] = counts.get(group_of(c), 0) + 1
    assert counts == {"main": 159, "ablation": 42, "sanity": 6, "tune": 3}


def test_warmup_and_config_guard(synth_root):
    """min_sequences keeps early stopping from ending training; a run dir of another config is not reused."""
    from dataclasses import replace

    from recsys.train import is_done, train

    loss, _ = loss_for("sasrec", "ml1m")
    cfg = TrainConfig(name="warm", data=DataConfig("ml1m", "loo", max_len=20, num_workers=0), loss=loss,
                      optim=OptimConfig(max_epochs=4, patience=1, min_delta=1.0, min_sequences=10**9, batch_size=32),
                      log=LogConfig(mode="disabled"))
    assert not is_done(cfg)
    res = train(cfg)
    assert res["info"]["epochs"] == 4  # min_delta=1 => no improvement ever; warm-up overrides patience=1
    assert is_done(cfg)
    other = replace(cfg, optim=replace(cfg.optim, patience=3))
    assert not is_done(other)
    with pytest.raises(RuntimeError):
        train(other)


def test_warmup_then_early_stop(synth_root):
    """After the warm-up early stopping works normally (here: never improves, patience 1)."""
    from recsys.train import train

    loss, _ = loss_for("sasrec", "ml1m")
    cfg = TrainConfig(name="warm2", data=DataConfig("ml1m", "loo", max_len=20, num_workers=0), loss=loss,
                      optim=OptimConfig(max_epochs=8, patience=1, min_delta=1.0, min_sequences=1, batch_size=32),
                      log=LogConfig(mode="disabled"))
    res = train(cfg)
    assert res["info"]["epochs"] < 8 and res["info"]["stopped_by"] == "early_stopping"


def test_long_patience_for_gbce_inbatch_ml1m():
    from recsys.aggregate import _counts
    from recsys.experiments import grid
    from recsys.train import wandb_id

    g = grid()
    long = sorted(r for r, c in g.items() if c.optim.patience == 100)
    assert len(long) == 15 and all(r.startswith(("ml1m-loo-gbce-inbatch", "ml1m-temporal-gbce-inbatch")) for r in long)
    assert g["beauty-loo-gbce-inbatch-shift-s0"].optim.patience == 20
    assert g["ml1m-loo-gsasrec-s0"].optim.patience == 20
    rid = "ml1m-temporal-gbce-inbatch-shift-s0"
    new = g[rid].to_dict()
    old = json.loads(json.dumps(new))
    old["optim"]["patience"], old["optim"]["max_epochs"] = 20, 500
    new_wandb = {**json.loads(json.dumps(new)), "fingerprint": "x", "data_meta": {}, "_wandb": {}}  # as read from W&B
    new_wandb["optim"]["max_hours"] = int(new_wandb["optim"]["max_hours"])  # 22.0 may come back as 22
    assert _counts(new) and _counts(new_wandb) and not _counts(old)
    assert _counts({"name": "bl-ease", "model": "ease"})  # baselines always count
    assert wandb_id(g[rid]) == f"{rid}-{g[rid].fingerprint()}"


def test_warmup_callback_does_not_keep_stale_stop_flag():
    """Patience runs out on the plateau during warm-up, then the model improves: no stop at min_steps."""
    from types import SimpleNamespace

    import torch

    from recsys.train import WarmupEarlyStopping

    es = WarmupEarlyStopping(monitor="v", mode="max", patience=2, min_steps=100)
    tr = SimpleNamespace(should_stop=False, global_step=0, callback_metrics={}, current_epoch=0,
                         strategy=SimpleNamespace(reduce_boolean_decision=lambda x, all=True: x),
                         loggers=[], is_global_zero=True, sanity_checking=False, fast_dev_run=False)
    vals = [0.02] * 6 + [0.05, 0.08, 0.10, 0.12]  # plateau (patience exhausted), then learning
    for i, v in enumerate(vals):
        tr.global_step, tr.current_epoch = (i + 1) * 12, i
        tr.callback_metrics = {"v": torch.tensor(v)}
        es._run_early_stopping_check(tr)
        assert not tr.should_stop, i  # warm-up (steps < 100) never stops, and no stale flag survives
    tr.global_step = 200
    for v in (0.12, 0.12, 0.12):
        tr.callback_metrics = {"v": torch.tensor(v)}
        es._run_early_stopping_check(tr)
    assert tr.should_stop  # after warm-up, normal patience applies


def test_resume_keeps_bookkeeping(synth_root):
    """Resume from last.ckpt continues val_history/best_epoch; test() on best.ckpt does not truncate it."""
    from recsys.train import train

    loss, _ = loss_for("sasrec", "ml1m")
    mk = lambda e: TrainConfig(name="resume", data=DataConfig("ml1m", "loo", max_len=20, num_workers=0), loss=loss,
                               optim=OptimConfig(max_epochs=e, patience=50, min_sequences=0, batch_size=32),
                               log=LogConfig(mode="disabled", save_val_per_user=True))
    r1 = train(mk(2))
    assert len(r1["val_history"]) == 2
    run = synth_root / "out" / "runs" / r1["run_id"]
    (run / "results.json").unlink()
    (run / "CONFIG_KEY").write_text(mk(4).fingerprint())  # = a 4-epoch run interrupted after epoch 2
    r2 = train(mk(4))  # resumes from last.ckpt at epoch 2
    assert len(r2["val_history"]) == 4 and r2["val_history"][:2] == r1["val_history"]
    assert r2["info"]["epochs"] == 4
