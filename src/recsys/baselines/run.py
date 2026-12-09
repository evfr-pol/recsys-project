"""Optuna tuning on E_val (NDCG@10) + test evaluation for the baselines (CPU)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import optuna
import torch

from recsys.baselines.models import REGISTRY, Baseline
from recsys.data.splits import Examples, SplitData, load_split
from recsys.metrics import Evaluator, ndcg_from_ranks
from recsys.paths import run_dir

BASELINES = tuple(REGISTRY)


def search_space(name: str, trial: optuna.Trial) -> dict:
    if name in ("pop", "markov", "ials-default"):
        return {}
    if name == "decaypop-exp":
        return {"kernel": "exp", "tau": trial.suggest_float("tau", 0.5, 3000, log=True)}
    if name == "decaypop-pow":
        return {"kernel": "pow", "tau": trial.suggest_float("tau", 0.1, 1000, log=True), "p": trial.suggest_float("p", 0.1, 5.0)}
    if name == "decaypop-win":
        return {"kernel": "win", "window": trial.suggest_int("window", 1, 3000, log=True)}
    if name == "itemknn":
        return {"neighbors": trial.suggest_int("neighbors", 5, 2000, log=True), "shrink": trial.suggest_float("shrink", 0.0, 100.0)}
    if name == "ease":
        return {"lam": trial.suggest_float("lam", 1.0, 1e5, log=True)}
    if name == "ials":
        w = trial.suggest_categorical("weighting", ["none", "bm25", "tfidf"])
        p = {"factors": trial.suggest_categorical("factors", [32, 64, 128, 256]),
             "regularization": trial.suggest_float("regularization", 1e-3, 100.0, log=True),
             "alpha": trial.suggest_float("alpha", 0.1, 100.0, log=True),
             "iterations": trial.suggest_int("iterations", 10, 30), "weighting": w}
        if w == "bm25":
            p["K1"] = trial.suggest_float("K1", 1.0, 1000.0, log=True)
            p["B"] = trial.suggest_float("B", 0.0, 1.0)
        return p
    if name == "bpr":
        return {"factors": trial.suggest_categorical("factors", [32, 64, 128, 256]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
                "regularization": trial.suggest_float("regularization", 1e-5, 0.1, log=True),
                "iterations": trial.suggest_int("iterations", 30, 300, log=True)}
    raise KeyError(name)


def fixed_params(name: str) -> dict:
    return {"decaypop-exp": {"kernel": "exp"}, "decaypop-pow": {"kernel": "pow"}, "decaypop-win": {"kernel": "win"}}.get(name, {})


def evaluate(model: Baseline, data: SplitData, ex: Examples, full: bool, batch: int = 1024) -> Evaluator:
    ev = Evaluator(data, ex, full=full, prob="none", device="cpu")
    for s in range(0, len(ex), batch):
        idx = np.arange(s, min(s + batch, len(ex)))
        scores = torch.from_numpy(np.asarray(model.scores(ex, idx), dtype=np.float32))
        scores[:, 0] = float("-inf")
        hb, hi = [], []
        for j, e in enumerate(idx):
            h = data.history(int(ex.user[e]), int(ex.hist_len[e]))
            hb.append(np.full(len(h), j))
            hi.append(h)
        ev.update(scores, torch.from_numpy(idx), torch.from_numpy(np.concatenate(hb)), torch.from_numpy(np.concatenate(hi)),
                  torch.from_numpy(ex.target[idx]))
    return ev


@dataclass
class BaselineJob:
    model: str
    dataset: str
    split: str
    n_trials: int = 30
    tune_val_max: int = 50_000
    """subsample of E_val used for tuning (only ML-1M temporal has more val examples)"""
    seeds: tuple[int, ...] = (0, 1, 2)
    entity: str | None = None
    """W&B entity; None = $WANDB_ENTITY or the default entity of your API key"""
    project: str = "RecSys"
    wandb_mode: str = "online"
    extra: dict = field(default_factory=dict)

    @property
    def run_prefix(self) -> str:
        return f"{self.dataset}-{self.split}-bl-{self.model}"


def run_baseline(job: BaselineJob) -> list[dict]:
    data = load_split(job.dataset, job.split)
    cls = REGISTRY[job.model]
    val = data.val
    if len(val) > job.tune_val_max:
        rng = np.random.default_rng(0)
        val = val.subset(np.sort(rng.choice(len(val), job.tune_val_max, replace=False)))

    def objective(trial: optuna.Trial) -> float:
        params = {**fixed_params(job.model), **search_space(job.model, trial)}
        m = cls(**params).fit(data, seed=0)
        r = evaluate(m, data, val, full=False).ranks
        return float(np.mean(ndcg_from_ranks(r, 10)))

    t0 = time.time()
    tunable = job.model not in ("pop", "markov", "ials-default")
    if tunable:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=job.n_trials)
        best = {**fixed_params(job.model), **study.best_params}
        best_val = study.best_value
    else:
        best, best_val = fixed_params(job.model), None
    tune_s = time.time() - t0

    seeds = job.seeds if cls.stochastic else (0,)
    results = []
    for seed in seeds:
        run_id = f"{job.run_prefix}-s{seed}"
        out = run_dir(run_id)
        out.mkdir(parents=True, exist_ok=True)
        t1 = time.time()
        m = cls(**best).fit(data, seed=seed)
        fit_s = time.time() - t1
        vr = evaluate(m, data, data.val, full=False).ranks
        ev = evaluate(m, data, data.test, full=True)
        metrics, curves = ev.compute("test/")
        info = {"tune_seconds": tune_s, "fit_seconds": fit_s, "best_val_ndcg@10_tuning": best_val,
                "val_ndcg@10_full": float(np.mean(ndcg_from_ranks(vr, 10))), "n_trials": job.n_trials if tunable else 0}
        cfg = {"name": f"bl-{job.model}", "model": job.model, "params": best, "seed": seed,
               "data": {"dataset": job.dataset, "split": job.split}}
        result = {"run_id": run_id, "config": cfg, "data_meta": data.meta, "info": info, "metrics": metrics, "curves": curves}
        np.savez_compressed(out / "test_ranks.npz", user=data.test.user.astype(np.int32),
                            target=data.test.target.astype(np.int32), rank=ev.ranks.astype(np.float32))
        (out / "results.json").write_text(json.dumps(result, indent=1, default=float))
        if job.wandb_mode != "disabled":
            import wandb

            run = wandb.init(project=job.project, entity=job.entity, name=run_id, id=run_id.replace(".", "_"),
                             group=f"{job.dataset}/{job.split}/bl-{job.model}", tags=["baseline"], config=cfg,
                             mode=job.wandb_mode, resume="allow", reinit=True, dir=str(out))
            run.summary.update({**metrics, **{f"info/{k}": v for k, v in info.items()}})
            run.finish()
        print(f"[baseline] {run_id}: ndcg@10={metrics['test/ndcg@10']:.4f} params={best}")
        results.append(result)
    return results
