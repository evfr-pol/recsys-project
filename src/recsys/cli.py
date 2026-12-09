"""Command line interface (tyro). Run `uv run recsys --help`."""

from __future__ import annotations

import json
from typing import Literal

import tyro

from recsys.config import TrainConfig

DatasetName = Literal["ml1m", "beauty", "ml1m_bert4rec", "all"]


def _expand(datasets: tuple[str, ...]) -> list[str]:
    from recsys.data.download import ALL_DATASETS

    return list(ALL_DATASETS) if (not datasets or "all" in datasets) else list(datasets)


def data_download(datasets: tuple[DatasetName, ...] = ("all",), force: bool = False) -> None:
    """Download raw files into $RECSYS_DATA/raw."""
    from recsys.data.download import download

    for d in _expand(datasets):
        download(d, force=force)


def data_prepare(datasets: tuple[DatasetName, ...] = ("all",)) -> None:
    """Parse + filter + index raw data into $RECSYS_DATA/processed and print stats."""
    from recsys.data.prepare import prepare

    for d in _expand(datasets):
        prepare(d)


def data_pack(datasets: tuple[DatasetName, ...] = ("all",)) -> None:
    """Pack processed data into $RECSYS_DATA/recsys-data-v1.tar.zst."""
    from recsys.data.pack import pack

    pack(None if (not datasets or "all" in datasets) else list(datasets))


def data_fetch(url: str, sha256: str = "", force: bool = False) -> None:
    """Download + verify + unpack the processed archive (Drive link, URL or local path)."""
    from recsys.data.pack import fetch

    fetch(url, sha256 or None, force=force)


def data_stats(dataset: Literal["ml1m", "beauty", "ml1m_bert4rec"] = "ml1m") -> None:
    """Print split statistics (LOO and temporal) of a processed dataset."""
    from recsys.data.splits import load_split

    for sp in ("loo", "temporal"):
        if dataset == "ml1m_bert4rec" and sp == "temporal":
            continue
        print(json.dumps(load_split(dataset, sp).meta, indent=1))


def train(run_id: str, wandb_mode: Literal["online", "offline", "disabled"] | None = None, max_epochs: int | None = None,
          limit_train_batches: float | None = None, limit_eval_examples: int | None = None, num_workers: int | None = None) -> None:
    """Train + test one run of the grid by its run id (see `recsys grid`)."""
    from recsys.experiments import grid
    from recsys.train import train as _train

    cfg = grid()[run_id]
    if wandb_mode:
        cfg.log.mode = wandb_mode
    if max_epochs is not None:
        cfg.optim.max_epochs = max_epochs
    if limit_train_batches is not None:
        cfg.optim.limit_train_batches = limit_train_batches
    if limit_eval_examples is not None:
        cfg.optim.limit_eval_examples = limit_eval_examples
    if num_workers is not None:
        cfg.data.num_workers = num_workers
    _train(cfg)


def train_custom(cfg: TrainConfig) -> None:
    """Train + test an arbitrary configuration (all fields exposed)."""
    from recsys.train import train as _train

    _train(cfg)


def grid_list(group: Literal["", "main", "ablation", "sanity", "tune"] = "", pattern: str = "",
              verbose: bool = False) -> None:
    """List run ids of the experiment grid, optionally filtered by group and a glob pattern."""
    from fnmatch import fnmatch

    from recsys.experiments import grid, group_of

    runs = [r for r in grid().values() if (not group or group_of(r) == group) and (not pattern or fnmatch(r.run_id, pattern))]
    counts: dict[str, int] = {}
    for r in runs:
        g = group_of(r)
        counts[g] = counts.get(g, 0) + 1
        print(r.run_id if not verbose else json.dumps({"run_id": r.run_id, "loss": r.to_dict()["loss"], "batch": r.optim.batch_size}))
    print(f"# {len(runs)} runs: {counts}")


def train_grid(group: Literal["", "main", "ablation", "sanity", "tune"] = "", pattern: str = "", skip_done: bool = True,
               wandb_mode: Literal["online", "offline", "disabled"] | None = None) -> None:
    """Train runs of the grid one after another (filtered like `grid`); finished runs are skipped."""
    from fnmatch import fnmatch

    from recsys.experiments import grid, group_of
    from recsys.train import is_done
    from recsys.train import train as _train

    runs = [r for r in grid().values() if (not group or group_of(r) == group) and (not pattern or fnmatch(r.run_id, pattern))]
    for i, cfg in enumerate(runs, 1):
        if skip_done and is_done(cfg):
            print(f"[{i}/{len(runs)}] {cfg.run_id}: done, skipped")
            continue
        if wandb_mode:
            cfg.log.mode = wandb_mode
        print(f"[{i}/{len(runs)}] {cfg.run_id}")
        _train(cfg)


def baseline(model: str, dataset: Literal["ml1m", "beauty"], split: Literal["loo", "temporal"], n_trials: int = 30,
             wandb_mode: Literal["online", "offline", "disabled"] = "online", entity: str | None = None,
             project: str = "RecSys") -> None:
    """Tune a baseline with Optuna on val NDCG@10, then evaluate on test (CPU)."""
    from recsys.baselines.run import BaselineJob, run_baseline

    run_baseline(BaselineJob(model=model, dataset=dataset, split=split, n_trials=n_trials, wandb_mode=wandb_mode,
                             entity=entity, project=project))


def aggregate(entity: str | None = None, project: str = "RecSys", local_dir: str = "", out: str = "results") -> None:
    """Collect finished runs (W&B or a local outputs dir) into mean ± std tables."""
    from recsys.aggregate import aggregate as _agg

    _agg(entity=entity, project=project, local_dir=local_dir or None, out=out)


def main() -> None:
    tyro.extras.subcommand_cli_from_dict(
        {
            "data-download": data_download,
            "data-prepare": data_prepare,
            "data-pack": data_pack,
            "data-fetch": data_fetch,
            "data-stats": data_stats,
            "train": train,
            "train-custom": train_custom,
            "train-grid": train_grid,
            "grid": grid_list,
            "baseline": baseline,
            "aggregate": aggregate,
        }
    )


if __name__ == "__main__":
    main()
