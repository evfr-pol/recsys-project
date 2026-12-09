"""Train + test one neural run (`recsys train <run_id>`)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import timedelta
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint

from recsys.config import TrainConfig, config_key
from recsys.data.datamodule import SeqDataModule
from recsys.data.pack import fetch, is_ready
from recsys.data.splits import load_split
from recsys.module import SeqRecModule
from recsys.paths import run_dir


def wandb_id(cfg: TrainConfig) -> str:
    """W&B run id = run id + config hash, so a run with a changed configuration never appends to an old one."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", cfg.run_id)[:100] + "-" + cfg.fingerprint()


def ensure_data(dataset: str) -> None:
    if is_ready(dataset):
        return
    url = os.environ.get("RECSYS_DATA_URL")
    if not url:
        raise FileNotFoundError(
            f"processed data for {dataset} not found and RECSYS_DATA_URL is not set; "
            "run `recsys data-download` + `recsys data-prepare`, or `recsys data-fetch --url ...`"
        )
    fetch(url, os.environ.get("RECSYS_DATA_SHA256") or None)


class WarmupEarlyStopping(EarlyStopping):
    """EarlyStopping that cannot stop before `min_steps` optimizer steps (Trainer's min_steps keeps
    a stale stop flag and cuts the run at exactly min_steps)."""

    def __init__(self, *args, min_steps: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_steps = min_steps

    def _run_early_stopping_check(self, trainer) -> None:
        before = trainer.should_stop
        super()._run_early_stopping_check(trainer)
        if trainer.global_step < self.min_steps:
            trainer.should_stop = before
            self.stopped_epoch = 0


def results_path(run_id: str) -> Path:
    return run_dir(run_id) / "results.json"


def is_done(cfg: TrainConfig) -> bool:
    """results.json of this exact configuration exists."""
    p = results_path(cfg.run_id)
    try:
        return config_key(json.loads(p.read_text())["config"]) == cfg.fingerprint()
    except Exception:
        return False


def train(cfg: TrainConfig) -> dict:
    """Train with early stopping (resumes from last.ckpt if the run was interrupted), then test the best
    checkpoint. Writes outputs/runs/<run_id>/{results.json, test_ranks.npz, ckpt/, val_per_user.npz}."""
    out = run_dir(cfg.run_id)
    key_file = out / "CONFIG_KEY"
    if key_file.exists() and key_file.read_text().strip() != cfg.fingerprint():
        raise RuntimeError(f"{out} holds a run with a different configuration; delete it to retrain")
    out.mkdir(parents=True, exist_ok=True)
    key_file.write_text(cfg.fingerprint())
    L.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    ensure_data(cfg.data.dataset)
    data = load_split(cfg.data.dataset, cfg.data.split, cfg.data.temporal_frac)
    print(f"[train] {cfg.run_id}: {json.dumps(data.meta)}")

    dm = SeqDataModule(data, cfg.data.max_len, cfg.optim.batch_size, cfg.optim.eval_batch_size,
                       cfg.data.num_workers, cfg.seed, cfg.optim.limit_eval_examples, cfg.log.save_val_per_user)
    module = SeqRecModule(cfg, data)

    logger = False
    if cfg.log.mode != "disabled":
        from lightning.pytorch.loggers import WandbLogger

        logger = WandbLogger(
            project=cfg.log.project, entity=cfg.log.entity, name=cfg.run_id, id=wandb_id(cfg),
            group=cfg.log.group or f"{cfg.data.dataset}/{cfg.data.split}/{cfg.name}",
            tags=list(cfg.log.tags), mode=cfg.log.mode, resume="allow", save_dir=str(out),
            config={**cfg.to_dict(), "fingerprint": cfg.fingerprint(), "data_meta": data.meta},
        )

    # warm-up: early stopping cannot end training before min_sequences (max_epochs still caps it)
    min_steps = math.ceil(cfg.optim.min_sequences / cfg.optim.batch_size) if cfg.optim.min_sequences > 0 else 0
    ckpt_dir = out / "ckpt"
    callbacks: list[Callback] = [
        WarmupEarlyStopping(monitor="val/ndcg@10", mode="max", patience=cfg.optim.patience, min_delta=cfg.optim.min_delta,
                            min_steps=min_steps),
        ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor="val/ndcg@10", mode="max", save_top_k=1, save_last=True),
    ]

    gpu = torch.cuda.is_available()
    precision = cfg.optim.precision if cfg.optim.precision != "auto" else ("bf16-mixed" if gpu else "32-true")
    trainer = L.Trainer(
        max_epochs=cfg.optim.max_epochs, max_time=timedelta(hours=cfg.optim.max_hours),
        accelerator="gpu" if gpu else "cpu", devices=1, precision=precision, logger=logger, callbacks=callbacks,
        num_sanity_val_steps=0, limit_train_batches=cfg.optim.limit_train_batches, log_every_n_steps=20,
        enable_progress_bar=cfg.log.progress_bar, enable_model_summary=False, default_root_dir=str(out),
    )
    last = ckpt_dir / "last.ckpt"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        trainer.fit(module, datamodule=dm, ckpt_path=str(last) if last.exists() else None)
        train_s = time.time() - t0
        peak_mem = torch.cuda.max_memory_allocated() / 2**30 if gpu else 0.0
        best = ckpt_dir / "best.ckpt"
        t1 = time.time()
        trainer.test(module, datamodule=dm, ckpt_path=str(best) if best.exists() else None, verbose=False)
        test_s = time.time() - t1
    except BaseException:
        if logger:  # close the W&B run (and its background process) before propagating
            import wandb

            wandb.finish(exit_code=1)
        raise
    metrics, curves, ranks = module.test_output

    info = {
        "train_seconds": train_s, "test_seconds": test_s, "epochs": trainer.current_epoch,
        "best_epoch": module.best_epoch, "best_val_ndcg@10": module.best_val, "peak_gpu_mem_gb": peak_mem,
        "stopped_by": ("early_stopping" if callbacks[0].wait_count >= callbacks[0].patience
                       else "max_epochs_or_time"),
        "global_steps": trainer.global_step,
    }
    ex = data.test
    if cfg.optim.limit_eval_examples > 0:
        ex = ex.subset(np.arange(min(cfg.optim.limit_eval_examples, len(ex))))
    np.savez_compressed(out / "test_ranks.npz", user=ex.user.astype(np.int32), target=ex.target.astype(np.int32),
                        rank=ranks.astype(np.float32))
    if cfg.log.save_val_per_user and module.val_per_user:
        np.savez_compressed(out / "val_per_user.npz", val_ndcg10=np.stack(module.val_per_user),
                            val_user=dm.data.val.user.astype(np.int32)[: module.val_per_user[0].shape[0]],
                            test_ndcg10_per_epoch=np.array(module.test_per_epoch))
    result = {"run_id": cfg.run_id, "config": cfg.to_dict(), "fingerprint": cfg.fingerprint(), "data_meta": data.meta,
              "info": info, "val_history": module.val_history, "metrics": metrics, "curves": curves}
    if logger:
        import wandb

        run = logger.experiment
        run.summary.update({**{k: v for k, v in metrics.items()}, **{f"info/{k}": v for k, v in info.items()}})
        num = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating, np.integer))}
        run.log({"test/metrics_table": wandb.Table(columns=["metric", "value"], data=[[k, v] for k, v in sorted(num.items())])})
        if "pbar_at_k" in curves:
            tbl = wandb.Table(columns=["K", "pbar", "precision"],
                              data=[[k + 1, p, q] for k, (p, q) in enumerate(zip(curves["pbar_at_k"], curves["prec_at_k"]))])
            run.log({"test/reliability": tbl})
        wandb.finish()
    results_path(cfg.run_id).write_text(json.dumps(result, indent=1, default=float))
    print(f"[train] done {cfg.run_id}: test ndcg@10={metrics.get('test/ndcg@10'):.4f} "
          f"hr@10={metrics.get('test/hr@10'):.4f} epochs={info['epochs']} best={info['best_epoch']}")
    return result
