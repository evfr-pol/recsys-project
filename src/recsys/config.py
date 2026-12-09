"""Run configuration (tyro dataclasses). One TrainConfig fully defines one neural run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Literal

from recsys.losses import LossConfig

Dataset = Literal["ml1m", "beauty", "ml1m_bert4rec"]
Split = Literal["loo", "temporal"]


@dataclass
class DataConfig:
    dataset: Dataset = "ml1m"
    split: Split = "loo"
    temporal_frac: float | None = None
    """share of the newest events in test (same share before it in val); default per dataset"""
    max_len: int = 200
    num_workers: int = -1
    """DataLoader workers; -1 = auto (available CPUs - 1, at most 8)"""


KEY_FIELDS = ("name", "run_id", "seed", "data", "model", "loss", "optim")


def config_key(config: dict) -> str:
    """Hash of the fields that affect training; works on TrainConfig.to_dict() and on a W&B run config."""
    def norm(x):  # W&B may hand back 22.0 as 22 and tuples as lists
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return float(x)
        return x

    d = norm({k: config.get(k) for k in KEY_FIELDS})
    if isinstance(d.get("data"), dict):
        d["data"].pop("num_workers", None)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


@dataclass
class ModelConfig:
    dim: int = 128
    blocks: int = 2
    heads: int = 1
    dropout: float = 0.5
    tie_embeddings: bool = False
    """gSASRec-pytorch default: separate output embeddings"""
    init_std: float = 0.02
    """truncated-normal std for embeddings; 0 = torch default N(0,1) as in gSASRec-pytorch (much slower start)"""


@dataclass
class OptimConfig:
    lr: float = 1e-3
    batch_size: int = 128
    eval_batch_size: int = 512
    max_epochs: int = 500
    patience: int = 20
    """early stopping patience in FULL epochs"""
    min_delta: float = 1e-4
    min_sequences: int = 1_280_000
    """warm-up: early stopping cannot stop before this many sequences (10k steps at batch 128), so that
    gBCE gets past its initial plateau"""
    max_hours: float = 22.0
    """wall-clock cap for training; test always runs afterwards"""
    precision: str = "auto"
    """auto = bf16-mixed on GPU, 32-true on CPU"""
    limit_train_batches: float = 1.0
    """for smoke tests only"""
    limit_eval_examples: int = 0
    """>0: evaluate on the first n examples only (smoke tests)"""


@dataclass
class LogConfig:
    entity: str | None = None
    """W&B entity; None = $WANDB_ENTITY or the default entity of your API key"""
    project: str = "RecSys"
    mode: Literal["online", "offline", "disabled"] = "online"
    group: str = ""
    tags: tuple[str, ...] = ()
    save_val_per_user: bool = False
    """store per-epoch per-user val NDCG@10 (+ per-epoch test NDCG@10) for ablation C"""
    progress_bar: bool = False


@dataclass
class TrainConfig:
    name: str = "custom"
    """config name inside the grid, e.g. gsasrec, inbatch-improved"""
    run_id: str = ""
    """unique id; defaults to <dataset>-<split>-<name>-s<seed>"""
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    log: LogConfig = field(default_factory=LogConfig)

    def __post_init__(self):
        if not self.run_id:
            self.run_id = f"{self.data.dataset}-{self.data.split}-{self.name}-s{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        return config_key(self.to_dict())
