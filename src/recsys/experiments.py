"""The experiment grid: every run of the project (`recsys grid` lists it)."""

from __future__ import annotations

import copy
from dataclasses import replace

from recsys.config import DataConfig, LogConfig, OptimConfig, TrainConfig
from recsys.losses import LossConfig

SEEDS = (0, 1, 2)
H4_BEST = "shift"  # H4 variant for all setups except ML-1M LOO, picked there on val (iw ≈ shift)
BEAUTY_T = 0.5  # best val NDCG@10 in group `tune` (t = 0.5 / 0.75 / 0.9: 0.0613 / 0.0610 / 0.0610)
ML1M_T = 0.75  # paper's t for ML-1M
MAX_EPOCHS = 500
PATIENCE = 20  # early stopping patience in full epochs
# gBCE with in-batch negatives on ML-1M has flat stretches longer than 20 epochs
LONG_PATIENCE, LONG_MAX_EPOCHS = 100, 1000


def long_patience(name: str, dataset: str) -> bool:
    return dataset == "ml1m" and name.startswith("gbce-inbatch")


K = 256


def loss_for(name: str, dataset: str) -> tuple[LossConfig, dict]:
    """Config name -> (loss config, optim overrides)."""
    t = BEAUTY_T if dataset == "beauty" else ML1M_T
    L = LossConfig
    table: dict[str, LossConfig] = {
        "sasrec": L("bce", k=1, t=0.0),
        "gsasrec": L("bce", k=K, t=t),
        "softmax": L("softmax"),
        "ssm": L("ssm", k=K, sampler="uniform"),
        "inbatch-none": L("ssm", k=K, sampler="inbatch", correction="none"),
        "inbatch-logq": L("ssm", k=K, sampler="inbatch", correction="logq"),
        "inbatch-improved": L("ssm", k=K, sampler="inbatch", correction="improved"),
        "pop-none": L("ssm", k=K, sampler="popularity", correction="none"),
        "pop-logq": L("ssm", k=K, sampler="popularity", correction="logq"),
        "pop-improved": L("ssm", k=K, sampler="popularity", correction="improved"),
        "mns-improved": L("ssm", k=K, sampler="mixed", correction="improved"),
        "gbce-inbatch": L("bce", k=K, t=t, sampler="inbatch"),
        "gbce-inbatch-iw": L("bce", k=K, t=t, sampler="inbatch", bce_fix="iw"),
        "gbce-inbatch-shift": L("bce", k=K, t=t, sampler="inbatch", bce_fix="shift"),
        # ablation A (decomposition of the gSASRec gain), ML-1M LOO
        "abl-a-k256-t0": L("bce", k=256, t=0.0),
        "abl-a-k1-t0.75": L("bce", k=1, t=0.75),
        "abl-a-k256-t1": L("bce", k=256, t=1.0),
        # ablation B (alternatives to beta)
        "abl-b-focal-sym-k1": L("bce", k=1, gamma_pos=2.0, gamma_neg=2.0),
        "abl-b-focal-pos-k1": L("bce", k=1, gamma_pos=2.0),
        "abl-b-focal-sym-k256": L("bce", k=256, gamma_pos=2.0, gamma_neg=2.0),
        "abl-b-focal-pos-k256": L("bce", k=256, gamma_pos=2.0),
        "abl-b-wbce-k1": L("bce", k=1, neg_weight="inv_alpha"),
        "abl-b-wbce-k256": L("bce", k=256, neg_weight="inv_alpha"),
        # ablation C (implementation detail)
        "abl-c-nomask": L("bce", k=K, t=t, mask_accidental_hits=False),
        # H3: batch size for in-batch corrections
        "h3-inbatch-logq-b32": L("ssm", k=K, sampler="inbatch", correction="logq"),
        "h3-inbatch-logq-b512": L("ssm", k=K, sampler="inbatch", correction="logq"),
        "h3-inbatch-improved-b32": L("ssm", k=K, sampler="inbatch", correction="improved"),
        "h3-inbatch-improved-b512": L("ssm", k=K, sampler="inbatch", correction="improved"),
    }
    for tt in (0.5, 0.75, 0.9):
        table[f"tune-gsasrec-t{tt}"] = L("bce", k=K, t=tt)
    if name not in table:
        raise KeyError(name)
    optim = {}
    if name.endswith("-b32"):
        optim["batch_size"] = 32
    if name.endswith("-b512"):
        optim["batch_size"] = 512
    return copy.deepcopy(table[name]), optim


TAGS = {
    "inbatch": "H1", "pop-": "H1", "mns": "H3", "improved": "H3", "gbce-inbatch": "H4", "abl-a": "ablation-A",
    "abl-b": "ablation-B", "abl-c": "ablation-C", "h3-": "H3", "tune-": "tune",
}

MAIN = ["sasrec", "gsasrec", "softmax", "ssm", "inbatch-none", "inbatch-logq", "inbatch-improved",
        "pop-none", "pop-logq", "pop-improved", "mns-improved", "gbce-inbatch"]
ABLATIONS = ["abl-a-k256-t0", "abl-a-k1-t0.75", "abl-a-k256-t1",
             "abl-b-focal-sym-k1", "abl-b-focal-pos-k1", "abl-b-focal-sym-k256", "abl-b-focal-pos-k256",
             "abl-b-wbce-k1", "abl-b-wbce-k256", "abl-c-nomask",
             "h3-inbatch-logq-b32", "h3-inbatch-logq-b512", "h3-inbatch-improved-b32", "h3-inbatch-improved-b512"]


def make(name: str, dataset: str, split: str, seed: int, group: str) -> TrainConfig:
    loss, optim_over = loss_for(name, dataset)
    if long_patience(name, dataset):
        optim_over = {**optim_over, "patience": LONG_PATIENCE, "max_epochs": LONG_MAX_EPOCHS}
    tags = sorted({tag for key, tag in TAGS.items() if key in name} | {group})
    per_user = dataset == "ml1m" and split == "loo"
    cfg = TrainConfig(
        name=name, seed=seed,
        data=DataConfig(dataset=dataset, split=split),
        loss=loss,
        optim=replace(OptimConfig(max_epochs=MAX_EPOCHS, patience=PATIENCE), **optim_over),
        log=LogConfig(tags=tuple(tags), save_val_per_user=per_user),
    )
    cfg.log.group = f"{dataset}/{split}/{name}"
    return cfg


def grid() -> dict[str, TrainConfig]:
    """All runs: run_id -> config, with a `group` attribute stored in cfg.log.tags."""
    runs: list[tuple[str, TrainConfig]] = []

    def add(group, names, dataset, split, seeds=SEEDS):
        for n in names:
            for s in seeds:
                runs.append((group, make(n, dataset, split, s, group)))

    for ds in ("ml1m", "beauty"):
        for sp in ("loo", "temporal"):
            h4 = ["gbce-inbatch-iw", "gbce-inbatch-shift"] if (ds, sp) == ("ml1m", "loo") else [f"gbce-inbatch-{H4_BEST}"]
            add("main", MAIN + h4, ds, sp)
    add("ablation", ABLATIONS, "ml1m", "loo")
    add("sanity", ["sasrec", "gsasrec"], "ml1m_bert4rec", "loo")
    add("tune", ["tune-gsasrec-t0.5", "tune-gsasrec-t0.75", "tune-gsasrec-t0.9"], "beauty", "loo", seeds=(0,))
    out = {}
    for group, cfg in runs:
        assert cfg.run_id not in out, cfg.run_id
        out[cfg.run_id] = cfg
    return out


def group_of(cfg: TrainConfig) -> str:
    for g in ("main", "ablation", "sanity", "tune"):
        if g in cfg.log.tags:
            return g
    return "custom"
