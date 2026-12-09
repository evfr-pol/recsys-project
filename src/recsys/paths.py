"""Filesystem layout. Everything is relative to two roots that can be overridden by env vars.

RECSYS_DATA  : data root (raw/ and processed/ live here). Default: ./data
RECSYS_OUT   : outputs root (checkpoints, per-run results). Default: ./outputs
"""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("RECSYS_DATA", "data")).resolve()


def raw_dir() -> Path:
    return data_root() / "raw"


def processed_dir() -> Path:
    return data_root() / "processed"


def out_root() -> Path:
    return Path(os.environ.get("RECSYS_OUT", "outputs")).resolve()


def run_dir(run_id: str) -> Path:
    return out_root() / "runs" / run_id
