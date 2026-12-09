"""Download raw datasets.

Every file has a list of mirrors; the first one that works is used. Downloads are resumable
(HTTP Range) and the sha256 of every raw file is written to raw/SHA256SUMS so that the
processed archive can be traced back to exact inputs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

from recsys.paths import raw_dir


@dataclass(frozen=True)
class RawFile:
    name: str
    mirrors: tuple[str, ...]


SOURCES: dict[str, tuple[RawFile, ...]] = {
    "ml1m": (
        RawFile("ml-1m.zip", ("https://files.grouplens.org/datasets/movielens/ml-1m.zip",)),
    ),
    # Exact file used by BERT4Rec / gSASRec (no timestamps, already filtered and ordered).
    "ml1m_bert4rec": (
        RawFile(
            "bert4rec_ml-1m.txt",
            ("https://raw.githubusercontent.com/FeiSun/BERT4Rec/master/data/ml-1m.txt",),
        ),
    ),
    # Amazon 2014 (McAuley et al.), standard 5-core Beauty + item metadata (categories for ILD).
    "beauty": (
        RawFile(
            "reviews_Beauty_5.json.gz",
            (
                "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz",
                "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz",
                "https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/reviews_Beauty_5.json.gz",
                "https://jmcauley.ucsd.edu/data/amazon/categoryFiles/reviews_Beauty_5.json.gz",
            ),
        ),
        RawFile(
            "meta_Beauty.json.gz",
            (
                "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz",
                "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz",
                "https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/meta_Beauty.json.gz",
                "https://jmcauley.ucsd.edu/data/amazon/categoryFiles/meta_Beauty.json.gz",
            ),
        ),
    ),
}

ALL_DATASETS = tuple(SOURCES)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dst: Path, timeout: float = 60.0) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    pos = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={pos}-"} if pos else {}
    with requests.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as r:
        if r.status_code == 416:  # already complete
            tmp.rename(dst)
            return
        r.raise_for_status()
        if pos and r.status_code != 206:  # server ignored Range: restart
            pos = 0
        total = int(r.headers.get("Content-Length", 0)) + pos
        mode = "ab" if pos else "wb"
        with open(tmp, mode) as f, tqdm(total=total or None, initial=pos, unit="B", unit_scale=True, desc=dst.name) as bar:
            for block in r.iter_content(chunk_size=1 << 20):
                f.write(block)
                bar.update(len(block))
    tmp.rename(dst)


def download(dataset: str, force: bool = False) -> list[Path]:
    """Download all raw files of one dataset into raw/<dataset>/. Returns local paths."""
    if dataset not in SOURCES:
        raise KeyError(f"unknown dataset {dataset!r}; known: {ALL_DATASETS}")
    out = raw_dir() / dataset
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for rf in SOURCES[dataset]:
        dst = out / rf.name
        if dst.exists() and not force:
            print(f"[download] {dst} exists, skipping")
            paths.append(dst)
            continue
        errors = []
        for url in rf.mirrors:
            try:
                print(f"[download] {url}")
                _download(url, dst)
                break
            except Exception as e:  # try next mirror
                errors.append(f"{url}: {e}")
        else:
            raise RuntimeError(
                f"could not download {rf.name}. Tried:\n  " + "\n  ".join(errors)
                + f"\nDownload it manually and put it at {dst}"
            )
        paths.append(dst)
    _write_sums(out)
    return paths


def _write_sums(folder: Path) -> None:
    sums = {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "SHA256SUMS.json"}
    (folder / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2))
