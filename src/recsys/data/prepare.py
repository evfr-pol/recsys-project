"""Raw files -> processed/<dataset>/{interactions,items,users}.parquet + stats.json.

Conventions (identical for every dataset):
- explicit ratings are treated as implicit positives; the rating is kept only for analysis;
- filtering follows the SASRec preprocessing script: count users and items once on the raw data,
  keep an interaction iff user count >= 5 and item count >= 5 (single pass, not iterative k-core);
- Beauty is the official 5-core file, so the filter is a no-op there;
- order: STABLE sort by (user, timestamp); ties keep the original file order (column `row`);
- ids: items 1..N (0 is reserved for padding), users 0..U-1, both in order of first appearance.
"""

from __future__ import annotations

import ast
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.paths import processed_dir, raw_dir

# Published statistics to compare against (users, items, interactions).
REFERENCE_STATS = {
    "ml1m": {"users": 6040, "items": 3416, "events": 999_611, "source": "SASRec/BERT4Rec ML-1M"},
    "ml1m_bert4rec": {"users": 6040, "items": 3416, "events": 999_611, "source": "BERT4Rec ml-1m.txt"},
    "beauty": {"users": 22_363, "items": 12_101, "events": 198_502, "source": "Amazon 2014 Beauty 5-core"},
}


# ----------------------------------------------------------------------------------------------
# Parsers: each returns a DataFrame with columns raw_user, raw_item, ts (int64 seconds), rating
# (float32, NaN if absent) in FILE ORDER, plus a dict raw_item -> list[str] of attributes.
# ----------------------------------------------------------------------------------------------


def _parse_ml1m(folder: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    with zipfile.ZipFile(folder / "ml-1m.zip") as z:
        with z.open("ml-1m/ratings.dat") as f:
            df = pd.read_csv(f, sep="::", engine="python", header=None, names=["raw_user", "raw_item", "rating", "ts"], encoding="latin-1")
        with z.open("ml-1m/movies.dat") as f:
            movies = pd.read_csv(f, sep="::", engine="python", header=None, names=["raw_item", "title", "genres"], encoding="latin-1")
    df["raw_user"] = df["raw_user"].astype(str)
    df["raw_item"] = df["raw_item"].astype(str)
    df["ts"] = df["ts"].astype(np.int64)
    df["rating"] = df["rating"].astype(np.float32)
    attrs = {str(r.raw_item): r.genres.split("|") for r in movies.itertuples()}
    return df[["raw_user", "raw_item", "ts", "rating"]], attrs


def _parse_ml1m_bert4rec(folder: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    df = pd.read_csv(folder / "bert4rec_ml-1m.txt", sep=" ", header=None, names=["raw_user", "raw_item"], dtype=str)
    # No timestamps in this file: the row order IS the sequence order (synthetic ts = row index,
    # exactly what aprec does). No genres (ids are re-mapped and the mapping is not published).
    df["ts"] = np.arange(len(df), dtype=np.int64)
    df["rating"] = np.float32(np.nan)
    return df, {}


def _loads(line: bytes):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return ast.literal_eval(line.decode("utf-8"))


def _parse_beauty(folder: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    rows = []
    with gzip.open(folder / "reviews_Beauty_5.json.gz", "rb") as f:
        for line in f:
            d = _loads(line)
            rows.append((d["reviewerID"], d["asin"], int(d["unixReviewTime"]), float(d.get("overall", np.nan))))
    df = pd.DataFrame(rows, columns=["raw_user", "raw_item", "ts", "rating"])
    df["rating"] = df["rating"].astype(np.float32)
    wanted = set(df["raw_item"])
    attrs: dict[str, list[str]] = {}
    with gzip.open(folder / "meta_Beauty.json.gz", "rb") as f:
        for line in f:
            d = _loads(line)
            if d.get("asin") not in wanted:
                continue
            cats = {c for path in d.get("categories", []) for c in path if c != "Beauty"}
            attrs[d["asin"]] = sorted(cats)
    return df, attrs


PARSERS = {
    "ml1m": _parse_ml1m,
    "ml1m_bert4rec": _parse_ml1m_bert4rec,
    "beauty": _parse_beauty,
}


# ----------------------------------------------------------------------------------------------


def filter_and_index(df: pd.DataFrame, min_user: int = 5, min_item: int = 5) -> pd.DataFrame:
    """SASRec-style single-pass filter, stable (user, ts) sort, dense re-indexing."""
    df = df.reset_index(drop=True)
    df["row"] = np.arange(len(df), dtype=np.int64)
    uc = df["raw_user"].map(df["raw_user"].value_counts())
    ic = df["raw_item"].map(df["raw_item"].value_counts())
    df = df[(uc >= min_user) & (ic >= min_item)].copy()
    # ids in order of first appearance in the file
    df["user"] = pd.factorize(df["raw_user"])[0].astype(np.int32)
    df["item"] = (pd.factorize(df["raw_item"])[0] + 1).astype(np.int32)
    order = np.lexsort((df["row"].to_numpy(), df["ts"].to_numpy(), df["user"].to_numpy()))  # stable by construction
    return df.iloc[order].reset_index(drop=True)


def compute_stats(df: pd.DataFrame, name: str) -> dict:
    users, items, events = int(df["user"].nunique()), int(df["item"].nunique()), len(df)
    lens = df.groupby("user").size()
    same_prev = (df["user"].to_numpy()[1:] == df["user"].to_numpy()[:-1]) & (df["ts"].to_numpy()[1:] == df["ts"].to_numpy()[:-1])
    is_last = np.r_[df["user"].to_numpy()[1:] != df["user"].to_numpy()[:-1], True]
    # users whose last event (LOO test target) shares its timestamp with the previous event
    last_tied = int((same_prev & is_last[1:]).sum())
    stats = {
        "dataset": name,
        "users": users,
        "items": items,
        "events": events,
        "density": events / (users * items),
        "seq_len_mean": float(lens.mean()),
        "seq_len_median": float(lens.median()),
        "seq_len_max": int(lens.max()),
        "frac_events_tied_with_prev": float(same_prev.mean()) if len(same_prev) else 0.0,
        "frac_users_last_event_tied": last_tied / users,
        "has_rating": bool(df["rating"].notna().any()),
        "ts_min": int(df["ts"].min()),
        "ts_max": int(df["ts"].max()),
    }
    ref = REFERENCE_STATS.get(name)
    if ref:
        stats["reference"] = ref
        stats["diff_vs_reference_pct"] = {
            k: 100.0 * (stats[k] - ref[k]) / ref[k] for k in ("users", "items", "events")
        }
    return stats


def prepare(dataset: str) -> dict:
    src = raw_dir() / dataset
    if not src.exists():
        raise FileNotFoundError(f"{src} not found: run `recsys data-download --datasets {dataset}` first")
    print(f"[prepare] parsing {dataset}")
    raw, attrs = PARSERS[dataset](src)
    min_k = 0 if dataset == "ml1m_bert4rec" else 5  # BERT4Rec file is already filtered
    df = filter_and_index(raw, min_user=min_k, min_item=min_k)

    out = processed_dir() / dataset
    out.mkdir(parents=True, exist_ok=True)
    df[["user", "item", "ts", "rating", "row"]].to_parquet(out / "interactions.parquet", index=False)
    items = df.drop_duplicates("item")[["item", "raw_item"]].sort_values("item")
    items["attrs"] = items["raw_item"].map(lambda x: attrs.get(x, []))
    items.rename(columns={"raw_item": "raw_id"}).to_parquet(out / "items.parquet", index=False)
    users = df.drop_duplicates("user")[["user", "raw_user"]].sort_values("user").rename(columns={"raw_user": "raw_id"})
    users.to_parquet(out / "users.parquet", index=False)

    stats = compute_stats(df, dataset)
    stats["items_with_attrs"] = float((items["attrs"].map(len) > 0).mean())
    sums = src / "SHA256SUMS.json"
    if sums.exists():
        stats["raw_sha256"] = json.loads(sums.read_text())
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "raw_sha256"}, indent=2))
    return stats
