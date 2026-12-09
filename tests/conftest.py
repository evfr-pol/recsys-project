import json

import numpy as np
import pandas as pd
import pytest


def make_synthetic(root, name="ml1m", n_users=120, n_items=60, seed=0):
    """Small dataset in processed format with timestamps, ratings and attributes."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        L = int(rng.integers(5, 40))
        start = int(rng.integers(0, 300)) * 86400
        days = np.sort(rng.integers(0, 400, size=L)) * 86400 + start
        pop = np.arange(1, n_items + 1) ** -0.8
        items = rng.choice(np.arange(1, n_items + 1), size=L, p=pop / pop.sum())
        for t, i in zip(days, items):
            rows.append((u, int(i), int(t), float(rng.integers(1, 6))))
    df = pd.DataFrame(rows, columns=["user", "item", "ts", "rating"])
    df["row"] = np.arange(len(df))
    df["rating"] = df["rating"].astype(np.float32)
    df = df.iloc[np.lexsort((df.row, df.ts, df.user))].reset_index(drop=True)
    d = root / "processed" / name
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "interactions.parquet", index=False)
    genres = ["a", "b", "c", "d", "e"]
    items = pd.DataFrame({"item": np.arange(1, n_items + 1), "raw_id": [str(i) for i in range(1, n_items + 1)],
                          "attrs": [list(rng.choice(genres, size=2, replace=False)) for _ in range(n_items)]})
    items.to_parquet(d / "items.parquet", index=False)
    (d / "stats.json").write_text(json.dumps({"dataset": name}))
    return df


@pytest.fixture
def synth_root(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("RECSYS_OUT", str(tmp_path / "out"))
    make_synthetic(tmp_path / "data")
    from recsys.data.splits import load_split

    load_split.cache_clear()
    return tmp_path
