"""Finished runs (W&B or local outputs) -> runs.csv, summary.csv (mean ± std over seeds), markdown tables.

A grid run counts only if its config matches the current grid (`config_key`); the latest one wins.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from recsys.config import config_key

KEY_METRICS = ["test/ndcg@10", "test/hr@10", "test/ndcg@20", "test/hr@20", "test/mrr", "test/coverage@10",
               "test/arp@10", "test/gini@10", "test/ild@10", "test/calib/ece", "test/calib/abs_S_minus_1"]


def _counts(config: dict) -> bool:
    """Baselines and custom runs always count; grid runs only with the grid's current configuration."""
    if "optim" not in config:
        return True
    from recsys.experiments import grid

    cfg = _GRID.setdefault("g", grid()).get(config.get("run_id", ""))
    return cfg is None or config_key(config) == cfg.fingerprint()


_GRID: dict = {}


def _rows_from_local(local_dir: str) -> list[dict]:
    rows = []
    for p in Path(local_dir).glob("runs/*/results.json"):
        r = json.loads(p.read_text())
        c = r["config"]
        if not _counts(c):
            continue
        rows.append({"run_id": r["run_id"], "name": c["name"], "dataset": c["data"]["dataset"], "split": c["data"]["split"],
                     "seed": c.get("seed", 0), **r["metrics"], **{f"info/{k}": v for k, v in r.get("info", {}).items()}})
    return rows


def _rows_from_wandb(entity: str | None, project: str) -> list[dict]:
    import wandb

    api = wandb.Api(timeout=120)
    path = f"{entity}/{project}" if entity else project
    latest: dict[str, tuple[str, dict]] = {}
    for run in api.runs(path, filters={"state": "finished"}, per_page=500):
        c = run.config
        if "data" not in c or "name" not in c or not _counts(c):
            continue
        s = {k: v for k, v in run.summary.items() if isinstance(v, (int, float))}
        row = {"run_id": run.name, "name": c["name"], "dataset": c["data"]["dataset"], "split": c["data"]["split"],
               "seed": c.get("seed", 0), **s}
        if run.name not in latest or run.created_at > latest[run.name][0]:
            latest[run.name] = (run.created_at, row)
    return [row for _, row in latest.values()]


def summarize(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    metrics = [m for m in metrics if m in df.columns]
    g = df.groupby(["dataset", "split", "name"])
    mean, std, n = g[metrics].mean(), g[metrics].std(ddof=1).fillna(0.0), g.size().rename("n_seeds")
    out = mean.add_suffix(":mean").join(std.add_suffix(":std")).join(n)
    return out.reset_index()


def markdown_table(summary: pd.DataFrame, dataset: str, split: str, metrics: list[str], ref: str = "gsasrec") -> str:
    sub = summary[(summary.dataset == dataset) & (summary.split == split)].set_index("name")
    metrics = [m for m in metrics if f"{m}:mean" in sub.columns]
    head = "| config | seeds | " + " | ".join(m.replace("test/", "") for m in metrics) + " |"
    lines = [head, "|" + "---|" * (len(metrics) + 2)]
    for name, row in sub.sort_values(f"{metrics[0]}:mean", ascending=False).iterrows():
        cells = []
        for m in metrics:
            mu, sd = row[f"{m}:mean"], row[f"{m}:std"]
            mark = ""
            if ref in sub.index and name != ref and m in ("test/ndcg@10", "test/hr@10"):
                r_mu, r_sd = sub.loc[ref, f"{m}:mean"], sub.loc[ref, f"{m}:std"]
                mark = " ≈" if abs(mu - r_mu) <= sd + r_sd else ""
            cells.append(f"{mu:.4f} ± {sd:.4f}{mark}")
        lines.append(f"| {name} | {int(row['n_seeds'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def aggregate(entity: str | None = None, project: str = "RecSys", local_dir: str | None = None,
              out: str = "results") -> None:
    """Tables from W&B (default) or a local outputs dir (`local_dir`, e.g. outputs)."""
    rows = _rows_from_local(local_dir) if local_dir else _rows_from_wandb(entity, project)
    if not rows:
        print("[aggregate] no finished runs found")
        return
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(o / "runs.csv", index=False)
    metric_cols = [c for c in df.columns if (c.startswith("test/") or c.startswith("info/"))
                   and pd.api.types.is_numeric_dtype(df[c])]
    summary = summarize(df, metric_cols)
    summary.to_csv(o / "summary.csv", index=False)
    for (ds, sp), _ in df.groupby(["dataset", "split"]):
        md = markdown_table(summary, ds, sp, KEY_METRICS)
        (o / f"tables_{ds}_{sp}.md").write_text(f"# {ds} / {sp}\n\n" + md + "\n")
        print(f"\n# {ds} / {sp}\n{md}")
    print(f"[aggregate] {len(df)} runs -> {o}/")
