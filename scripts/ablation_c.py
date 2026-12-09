"""Ablation C: validation on random 512-user subsets (paper) vs all users (ours), ML-1M LOO.

Replays our early stopping on per-user val curves (val_per_user.npz) of sasrec/gsasrec/softmax/ssm runs.
    uv run python scripts/ablation_c.py [--src dir]   # -> ablation_c/{runs,summary,pairs}.csv, fig_*.png
"""

import argparse
import itertools
import math
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="outputs")
ap.add_argument("--out", default="ablation_c")
ap.add_argument("--n-sub", type=int, default=2000)
ap.add_argument("--k", type=int, default=512)
ap.add_argument("--patience", type=int, default=20)
ap.add_argument("--min-delta", type=float, default=1e-4)
ap.add_argument("--warmup-steps", type=int, default=10_000)
ap.add_argument("--steps-per-epoch", type=int, default=48)  # ceil(6040 / 128)
args = ap.parse_args()

MODELS = ["sasrec", "gsasrec", "softmax", "ssm"]
LABEL = {"sasrec": "SASRec", "gsasrec": "gSASRec", "softmax": "Full softmax", "ssm": "SSM uniform"}
COLOR = {"sasrec": "#8C8C8C", "gsasrec": "#2A6FDB", "softmax": "#E07B39", "ssm": "#3BA272"}
out = pathlib.Path(args.out)
out.mkdir(exist_ok=True)
min_epoch = math.ceil(args.warmup_steps / args.steps_per_epoch) - 1  # first epoch index where stopping is allowed


def early_stop(curve: np.ndarray) -> int:
    """Replay early stopping on a val curve [epochs]; return the selected (best) epoch index."""
    best, best_e, wait = -np.inf, 0, 0
    for e, v in enumerate(curve):
        if v > best + args.min_delta:
            best, best_e, wait = v, e, 0
        else:
            wait += 1
        if wait >= args.patience and e >= min_epoch:
            break
    return best_e


runs = {}
src = pathlib.Path(args.src)
files = {p.parent.name: p for p in src.glob("runs/ml1m-loo-*/val_per_user.npz")}
files.update({p.stem: p for p in src.glob("ml1m-loo-*.npz")})
for run_id, p in sorted(files.items()):
    m = re.fullmatch(r"ml1m-loo-(.+)-s(\d+)", run_id)
    if not m or m.group(1) not in MODELS:
        continue
    z = np.load(p)
    val = z["val_ndcg10"].astype(np.float64)  # [epochs, users]
    test = np.asarray(z["test_ndcg10_per_epoch"], dtype=np.float64)
    L = min(len(val), len(test))
    runs[(m.group(1), int(m.group(2)))] = (val[:L], test[:L], z["val_user"])
if not runs:
    raise SystemExit(f"no per-user val files in {args.src}/ (runs/ml1m-loo-*/val_per_user.npz)")
print(f"{len(runs)} runs: " + ", ".join(f"{a}-s{b}" for a, b in sorted(runs)))

n_users = min(v.shape[1] for v, _, _ in runs.values())
rng = np.random.default_rng(0)
subsets = [rng.choice(n_users, size=args.k, replace=False) for _ in range(args.n_sub)]

rows, sel = [], {}
for (model, seed), (val, test, _) in sorted(runs.items()):
    full = val.mean(1)
    e_all = early_stop(full)
    eps = np.array([early_stop(val[:, idx].mean(1)) for idx in subsets])
    sel[(model, seed)] = eps
    t = test[eps]
    rows.append({"model": model, "seed": seed, "epochs": len(full), "epoch_all": e_all, "test_all": test[e_all],
                 "epoch_512_mean": eps.mean(), "epoch_512_std": eps.std(),
                 "abs_depoch_mean": np.abs(eps - e_all).mean(),
                 "test_512_mean": t.mean(), "test_512_std": t.std(),
                 "test_512_p5": np.percentile(t, 5), "test_512_p95": np.percentile(t, 95),
                 "test_loss_vs_all": test[e_all] - t.mean(),
                 "val_at_best_all": full[e_all],
                 "val_512_std_at_best": np.std([val[e_all, idx].mean() for idx in subsets])})
df = pd.DataFrame(rows)
df.to_csv(out / "runs.csv", index=False)
summ = df.groupby("model").agg(
    seeds=("seed", "count"), test_all=("test_all", "mean"), test_512=("test_512_mean", "mean"),
    test_512_std_within=("test_512_std", "mean"), test_loss_vs_all=("test_loss_vs_all", "mean"),
    abs_depoch=("abs_depoch_mean", "mean"), val_512_std=("val_512_std_at_best", "mean"))
summ = summ.reindex([m for m in MODELS if m in summ.index])
summ.to_csv(out / "summary.csv")
print("\n" + summ.round(4).to_string())

# Model comparison on validation: how often does a 512-user val pick a different winner than all users?
pair_rows = []
for a, b in itertools.combinations([m for m in MODELS if any(k[0] == m for k in runs)], 2):
    for seed in range(3):
        if (a, seed) not in runs or (b, seed) not in runs:
            continue
        va, _, ua = runs[(a, seed)]
        vb, _, ub = runs[(b, seed)]
        if not np.array_equal(ua[:n_users], ub[:n_users]):
            continue  # users not aligned (should not happen: same split)
        ea, eb = early_stop(va.mean(1)), early_stop(vb.mean(1))
        all_win = va[ea].mean() > vb[eb].mean()
        flips = np.mean([(va[ea, idx].mean() > vb[eb, idx].mean()) != all_win for idx in subsets])
        pair_rows.append({"a": a, "b": b, "seed": seed, "val_all_a": va[ea].mean(), "val_all_b": vb[eb].mean(),
                          "p_wrong_winner_512": flips})
pairs = pd.DataFrame(pair_rows)
pairs.to_csv(out / "pairs.csv", index=False)
if len(pairs):
    print("\nP(512-user val picks the other winner), mean over seeds:")
    print(pairs.groupby(["a", "b"])["p_wrong_winner_512"].mean().round(3).to_string())

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.6})
present = [m for m in MODELS if any(k[0] == m for k in runs)]

# Fig 1: test NDCG@10 of the selected epoch, 512-user subsets (box) vs all users (dots)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
data = [np.concatenate([runs[(m, s)][1][sel[(m, s)]] for s in range(3) if (m, s) in runs]) for m in present]
bp = ax.boxplot(data, positions=range(len(present)), widths=0.5, showfliers=False, patch_artist=True,
                medianprops={"color": "#1A1A1A", "linewidth": 1.2})
for patch, m in zip(bp["boxes"], present):
    patch.set(facecolor=COLOR[m] + "33", edgecolor=COLOR[m], linewidth=1.2)
for i, m in enumerate(present):
    ys = df[df.model == m].test_all.values
    ax.scatter(np.full(len(ys), i) + np.linspace(-0.08, 0.08, len(ys)), ys, s=36, color=COLOR[m],
               edgecolor="white", linewidth=1.5, zorder=3, label="all users" if i == 0 else None)
ax.set_xticks(range(len(present)), [LABEL[m] for m in present])
ax.set_ylabel("test NDCG@10 at selected epoch")
ax.set_title("Early stopping: 512-user val subsets (boxes) vs all users (dots)", fontsize=10)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out / "fig_test_at_selected_epoch.png", dpi=200)

# Fig 2: selected epoch, 512 subsets minus all users
fig, ax = plt.subplots(figsize=(6.4, 3.6))
d = [np.concatenate([sel[(m, s)] - df[(df.model == m) & (df.seed == s)].epoch_all.iloc[0]
                     for s in range(3) if (m, s) in runs]) for m in present]
bp = ax.boxplot(d, positions=range(len(present)), widths=0.5, showfliers=False, patch_artist=True,
                medianprops={"color": "#1A1A1A", "linewidth": 1.2})
for patch, m in zip(bp["boxes"], present):
    patch.set(facecolor=COLOR[m] + "33", edgecolor=COLOR[m], linewidth=1.2)
ax.axhline(0, color="#555555", linewidth=0.8)
ax.set_xticks(range(len(present)), [LABEL[m] for m in present])
ax.set_ylabel("selected epoch: 512 subset − all users")
ax.set_title("Shift of the early-stopping epoch with 512-user validation", fontsize=10)
fig.tight_layout()
fig.savefig(out / "fig_epoch_shift.png", dpi=200)

# Fig 3: val curves of one gSASRec run: all users vs a few 512-user subsets
key = ("gsasrec", 0) if ("gsasrec", 0) in runs else sorted(runs)[0]
val = runs[key][0]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for idx in subsets[:15]:
    ax.plot(val[:, idx].mean(1), color=COLOR.get(key[0], "#2A6FDB"), alpha=0.25, linewidth=0.8)
ax.plot(val.mean(1), color="#1A1A1A", linewidth=2, label="all 6040 users")
ax.plot([], [], color=COLOR.get(key[0], "#2A6FDB"), alpha=0.5, linewidth=0.8, label="15 random 512-user subsets")
ax.set_xlabel("epoch")
ax.set_ylabel("val NDCG@10")
ax.set_title(f"{LABEL.get(key[0], key[0])} (seed {key[1]}): validation noise with 512 users", fontsize=10)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out / "fig_val_curves.png", dpi=200)

print(f"\nwrote {out}/ (runs.csv, summary.csv, pairs.csv, fig_*.png)")
