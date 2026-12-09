"""All tables and numbers of the report, computed from final_results/ (and processed data stats if present).

    uv run python scripts/report_tables.py [--res final_results] [--abl-c <res>/ablation_c] [--data data/processed]
-> <res>/tables/: tables.md (everything) and one .tex per table. A difference counts only if |Δ mean| > sum of stds.
"""

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

SETUPS = [("ml1m", "loo"), ("ml1m", "temporal"), ("beauty", "loo"), ("beauty", "temporal")]
SETUP_NAME = {("ml1m", "loo"): "ML-1M LOO", ("ml1m", "temporal"): "ML-1M temporal",
              ("beauty", "loo"): "Beauty LOO", ("beauty", "temporal"): "Beauty temporal"}
NEURAL = ["sasrec", "gsasrec", "softmax", "ssm", "inbatch-none", "inbatch-logq", "inbatch-improved",
          "pop-none", "pop-logq", "pop-improved", "mns-improved", "gbce-inbatch", "gbce-inbatch-iw",
          "gbce-inbatch-shift"]
BASELINES = ["bl-pop", "bl-decaypop-exp", "bl-decaypop-pow", "bl-decaypop-win", "bl-bpr", "bl-ials-default",
             "bl-ials", "bl-itemknn", "bl-ease", "bl-markov"]
# Correcting the LogQ (Khrylchenko et al. 2025), Table 1, ML-1M: NDCG@20 / R@20 for LOO and temporal
LOGQ_TABLE1 = {
    "sasrec": ("BCE", .1564, .3468, .0997, .2318),
    "gsasrec": ("gBCE", .1964, .3949, .1210, .2632),
    "ssm": ("SSM uniform", .1921, .3889, .1186, .2609),
    "inbatch-none": ("in-batch, no logQ", .1868, .3838, .1117, .2481),
    "inbatch-logq": ("in-batch, logQ", .1942, .3889, .1270, .2762),
    "inbatch-improved": ("in-batch, improved", .1969, .3947, .1269, .2766),
    "mns-improved": ("MNS, improved", .1972, .3937, .1281, .2792),
    "softmax": ("full softmax", .1937, .3911, .1205, .2640),
}
# gSASRec paper (Petrov & Macdonald 2023), Table 3, ML-1M (BERT4Rec file): R@1, R@10, NDCG@10
GSASREC_TABLE3 = {"sasrec": (.046, .247, .131), "gsasrec": (.082, .300, .176)}


class Res:
    def __init__(self, path: Path):
        self.s = pd.read_csv(path / "summary.csv").set_index(["dataset", "split", "name"])

    def has(self, ds, sp, name):
        return (ds, sp, name) in self.s.index

    def get(self, ds, sp, name, metric):
        row = self.s.loc[(ds, sp, name)]
        return float(row[f"{metric}:mean"]), float(row.get(f"{metric}:std", float("nan")) or 0.0)

    def fmt(self, ds, sp, name, metric, digits=3, std=True):
        if not self.has(ds, sp, name) or pd.isna(self.s.loc[(ds, sp, name)].get(f"{metric}:mean")):
            return "–"
        m, s = self.get(ds, sp, name, metric)
        return f"{m:.{digits}f} ± {s:.{digits}f}" if std and not math.isnan(s) else f"{m:.{digits}f}"

    def differs(self, ds, sp, a, b, metric="test/ndcg@10"):
        (ma, sa), (mb, sb) = self.get(ds, sp, a, metric), self.get(ds, sp, b, metric)
        return abs(ma - mb) > float(pd.Series([sa, sb]).fillna(0).sum())


def md(title, header, rows):
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# report tables where the top-3 of each listed column is marked (bold = 1st, underline = 2nd-3rd)
HIGHLIGHT = {"main_ndcg10": [1, 2, 3, 4], "main_hr10": [1, 2, 3, 4], "ablations": [1, 2]}


def places(rows, j):
    """Place of each row in column j by the printed mean (ties share a place); None for empty cells."""
    vals = [float(m.group()) if (m := re.match(r"\d+\.\d+", str(r[j]))) else None for r in rows]
    return [None if v is None else 1 + sum(o is not None and o > v for o in vals) for v in vals]


def tex(header, rows, hl=()):
    esc = lambda x: str(x).replace("±", r"$\pm$").replace("_", r"\_").replace("%", r"\%").replace("≈", r"$\approx$")
    cols = "l" + "r" * (len(header) - 1)
    pl = {j: places(rows, j) for j in hl}
    mark = lambda c, p: f"\\textbf{{{c}}}" if p == 1 else (f"\\underline{{{c}}}" if p is not None and p <= 3 else c)
    body = "\n".join(" & ".join(mark(esc(c), pl[j][i]) if j in pl else esc(c) for j, c in enumerate(r)) + r" \\"
                     for i, r in enumerate(rows))
    return (f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + " & ".join(esc(h) for h in header) + r" \\" + "\n\\midrule\n"
            + body + "\n\\bottomrule\n\\end{tabular}\n")


def build(res: Res, res_dir: Path, abl_c: Path, data_dir: Path) -> list[tuple[str, str, list, list]]:
    T = []
    # data
    rows = []
    for ds in ("ml1m", "beauty", "ml1m_bert4rec"):
        f = data_dir / ds / "stats.json"
        if f.exists():
            st = json.loads(f.read_text())
            ties = ([f"{100 * st['frac_events_tied_with_prev']:.1f}%", f"{100 * st['frac_users_last_event_tied']:.1f}%"]
                    if ds != "ml1m_bert4rec" else ["нет времени", "нет времени"])
            rows.append([ds, f"{st['users']:,}", f"{st['items']:,}", f"{st['events']:,}", f"{st['density']:.4f}",
                         f"{st['seq_len_mean']:.1f}", *ties])
    if rows:
        T.append(("data", "Данные", ["dataset", "users", "items", "events", "density", "mean len",
                                      "events tied with prev", "users with tied last event"], rows))
    rows = [[SETUP_NAME[s], f"{res.get(*s, 'gsasrec', 'test/n_examples')[0]:,.0f}"] for s in SETUPS]
    T.append(("test_examples", "Число тестовых примеров", ["setup", "test examples"], rows))

    for metric, key in (("test/ndcg@10", "ndcg10"), ("test/hr@10", "hr10")):
        rows = []
        for name in NEURAL + BASELINES:
            cells = []
            for s in SETUPS:
                c = res.fmt(*s, name, metric)
                if c != "–" and name != "gsasrec" and res.has(*s, "gsasrec") and not res.differs(*s, name, "gsasrec", metric):
                    c += " ≈"
                cells.append(c)
            if any(c != "–" for c in cells):
                rows.append([name, *cells])
        T.append((f"main_{key}", f"Основная таблица, {metric} (≈: в пределах шума относительно gSASRec)",
                  ["model", *[SETUP_NAME[s] for s in SETUPS]], rows))

    def delta_rows(pairs, metric="test/ndcg@10"):
        rows = []
        for a, b, *label in pairs:
            cells = []
            for s in SETUPS:
                if not (res.has(*s, a) and res.has(*s, b)):
                    cells.append("–")
                    continue
                d = res.get(*s, b, metric)[0] - res.get(*s, a, metric)[0]
                cells.append(f"{d:+.3f}" + ("" if res.differs(*s, a, b, metric) else " ≈"))
            rows.append([label[0] if label else f"{b} − {a}", *cells])
        return rows

    hdr = ["Δ NDCG@10", *[SETUP_NAME[s] for s in SETUPS]]
    T.append(("h1", "H1: поправка logQ для неравномерных негативов", hdr, delta_rows(
        [("inbatch-none", "inbatch-logq"), ("pop-none", "pop-logq"), ("inbatch-logq", "gsasrec"),
         ("pop-logq", "gsasrec"), ("softmax", "gsasrec"), ("ssm", "gsasrec")])))
    T.append(("h3", "H3: improved logQ против стандартного", hdr, delta_rows(
        [("inbatch-logq", "inbatch-improved"), ("pop-logq", "pop-improved"),
         ("h3-inbatch-logq-b32", "h3-inbatch-improved-b32", "inbatch-improved − inbatch-logq, батч 32"),
         ("h3-inbatch-logq-b512", "h3-inbatch-improved-b512", "inbatch-improved − inbatch-logq, батч 512")])))
    rows = [[corr, *[res.fmt("ml1m", "loo", n, "test/ndcg@10") for n in
                     (f"h3-inbatch-{corr}-b32", f"inbatch-{corr}", f"h3-inbatch-{corr}-b512")]] for corr in ("logq", "improved")]
    T.append(("h3_batch", "H3: in-batch с поправкой при разном размере батча (ML-1M LOO, NDCG@10)",
              ["поправка", "батч 32", "батч 128", "батч 512"], rows))
    T.append(("h4", "H4: gBCE с in-batch негативами и поправкой", hdr, delta_rows(
        [("gbce-inbatch", "gbce-inbatch-iw"), ("gbce-inbatch", "gbce-inbatch-shift"),
         ("gbce-inbatch-shift", "gsasrec"), ("gbce-inbatch-shift", "inbatch-logq")])))

    rows = []
    for name in ["gbce-inbatch", "gbce-inbatch-iw", "gbce-inbatch-shift", "inbatch-logq", "gsasrec"]:
        for s in SETUPS:
            if res.has(*s, name):
                rows.append([name, SETUP_NAME[s], res.fmt(*s, name, "info/best_val_ndcg@10"),
                             res.fmt(*s, name, "test/ndcg@10"), res.fmt(*s, name, "test/arp@10", 0),
                             res.fmt(*s, name, "info/epochs", 0)])
    T.append(("h4_detail", "H4: val, test, ARP@10 (средняя популярность топ-10), число эпох",
              ["model", "setup", "val NDCG@10", "test NDCG@10", "ARP@10", "epochs"], rows))

    runs = pd.read_csv(res_dir / "runs.csv").copy()
    runs["head_share"] = runs["test/calib/pred_mass/head"] / runs["test/calib/S_mean"]
    rows = []
    for s in SETUPS:
        for name in ["sasrec", "gsasrec", "softmax", "ssm", "inbatch-none", "inbatch-logq", "pop-none", "pop-logq",
                     "gbce-inbatch", "gbce-inbatch-shift"]:
            if res.has(*s, name):
                hs = runs[(runs.dataset == s[0]) & (runs.split == s[1]) & (runs.name == name)]["head_share"]
                rows.append([SETUP_NAME[s], name, res.fmt(*s, name, "test/calib/S_mean", 2),
                             res.fmt(*s, name, "test/calib/ece", 3), f"{hs.mean():.2f} ± {hs.std():.2f}",
                             res.fmt(*s, name, "test/bucket_share/head", 2, std=False)])
    title = "H2: калибровка (S = сумма вероятностей по каталогу; доля S на head-айтемах против доли head-таргетов)"
    T.append(("h2", title, ["setup", "model", "S", "ECE", "predicted head share", "true head share"], rows))

    rows = []
    for name in ["sasrec", "gsasrec", "abl-a-k256-t0", "abl-a-k1-t0.75", "abl-a-k256-t1", "abl-b-wbce-k1",
                 "abl-b-wbce-k256", "abl-b-focal-sym-k1", "abl-b-focal-pos-k1", "abl-b-focal-sym-k256",
                 "abl-b-focal-pos-k256", "abl-c-nomask"]:
        rows.append([name, res.fmt("ml1m", "loo", name, "test/ndcg@10"), res.fmt("ml1m", "loo", name, "test/hr@10"),
                     res.fmt("ml1m", "loo", name, "test/calib/S_mean", 2)])
    T.append(("ablations", "Абляции A, B и маскирование accidental hits (ML-1M LOO)",
              ["model", "NDCG@10", "HR@10", "S"], rows))

    rows = []
    for name, (label, n_loo, r_loo, n_tmp, r_tmp) in LOGQ_TABLE1.items():
        o = [res.get("ml1m", sp, name, m)[0] for sp in ("loo", "temporal") for m in ("test/ndcg@20", "test/hr@20")]
        rows.append([f"{label} ({name})", f"{o[0]:.4f} / {n_loo:.4f}", f"{o[1]:.4f} / {r_loo:.4f}",
                     f"{o[2]:.4f} / {n_tmp:.4f}", f"{o[3]:.4f} / {r_tmp:.4f}"])
    T.append(("logq_compare", "Сравнение с Correcting the LogQ, Table 1 (ML-1M, наше / их)",
              ["loss", "LOO NDCG@20", "LOO R@20", "temporal NDCG@20", "temporal R@20"], rows))

    rows = []
    for name, (r1, r10, n10) in GSASREC_TABLE3.items():
        rows.append([name, f"{res.get('ml1m_bert4rec', 'loo', name, 'test/hr@1')[0]:.3f} / {r1:.3f}",
                     f"{res.get('ml1m_bert4rec', 'loo', name, 'test/hr@10')[0]:.3f} / {r10:.3f}",
                     f"{res.get('ml1m_bert4rec', 'loo', name, 'test/ndcg@10')[0]:.3f} / {n10:.3f}",
                     res.fmt("ml1m_bert4rec", "loo", name, "test/ndcg@10"), res.fmt("ml1m", "loo", name, "test/ndcg@10")])
    T.append(("sanity", "Воспроизведение на файле BERT4Rec ML-1M (наше / статья gSASRec, Table 3)",
              ["model", "R@1", "R@10", "NDCG@10", "NDCG@10 mean ± std", "наш ML-1M LOO"], rows))

    rows = [[t, res.fmt("beauty", "loo", f"tune-gsasrec-t{t}", "info/best_val_ndcg@10", 4, std=False),
             res.fmt("beauty", "loo", f"tune-gsasrec-t{t}", "test/ndcg@10", 4, std=False)] for t in (0.5, 0.75, 0.9)]
    T.append(("tune_t", "Подбор t для gSASRec на Beauty (1 сид)", ["t", "val NDCG@10", "test NDCG@10"], rows))

    for sl, vals in (("pop", ["head", "mid", "tail"]), ("rating", ["1", "2", "3", "4", "5"])):
        rows = []
        for s in SETUPS:
            for name in ["sasrec", "gsasrec", "softmax", "inbatch-none", "inbatch-logq", "pop-logq", "bl-markov"]:
                if res.has(*s, name) and f"test/slice/{sl}={vals[0]}/ndcg@10:mean" in res.s.columns:
                    cells = [res.fmt(*s, name, f"test/slice/{sl}={v}/ndcg@10", std=False) for v in vals]
                    if any(c not in ("–", "nan") for c in cells):
                        rows.append([SETUP_NAME[s], name, *cells])
        T.append((f"slice_{sl}", f"NDCG@10 по срезам: {sl} таргета", ["setup", "model", *vals], rows))

    if (abl_c / "summary.csv").exists():
        a = pd.read_csv(abl_c / "summary.csv")
        p = pd.read_csv(abl_c / "pairs.csv")
        rows = [[r.model, f"{r.test_all:.4f}", f"{r.test_512:.4f}", f"{r.test_loss_vs_all:.4f}",
                 f"{r.test_512_std_within:.4f}", f"{r.abs_depoch:.0f}", f"{r.val_512_std:.4f}"] for r in a.itertuples()]
        T.append(("ablation_c", "Абляция C: ранняя остановка по 512 пользователям против всех (ML-1M LOO)",
                  ["model", "test (all)", "test (512)", "Δ test", "std within run", "|Δ эпохи|", "val std (512)"], rows))
        g = p.groupby(["a", "b"], sort=False)["p_wrong_winner_512"].agg(["min", "max"]).reset_index()
        rows = [[r.a, r.b, f"{100 * r.min:.0f}–{100 * r.max:.0f}%"] for r in g.itertuples()]
        T.append(("ablation_c_pairs", "Абляция C: вероятность выбрать не того победителя по 512 пользователям (по сидам)",
                  ["a", "b", "P(wrong winner)"], rows))

    neural = runs[runs["info/train_seconds"].notna()]
    rows = []
    for (ds, sp), g in neural.groupby(["dataset", "split"]):
        rows.append([f"{ds} {sp}", len(g), f"{g['info/train_seconds'].mean() / 60:.1f}", f"{g['info/train_seconds'].sum() / 3600:.1f}"])
    rows.append(["total", len(neural), f"{neural['info/train_seconds'].mean() / 60:.1f}", f"{neural['info/train_seconds'].sum() / 3600:.1f}"])
    T.append(("compute", "Время обучения нейросетевых моделей (GPU L4)", ["setup", "runs", "min per run", "GPU-h"], rows))
    return T


SLIDE_LABEL = {
    "sasrec": "SASRec",
    "gsasrec": "gSASRec",
    "softmax": "full softmax",
    "ssm": "SSM uniform",
    "inbatch-none": "in-batch, без поправки",
    "inbatch-logq": "in-batch, logQ",
    "pop-logq": "popularity, logQ",
    "mns-improved": "MNS, improved",
    "bl-markov": "Markov chain",
    "bl-ease": "EASE",
}


def latex_table(header: list[str], rows: list[list[str]], cols: str) -> str:
    return (
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
        + " & ".join(header)
        + r" \\"
        + "\n\\midrule\n"
        + "\n".join(r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def ms(m: float, s: float, d: int = 3) -> str:
    return f"{m:.{d}f}" + (f"\\,$\\pm$\\,{s:.{d}f}" if not pd.isna(s) else "")


def top3_cells(vals: list[tuple[float, float]], d: int = 3) -> list[str]:
    """mean ± std; bold = 1st place, underlined = 2nd-3rd (ranked on the printed means, ties share a place)."""
    shown = [round(m, d) for m, _ in vals]
    out = []
    for (m, s), r in zip(vals, shown):
        place = 1 + sum(o > r for o in shown)
        c = ms(m, s, d)
        if place == 1:
            c = f"\\textbf{{{c}}}"
        elif place <= 3:
            c = f"\\underline{{{c}}}"
        out.append(c)
    return out


def slide_tables(res: Res, runs: pd.DataFrame) -> dict[str, str]:
    """Tables for the slides: mean ± std over seeds, top-3 highlighted where models are compared."""
    T = {}
    g = lambda ds, sp, n, m: res.get(ds, sp, n, m)
    names = [
        "sasrec",
        "gsasrec",
        "softmax",
        "ssm",
        "inbatch-none",
        "inbatch-logq",
        "pop-logq",
        "mns-improved",
        "bl-markov",
        "bl-ease",
    ]
    cols = [[g(*s, n, "test/ndcg@10") for n in names] for s in SETUPS]
    cells = [top3_cells(c) for c in cols]
    rows = [[SLIDE_LABEL[n], *[cells[j][i] for j in range(4)]] for i, n in enumerate(names)]
    rows.insert(8, "\\midrule")
    T["slide_main"] = latex_table(["модель", *[SETUP_NAME[s] for s in SETUPS]], rows, "lrrrr")

    rows = []
    for n, (r1, r10, n10) in GSASREC_TABLE3.items():
        b4r = lambda m, n=n: ms(*g("ml1m_bert4rec", "loo", n, m))
        rows.append([SLIDE_LABEL[n], b4r("test/hr@1") + f" / {r1:.3f}", b4r("test/hr@10") + f" / {r10:.3f}",
                     b4r("test/ndcg@10") + f" / {n10:.3f}", ms(*g("ml1m", "loo", n, "test/ndcg@10"))])
    T["slide_sanity"] = latex_table(["", "R@1", "R@10", "NDCG@10", "NDCG@10, ML-1M из сырых"], rows, "lrrrr")


    def head_share(ds, n):
        h = runs[(runs.dataset == ds) & (runs.split == "loo") & (runs.name == n)]
        h = h["test/calib/pred_mass/head"] / h["test/calib/S_mean"]
        return ms(h.mean(), h.std(), 2)

    rows = [
        [
            "истинная",
            f"{g('ml1m', 'loo', 'gsasrec', 'test/bucket_share/head')[0]:.2f}",
            f"{g('beauty', 'loo', 'gsasrec', 'test/bucket_share/head')[0]:.2f}",
        ]
    ]
    rows += [
        [
            SLIDE_LABEL.get(n, "popularity, без поправки"),
            head_share("ml1m", n),
            head_share("beauty", n),
        ]
        for n in ("inbatch-none", "inbatch-logq", "pop-logq")
    ]
    T["slide_head"] = latex_table(["", "ML-1M LOO", "Beauty LOO"], rows, "lrr")

    def pair_rows(pairs, setups):
        return [
            [lab_, *[ms(*g(ds, sp, n, "test/ndcg@10")) for ds, sp in setups]] for n, lab_ in pairs
        ]

    T["slide_h1"] = latex_table(
        ["", "ML-1M LOO", "Beauty LOO"],
        pair_rows(
            [
                ("inbatch-none", "in-batch"),
                ("inbatch-logq", "\\quad + logQ"),
                ("pop-none", "popularity"),
                ("pop-logq", "\\quad + logQ"),
            ],
            [("ml1m", "loo"), ("beauty", "loo")],
        ) + ["\\midrule"] + pair_rows([("gsasrec", "gSASRec")], [("ml1m", "loo"), ("beauty", "loo")]),
        "lrr",
    )
    T["slide_improved"] = latex_table(
        ["", "LOO", "temporal"],
        pair_rows(
            [
                ("inbatch-logq", "in-batch, logQ"),
                ("inbatch-improved", "\\quad improved"),
                ("pop-logq", "popularity, logQ"),
                ("pop-improved", "\\quad improved"),
            ],
            [("ml1m", "loo"), ("ml1m", "temporal")],
        ),
        "lrr",
    )

    h4 = [
        ("gbce-inbatch", "gBCE in-batch"),
        ("gbce-inbatch-shift", "\\quad + shift"),
        ("inbatch-logq", "in-batch SSM, logQ"),
        ("gsasrec", "gSASRec"),
    ]
    rows = [
        [
            lab_,
            ms(*g("ml1m", "loo", n, "test/ndcg@10")),
            ms(*g("ml1m", "temporal", n, "test/ndcg@10")),
        ]
        for n, lab_ in h4
    ]
    T["slide_h4"] = latex_table(["", "LOO", "temporal"], rows, "lrr")

    abl = [
        ("sasrec", "SASRec: $k=1$, $t=0$"),
        ("abl-a-k1-t0.75", "$k=1$, $t=0.75$"),
        ("abl-a-k256-t0", "$k=256$, $t=0$"),
        ("gsasrec", "gSASRec: $k=256$, $t=0.75$"),
        ("abl-a-k256-t1", "$k=256$, $t=1$"),
        ("abl-b-wbce-k256", "вес $\\alpha^{-1}$ на негативы, $k=256$"),
    ]
    nd = top3_cells([g("ml1m", "loo", n, "test/ndcg@10") for n, _ in abl])
    rows = []
    for i, (n, lab_) in enumerate(abl):
        m, sd = g("ml1m", "loo", n, "test/calib/S_mean")
        rows.append([lab_, nd[i], ms(m, sd, 0 if m > 100 else (1 if m > 10 else 2))])
    T["slide_abl"] = latex_table(["", "NDCG@10", "$S$"], rows, "lrr")
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="final_results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--abl-c", default=None)
    args = ap.parse_args()
    res_dir = Path(args.res)
    out = res_dir / "tables"
    abl_c = Path(args.abl_c) if args.abl_c else res_dir / "ablation_c"
    out.mkdir(parents=True, exist_ok=True)
    tables = build(Res(res_dir), res_dir, abl_c, Path(args.data))
    (out / "tables.md").write_text("\n".join(md(title, h, r) for _, title, h, r in tables))
    for key, _, h, r in tables:
        (out / f"{key}.tex").write_text(tex(h, r, HIGHLIGHT.get(key, ())))
    for key, body in slide_tables(Res(res_dir), pd.read_csv(res_dir / "runs.csv")).items():
        (out / f"{key}.tex").write_text(body)
    print(f"{len(tables)} tables -> {out}")


if __name__ == "__main__":
    main()
