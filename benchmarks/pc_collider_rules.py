# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Which collider rule should PC use by default?

PC's skeleton is the same under every rule; only the orientation step differs:

- ``standard``: ``x - y - z`` is a collider when ``y`` is not in the one set
  that separated ``x`` and ``z``;
- ``conservative`` (Ramsey, Zhang and Spirtes, 2006) and ``majority``
  (Colombo and Maathuis, 2014): look at every separating set among the
  neighbours, and leave ambiguous triples unoriented.

causal-learn's PC (Fisher-z, stable) is run on the same continuous data with
``uc_rule=0`` (its default, sepset-based) and ``uc_rule=1`` (maxP), as a
reference. It is skipped when causal-learn is not installed, and on mixed or
categorical data.

Same data grid as ``benchmarks/discovery.py`` (same DAGs, SCMs, seeds 0-4,
standardised and shuffled columns), plus seeds 5-19 for more paired
comparisons. Every rule is scored against the true CPDAG. Differences are
paired by case: the same data set under two rules.

    python benchmarks/pc_collider_rules.py [--quick] [--jobs 4]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import causal_finder as cf
from causal_finder.discovery import PC
from causal_finder.evaluate import graph_metrics
from causal_finder.simulate import linear_gaussian_scm, random_dag, random_scm

sys.path.insert(0, str(Path(__file__).parent))
from discovery import KINDS, _prepare  # noqa: E402  (same data preparation as the main benchmark)

OUT = Path(__file__).parent / "results"
RULES = ("standard", "conservative", "majority")
ALPHA = 0.01


def _causallearn(frame: pd.DataFrame, uc_rule: int) -> cf.Graph | None:
    try:
        from causallearn.search.ConstraintBased.PC import pc
    except ImportError:
        return None
    names = list(frame.columns)
    with contextlib.redirect_stdout(io.StringIO()):
        X = frame.to_numpy(float)
        cg = pc(X, ALPHA, "fisherz", stable=True, uc_rule=uc_rule, uc_priority=2, show_progress=False)
    G = cg.G.graph  # same conversion as tests/test_reference_discovery.py
    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = G[i, j], G[j, i]
            if a == -1 and b == 1:
                edges.append((names[i], names[j], "->"))
            elif a == 1 and b == -1:
                edges.append((names[j], names[i], "->"))
            elif a == -1 and b == -1:
                edges.append((names[i], names[j], "--"))
            elif a != 0 or b != 0:
                edges.append((names[i], names[j], "<->"))
    return cf.Graph(names, edges)


def _case(args: tuple) -> list[dict]:
    data_kind, noise, d, n, seed = args
    warnings.simplefilter("ignore")
    dag = random_dag(d, 2.0, random_state=seed)
    if data_kind == "continuous":
        scm = linear_gaussian_scm(dag, noise=noise, random_state=seed)
    else:
        scm = random_scm(dag, kinds=KINDS[data_kind], n_levels=3, random_state=seed)
    ds = cf.simulate.simulate(scm, n, random_state=10_000 + seed)
    kinds = {c: str(ds.data.kind(c)) for c in ds.data.columns}
    true_class = ds.truth.graph.to_cpdag()
    data = _prepare(ds.data.frame, kinds, seed)
    base = {"data": data_kind, "noise": noise, "d": d, "n": n, "seed": seed}
    runs = [(f"PC {r}", lambda r=r: PC(alpha=ALPHA, collider_rule=r).fit(data).estimate().estimate) for r in RULES]
    if data_kind == "continuous":
        runs += [(f"causal-learn uc_rule={u}", lambda u=u: _causallearn(data.frame, u)) for u in (0, 1)]
    rows = []
    for name, run in runs:
        t = time.perf_counter()
        est = run()
        if est is None:
            continue
        m = graph_metrics(est, true_class)
        rows.append(
            {
                **base,
                "method": name,
                "shd": m["shd"],
                "arrow_precision": m["arrowhead_precision"],
                "arrow_recall": m["arrowhead_recall"],
                "adj_f1": m["adjacency_f1"],
                "seconds": time.perf_counter() - t,
            }
        )
    return rows


def grid(quick: bool) -> list[tuple]:
    seeds = range(4) if quick else range(20)
    ns = (500, 2000) if quick else (500, 2000, 10_000)
    cases = [
        ("continuous", noise, d, n, s)
        for noise in ("gaussian", "uniform")
        for d in (5, 10, 20)
        for n in ns
        for s in seeds
    ]
    cases += [(k, "gaussian", d, n, s) for k in KINDS for d in (5, 10) for n in ns for s in seeds]
    return cases


def _paired(df: pd.DataFrame, a: str, b: str) -> dict:
    """SHD of ``b`` minus SHD of ``a``, paired by case (negative: ``b`` is closer to the truth)."""
    keys = ["data", "noise", "d", "n", "seed"]
    w = df[df.method.isin([a, b])].pivot_table(index=keys, columns="method", values="shd").dropna()
    diff = w[b] - w[a]
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    return {
        "cases": len(diff),
        "mean_diff": diff.mean(),
        "ci_low": diff.mean() - 1.96 * se,
        "ci_high": diff.mean() + 1.96 * se,
        "better": int((diff < 0).sum()),
        "same": int((diff == 0).sum()),
        "worse": int((diff > 0).sum()),
    }


def summarise(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    df["setting"] = np.where(df.data == "continuous", "continuous, " + df.noise + " noise", df.data)
    lines = [
        "# PC collider rules",
        "",
        f"causal-finder {cf.__version__}, alpha {ALPHA}. SHD and arrowhead precision/recall against the true CPDAG, "
        "means over seeds. Produced by `python benchmarks/pc_collider_rules.py`; see its docstring for the grid.",
        "",
        "## Paired differences in SHD",
        "",
        "Each row compares two methods on the same data sets. Mean difference below zero: the second method is "
        "closer to the truth. 95% interval from the paired standard error. Better / same / worse count cases.",
        "",
        "| setting | comparison | cases | mean SHD difference | 95% interval | better | same | worse |",
        "|---|---|---|---|---|---|---|---|",
    ]
    comparisons = [("PC standard", "PC majority"), ("PC standard", "PC conservative")]
    comparisons += [("PC conservative", "PC majority")]
    comparisons += [("causal-learn uc_rule=0", "PC majority"), ("causal-learn uc_rule=1", "PC majority")]
    comparisons += [("causal-learn uc_rule=0", "PC standard")]
    for setting in ["all"] + list(dict.fromkeys(df.setting)):
        part = df if setting == "all" else df[df.setting == setting]
        for a, b in comparisons:
            if not {a, b} <= set(part.method):
                continue
            p = _paired(part, a, b)
            lines.append(
                f"| {setting} | {b} vs {a} | {p['cases']} | {p['mean_diff']:+.2f} | "
                f"({p['ci_low']:+.2f}, {p['ci_high']:+.2f}) | {p['better']} | {p['same']} | {p['worse']} |"
            )
    lines += ["", "## By setting", ""]
    agg = (
        df.groupby(["setting", "d", "n", "method"], sort=False)
        .agg(
            runs=("shd", "size"),
            shd=("shd", "mean"),
            arrow_p=("arrow_precision", "mean"),
            arrow_r=("arrow_recall", "mean"),
            seconds=("seconds", "mean"),
        )
        .reset_index()
    )
    for setting, part in agg.groupby("setting", sort=False):
        lines += [
            f"### {setting}",
            "",
            "| d | n | method | SHD | arrow P | arrow R | seconds |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in part.iterrows():
            lines.append(
                f"| {r.d} | {r.n:,} | {r.method} | {r.shd:.2f} | {r.arrow_p:.2f} | {r.arrow_r:.2f} | {r.seconds:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cases = grid(args.quick)
    with Pool(args.jobs) as pool:
        rows = [r for part in pool.imap_unordered(_case, cases, chunksize=4) for r in part]
    order = {k: i for i, k in enumerate(cases)}
    rows.sort(key=lambda r: (order[(r["data"], r["noise"], r["d"], r["n"], r["seed"])], r["method"]))
    text = summarise(rows)
    if not args.quick:
        OUT.mkdir(exist_ok=True)
        (OUT / "pc_collider_rules.json").write_text(
            json.dumps({"version": cf.__version__, "alpha": ALPHA, "rows": rows}, indent=0, default=float)
        )
        (OUT / "pc_collider_rules.md").write_text(text)
    print(text)
