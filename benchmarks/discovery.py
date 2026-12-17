# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Discovery benchmark: SHD, precision/recall and runtime across data conditions.

Grid (Phase 2 "done" criterion in docs/design.md):

- continuous linear SCMs on random Erdos-Renyi DAGs (expected degree 2),
  d in {5, 10, 20} variables, n in {500, 2000, 10000} rows, Gaussian and
  uniform noise, 5 seeds; methods PC, GES, DirectLiNGAM, ICA-LiNGAM, NOTEARS;
- mixed-type SCMs (half continuous, a quarter binary, a quarter 3-level
  categorical) and categorical-only SCMs, d in {5, 10}; methods PC and GES;
- time series (VAR(1) panels with and without within-step effects); Granger
  and VAR-LiNGAM.

Columns are standardised and shuffled before discovery, so no method can
read the causal order from variances or column order (Reisach et al., 2021).
NOTEARS is also run on the raw data to show how much it leans on variances.

Every method is scored like for like: ``shd`` against what it claims to
recover (the CPDAG for PC and GES, the DAG for the others), and ``shd_class``
against the CPDAG for every method (a DAG estimate is first reduced to its
class), so methods that return a DAG are not penalised for edges no method
could orient from Gaussian data.

    python benchmarks/discovery.py [--quick] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import causal_finder as cf
from causal_finder.discovery import GES, NOTEARS, PC, DirectLiNGAM, Granger, ICALiNGAM, VARLiNGAM
from causal_finder.evaluate import graph_metrics
from causal_finder.simulate import Linear, TemporalSCM, Uniform, linear_gaussian_scm, random_dag, random_scm

OUT = Path(__file__).parent / "results"

METHODS = {
    "PC": lambda: PC(alpha=0.01),
    "GES": lambda: GES(),
    "DirectLiNGAM": lambda: DirectLiNGAM(),
    "ICALiNGAM": lambda: ICALiNGAM(random_state=0),
    "NOTEARS": lambda: NOTEARS(),
}
MIXED_METHODS = ["PC", "GES"]
KINDS = {
    "mixed": {"continuous": 0.5, "binary": 0.25, "categorical": 0.25},
    "categorical": {"binary": 0.5, "categorical": 0.5},
}


def _prepare(frame: pd.DataFrame, kinds: dict, seed: int, standardise: bool = True) -> cf.CausalData:
    cols = list(frame.columns)
    np.random.default_rng(seed + 7).shuffle(cols)
    frame = frame[cols].copy()
    if standardise:
        num = [c for c in cols if kinds[c] in ("continuous", "count")]
        frame[num] = (frame[num] - frame[num].mean()) / frame[num].std()
    return cf.CausalData(frame, types={c: kinds[c] for c in cols})


def _case(args: tuple) -> list[dict]:
    data_kind, noise, d, n, seed = args
    warnings.simplefilter("ignore")
    dag = random_dag(d, 2.0, random_state=seed)
    if data_kind == "continuous":
        scm = linear_gaussian_scm(dag, noise=noise, random_state=seed)
        methods = list(METHODS) + ["NOTEARS (raw data)"]
    else:
        scm = random_scm(dag, kinds=KINDS[data_kind], n_levels=3, random_state=seed)
        methods = MIXED_METHODS
    ds = cf.simulate.simulate(scm, n, random_state=10_000 + seed)
    kinds = {c: str(ds.data.kind(c)) for c in ds.data.columns}
    true_dag, true_class = ds.truth.graph, ds.truth.graph.to_cpdag()
    rows = []
    for name in methods:
        raw = name.endswith("(raw data)")
        method = METHODS["NOTEARS"]() if raw else METHODS[name]()
        data = _prepare(ds.data.frame, kinds, seed, standardise=not raw)
        t = time.perf_counter()
        try:
            res = method.fit(data).estimate()
        except Exception as exc:  # report, do not hide
            rows.append(
                {"data": data_kind, "noise": noise, "d": d, "n": n, "seed": seed, "method": name, "error": repr(exc)}
            )
            continue
        secs = time.perf_counter() - t
        est = res.estimate
        native = graph_metrics(est, true_class if res.represents == "cpdag" else true_dag)
        as_class = est.to_cpdag() if res.represents == "dag" else est
        rows.append(
            {
                "data": data_kind,
                "noise": noise,
                "d": d,
                "n": n,
                "seed": seed,
                "method": name,
                "shd": native["shd"],
                "shd_class": graph_metrics(as_class, true_class)["shd"],
                "adj_precision": native["adjacency_precision"],
                "adj_recall": native["adjacency_recall"],
                "arrow_precision": native["arrowhead_precision"],
                "arrow_recall": native["arrowhead_recall"],
                "n_true_edges": native["n_edges_true"],
                "seconds": secs,
                "error": None,
            }
        )
    return rows


def _time_case(args: tuple) -> list[dict]:
    contemporaneous, n_units, seed = args
    warnings.simplefilter("ignore")
    noise = Uniform(-1.7, 1.7)
    mech = {
        "x": Linear({"x[t-1]": 0.5}, noise=noise),
        "y": Linear({"x[t-1]": 0.8, "y[t-1]": 0.4}, noise=noise),
        "z": Linear({"y[t-1]": 0.6, "z[t-1]": 0.3, **({"y": 0.7} if contemporaneous else {})}, noise=noise),
        "w": Linear({"w[t-1]": 0.5, "x[t-1]": -0.6}, noise=noise),
    }
    m = TemporalSCM(mech, init=dict.fromkeys(mech, 0.0))
    td = m.simulate(n=n_units, n_steps=50, random_state=seed)
    data = cf.CausalData(td.frame, unit="unit", time="time")
    truth = {(e.source, e.target, e.lag) for e in m.graph.edges}
    rows = []
    for name, method in [("Granger", Granger(lags=1, alpha=0.01)), ("VARLiNGAM", VARLiNGAM(lags=1))]:
        t = time.perf_counter()
        g = method.fit(data).estimate().estimate
        got = {(e.source, e.target, e.lag) for e in g.edges}
        rows.append(
            {
                "contemporaneous": contemporaneous,
                "units": n_units,
                "seed": seed,
                "method": name,
                "exact": got == truth,
                "missing": len(truth - got),
                "extra": len(got - truth),
                "seconds": time.perf_counter() - t,
            }
        )
    return rows


def grid(quick: bool) -> tuple[list, list]:
    seeds = range(2) if quick else range(5)
    ns = (500, 2000) if quick else (500, 2000, 10_000)
    cases = [
        ("continuous", noise, d, n, s)
        for noise in ("gaussian", "uniform")
        for d in (5, 10, 20)
        for n in ns
        for s in seeds
    ]
    cases += [(k, "gaussian", d, n, s) for k in KINDS for d in (5, 10) for n in ns for s in seeds]
    time_cases = [(c, u, s) for c in (False, True) for u in (20, 100) for s in seeds]
    return cases, time_cases


def summarise(rows: list[dict], time_rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    errors = df[df.error.notna()] if "error" in df else df.iloc[:0]
    ok = df[df.error.isna()]
    keys = ["data", "noise", "d", "n", "method"]
    agg = (
        ok.groupby(keys, sort=False)
        .agg(
            runs=("shd", "size"),
            true_edges=("n_true_edges", "mean"),
            shd=("shd", "mean"),
            shd_class=("shd_class", "mean"),
            adj_p=("adj_precision", "mean"),
            adj_r=("adj_recall", "mean"),
            arrow_p=("arrow_precision", "mean"),
            arrow_r=("arrow_recall", "mean"),
            seconds=("seconds", "mean"),
        )
        .reset_index()
    )
    lines = [
        "# Discovery benchmark",
        "",
        f"causal-finder {cf.__version__}. Means over seeds. `shd`: against what the method claims to recover "
        "(CPDAG for PC and GES, DAG for the rest). `shd_class`: every method against the true CPDAG. Precision and "
        "recall are for adjacencies (`adj`) and arrowheads (`arrow`). Columns are standardised and shuffled, except "
        'for "NOTEARS (raw data)". Produced by `python benchmarks/discovery.py`.',
        "",
        'Read with docs/discovery.md: no method here is "better" overall; each wins where its assumptions hold.',
        "",
    ]
    for (data, noise), part in agg.groupby(["data", "noise"], sort=False):
        lines += [
            f"## {data} data" + (f", {noise} noise" if data == "continuous" else ""),
            "",
            "| d | n | method | true edges | SHD | SHD vs class | adj P | adj R | arrow P | arrow R | seconds |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in part.iterrows():
            lines.append(
                f"| {r.d} | {r.n:,} | {r.method} | {r.true_edges:.1f} | {r.shd:.1f} | {r.shd_class:.1f} | "
                f"{r.adj_p:.2f} | {r.adj_r:.2f} | {r.arrow_p:.2f} | {r.arrow_r:.2f} | {r.seconds:.2f} |"
            )
        lines.append("")
    t = (
        pd.DataFrame(time_rows)
        .groupby(["contemporaneous", "units", "method"])
        .agg(
            runs=("exact", "size"),
            exact=("exact", "sum"),
            missing=("missing", "mean"),
            extra=("extra", "mean"),
            seconds=("seconds", "mean"),
        )
        .reset_index()
    )
    lines += [
        "## Time series (4 variables, VAR(1), 50 steps per unit, uniform noise)",
        "",
        "| within-step effect | units | method | exactly right | missing edges | extra edges | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"| {'yes' if r.contemporaneous else 'no'} | {r.units} | {r.method} | {r.exact} of {r.runs} | "
            f"{r.missing:.1f} | {r.extra:.1f} | {r.seconds:.2f} |"
        )
    lines.append("")
    if len(errors):
        lines += (
            ["## Errors", ""]
            + [f"- {r.method} on {r.data} d={r.d} n={r.n} seed={r.seed}: {r.error}" for _, r in errors.iterrows()]
            + [""]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cases, time_cases = grid(args.quick)
    with Pool(args.jobs) as pool:
        rows = [r for part in pool.imap_unordered(_case, cases) for r in part]
        time_rows = [r for part in pool.imap_unordered(_time_case, time_cases) for r in part]
    order = {k: i for i, k in enumerate(cases)}
    rows.sort(key=lambda r: (order[(r["data"], r["noise"], r["d"], r["n"], r["seed"])], r["method"]))
    OUT.mkdir(exist_ok=True)
    (OUT / "discovery.json").write_text(
        json.dumps({"version": cf.__version__, "rows": rows, "time": time_rows}, indent=0, default=float)
    )
    text = summarise(rows, time_rows)
    (OUT / "discovery.md").write_text(text)
    print(text)
