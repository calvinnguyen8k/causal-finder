# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Regret of learned next-best-offer policies against the true optimum, and coverage of their estimated values.

For each training seed: simulate the NBA world (20,000 rows, margin as the
outcome), learn a policy with each method, compute its true value from the
exact conditional means on 300,000 fresh units, and the true optimum by
solving the same constraints on those means. Then estimate each learned
policy's value with ``evaluate_policies`` on 20,000 independent rows and
check whether the 90% interval covers the true value. Writes
benchmarks/results/policy.{md,json}.

    OMP_NUM_THREADS=1 python benchmarks/policy.py [n_seeds] [n_jobs]
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import causal_finder as cf  # noqa: E402
from causal_finder.futures import DRPolicyLearner, PolicyTree, evaluate_policies, solve_assignment  # noqa: E402
from causal_finder.futures.policy import rule_arms  # noqa: E402
from causal_finder.simulate.worlds import NBA_OFFERS, nba_expected_outcomes, nba_nbo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COV = ["age", "log_income", "digital", "products_held"]
COST = {"credit_card": 15.0, "personal_loan": 25.0, "savings_plus": 5.0}
CVEC = np.array([0.0, 15.0, 25.0, 5.0])
QUERIES = {
    "free": cf.Policy("offer", "margin"),
    "budget": cf.Policy("offer", "margin", cost=COST, budget_per_unit=6.0),
    "budget+share": cf.Policy("offer", "margin", cost=COST, budget_per_unit=6.0, max_share={"personal_loan": 0.1}),
}
METHODS = {
    "DRPolicyLearner (DR, boosted final)": lambda: DRPolicyLearner(random_state=0),
    "DRPolicyLearner (DR, linear final)": lambda: DRPolicyLearner(
        cf.estimation.DRLearner(final_model="linear", random_state=0)
    ),
    "DRPolicyLearner (T-learner)": lambda: DRPolicyLearner(cf.estimation.TLearner(random_state=0)),
    "DRPolicyLearner (X-learner)": lambda: DRPolicyLearner(cf.estimation.XLearner(random_state=0)),
    "PolicyTree (depth 2)": lambda: PolicyTree(depth=2, random_state=0),
}
N_TRAIN = N_TEST = 20_000


def _population(hc: float):
    pop = nba_nbo(n=300_000, random_state=99).data.frame[COV]
    return pop, nba_expected_outcomes(pop, hidden_confounding=hc)


def _value(M: pd.DataFrame, arms) -> tuple[float, float]:
    idx = pd.Index(NBA_OFFERS).get_indexer(np.asarray(arms, dtype=object))
    return float(M.to_numpy()[np.arange(len(M)), idx].mean()), float(CVEC[idx].mean())


def optimum(hc: float) -> dict:
    pop, M = _population(hc)
    G = M.to_numpy() - M[["none"]].to_numpy()
    out = {}
    for name, q in QUERIES.items():
        share = np.array([np.inf, np.inf, 0.1, np.inf]) if q.max_share else None
        sol = solve_assignment(G[:60_000], CVEC, q.budget_per_unit, share)
        arms = rule_arms(G, CVEC, sol.budget_price, sol.share_prices, None, 0)
        out[name] = _value(M, np.asarray(NBA_OFFERS, dtype=object)[arms])
    return out


def _relabel(data: cf.CausalData, offset: int) -> cf.CausalData:
    frame = data.frame.set_axis(pd.RangeIndex(offset, offset + len(data)))
    return cf.CausalData(frame, treatment="offer", outcome="margin", covariates=COV, types=data.specs)


def one_seed(args) -> list[dict]:
    seed, hc, methods = args
    warnings.simplefilter("ignore")
    pop, M = _population(hc)
    train = nba_nbo(n=N_TRAIN, random_state=seed, hidden_confounding=hc).data.with_roles(outcome="margin")
    test = _relabel(
        nba_nbo(n=N_TEST, random_state=10_000 + seed, hidden_confounding=hc).data.with_roles(outcome="margin"),
        10_000_000,
    )
    rows = []
    for mname in methods:
        start = time.perf_counter()
        learner = METHODS[mname]().fit(train)
        pols = {}
        for qname, q in QUERIES.items():
            if isinstance(learner, PolicyTree) and q.max_share:
                continue
            pols[qname] = learner.estimate(q)
        fit_seconds = time.perf_counter() - start
        ev = evaluate_policies(test, pols, random_state=seed)
        for qname, res in pols.items():
            v, c = _value(M, res.assign(pop))
            lo, hi = ev.interval(qname, 0.90)
            rows.append(
                {
                    "seed": seed,
                    "hidden_confounding": hc,
                    "method": mname,
                    "query": qname,
                    "true_value": v,
                    "true_cost": c,
                    "estimated_value": ev.value(qname),
                    "covered90": bool(lo <= v <= hi),
                    "fit_seconds": fit_seconds,
                }
            )
    return rows


def main(n_seeds: int = 20, n_jobs: int = 4) -> None:
    start = time.perf_counter()
    jobs = [(s, 0.0, list(METHODS)) for s in range(1, n_seeds + 1)]
    jobs += [(s, 1.0, ["DRPolicyLearner (DR, boosted final)"]) for s in range(1, n_seeds + 1)]
    opt = {0.0: optimum(0.0), 1.0: optimum(1.0)}
    with ProcessPoolExecutor(n_jobs) as pool:
        rows = [r for batch in pool.map(one_seed, jobs) for r in batch]
    df = pd.DataFrame(rows)
    df["optimum"] = [opt[h][q][0] for h, q in zip(df.hidden_confounding, df["query"], strict=True)]
    df["regret"] = df["optimum"] - df["true_value"]
    summary = []
    for (hc, m, q), g in df.groupby(["hidden_confounding", "method", "query"], sort=False):
        r = g["regret"].to_numpy()
        se = r.std(ddof=1) / np.sqrt(len(r))
        summary.append(
            {
                "hidden_confounding": hc,
                "method": m,
                "query": q,
                "optimum": float(g["optimum"].iloc[0]),
                "mean_true_value": float(g["true_value"].mean()),
                "mean_regret": float(r.mean()),
                "regret_ci95": [float(r.mean() - 1.96 * se), float(r.mean() + 1.96 * se)],
                "regret_range90": [float(np.quantile(r, 0.05)), float(np.quantile(r, 0.95))],
                "mean_true_cost": float(g["true_cost"].mean()),
                "coverage90": float(g["covered90"].mean()),
                "n_seeds": len(r),
                "mean_fit_seconds": float(g["fit_seconds"].mean()),
            }
        )
    out = ROOT / "benchmarks" / "results"
    (out / "policy.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=float))
    lines = [
        "# Policy learning in the NBA world",
        "",
        f"{n_seeds} training seeds, {N_TRAIN:,} training and {N_TEST:,} evaluation rows each, outcome `margin`. "
        "Budget 6.0 per unit (offer costs 15, 25, 5); share: personal loans to at most 10%. "
        "Regret is the true optimum minus the learned policy's true value (both from exact conditional means "
        "on 300,000 fresh units); 'coverage' is how often the doubly robust 90% interval on the evaluation "
        f"rows covered the true value. Runtime {time.perf_counter() - start:.0f} s.",
        "",
        "| hidden confounding | method | constraints | optimum | mean regret [95% CI] | 5-95% range of regret "
        "| true cost per unit | coverage (90%) | fit s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['hidden_confounding']:g} | {s['method']} | {s['query']} | {s['optimum']:.2f} | "
            f"{s['mean_regret']:.2f} [{s['regret_ci95'][0]:.2f}, {s['regret_ci95'][1]:.2f}] | "
            f"[{s['regret_range90'][0]:.2f}, {s['regret_range90'][1]:.2f}] | {s['mean_true_cost']:.2f} | "
            f"{s['coverage90']:.2f} | {s['mean_fit_seconds']:.1f} |"
        )
    (out / "policy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
