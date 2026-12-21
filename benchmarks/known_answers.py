#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (benchmarks/known_answers.py, the discovery part).
# Modified for causal-finder: runs causal-finder's discoverers on the same data
# with the same grading, and compares with causalsim 0.7.0's recorded results.
"""causalsim's known-answer discovery benchmark, rerun on causal-finder.

Same named graphs, same 12 random 5-node graphs (seeds 1000-1011), same
grading. The causalsim 0.7.0 numbers are copied from its
benchmarks/results/known_answers-0.7.0.json. Phase 2 is done only if no
number here is worse than causalsim's.

    python benchmarks/known_answers.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import causal_finder as cf
from causal_finder.discovery import GES, NOTEARS, PC, DirectLiNGAM, Hybrid

OUT = Path(__file__).parent / "results"

CAUSALSIM_070 = {
    "pc": {"exact": 10, "wrong_arrows": 3, "unsupported_arrows": 0, "missing_edges": 1, "extra_edges": 1},
    "ges": {"exact": 11, "wrong_arrows": 0, "unsupported_arrows": 0, "missing_edges": 1, "extra_edges": 1},
    "hybrid": {"exact": 11, "wrong_arrows": 0, "unsupported_arrows": 0, "missing_edges": 1, "extra_edges": 0},
    "lingam": {"exact": 12, "wrong_arrows": 0, "missing_edges": 0, "extra_edges": 0, "self_loops": 0},
    "notears": {"exact": 11, "wrong_arrows": 1, "missing_edges": 1, "extra_edges": 0, "self_loops": 0},
}
HIGHER_IS_BETTER = {"exact"}


def edges_of(graph: cf.Graph) -> set:
    """causalsim's encoding: an undirected edge in both directions."""
    out = set()
    for e in graph.edges:
        out.add((e.u, e.v))
        if e.type == "--":
            out.add((e.v, e.u))
    return out


def dag_edges(parents) -> set:
    return {(p, c) for c, ps in parents.items() for p in ps}


def grade(got, truth_dag, truth_class):
    skel_got = {frozenset(e) for e in got}
    skel_true = {frozenset(e) for e in truth_dag}
    arrows = {e for e in got if (e[1], e[0]) not in got}
    return {
        "exact": got == truth_class,
        "missing_edges": len(skel_true - skel_got),
        "extra_edges": len(skel_got - skel_true),
        "wrong_arrows": sum(1 for a in arrows if (a[1], a[0]) in truth_dag),
        "unsupported_arrows": sum(1 for a in arrows if a in truth_dag and (a[1], a[0]) in truth_class),
        "self_loops": sum(1 for a, b in got if a == b),
    }


def named_graphs(n=3000, seed=0):
    rng = np.random.default_rng(seed)

    def e():
        return rng.normal(0, 1, n)

    out = {}
    a = e()
    b = 0.8 * a + e()
    c = 0.8 * b + e()  # noqa: E702
    out["chain a->b->c"] = (pd.DataFrame({"a": a, "b": b, "c": c}), {"a": [], "b": ["a"], "c": ["b"]})
    a = e()
    b = 0.8 * a + e()
    c = 0.8 * a + e()  # noqa: E702
    out["fork b<-a->c"] = (pd.DataFrame({"a": a, "b": b, "c": c}), {"a": [], "b": ["a"], "c": ["a"]})
    a = e()
    b = e()
    c = 0.8 * a + 0.8 * b + e()  # noqa: E702
    out["collider a->c<-b"] = (pd.DataFrame({"a": a, "b": b, "c": c}), {"a": [], "b": [], "c": ["a", "b"]})
    a = e()
    b = 0.8 * a + e()
    c = 0.8 * a + e()
    d = 0.7 * b + 0.7 * c + e()  # noqa: E702
    out["diamond"] = (
        pd.DataFrame({"a": a, "b": b, "c": c, "d": d}),
        {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]},
    )
    return out


def random_graphs(count=12, d=5, p=0.4, n=5000, noise="gauss"):
    for s in range(count):
        rng = np.random.default_rng(1000 + s)
        order = rng.permutation(d)
        names = [f"v{i}" for i in range(d)]
        parents = {v: [] for v in names}
        for i in range(d):
            for j in range(i + 1, d):
                if rng.random() < p:
                    parents[names[order[j]]].append(names[order[i]])
        X = {}
        for k in order:
            v = names[k]
            eps = rng.normal(0, 1, n) if noise == "gauss" else rng.uniform(-1.73, 1.73, n)
            X[v] = sum(rng.uniform(0.7, 1.2) * X[q] for q in sorted(parents[v])) + eps
        yield names, parents, pd.DataFrame(X)[names]


def true_class(names, parents) -> set:
    return edges_of(cf.DAG(names, [(p, c) for c, ps in parents.items() for p in ps]).to_cpdag())


METHODS = {
    "pc": lambda: PC(alpha=0.01),
    "ges": lambda: GES(),
    "hybrid": lambda: Hybrid(alpha=0.01),
    "lingam": lambda: DirectLiNGAM(prune="ttest", alpha=0.01),
    "lingam_adaptive_lasso": lambda: DirectLiNGAM(),
    "notears": lambda: NOTEARS(),
}


def run() -> dict:
    warnings.simplefilter("ignore")
    result = {"version": cf.__version__, "python": sys.version.split()[0], "discovery": {}}

    def discover(df, method):
        t = time.perf_counter()
        g = METHODS[method]().fit(cf.CausalData(df)).estimate().estimate
        return g, time.perf_counter() - t

    for method in ["pc", "ges", "hybrid"]:
        rows = {}
        for name, (df, parents) in named_graphs().items():
            g, secs = discover(df, method)
            rows[name] = {
                **grade(edges_of(g), dag_edges(parents), true_class(list(parents), parents)),
                "graph": sorted(str(e) for e in g.edges),
                "seconds": round(secs, 3),
            }
        agg = dict.fromkeys(["cases", "exact", "wrong_arrows", "unsupported_arrows", "missing_edges", "extra_edges"], 0)
        for names, parents, df in random_graphs():
            g, _ = discover(df, method)
            r = grade(edges_of(g), dag_edges(parents), true_class(names, parents))
            agg["cases"] += 1
            for k in agg:
                if k != "cases":
                    agg[k] += int(r[k])
        result["discovery"][method] = {"named": rows, "random_5_node": agg}

    for method in ["lingam", "lingam_adaptive_lasso", "notears"]:
        agg = dict.fromkeys(["cases", "exact", "wrong_arrows", "missing_edges", "extra_edges", "self_loops"], 0)
        for _, parents, df in random_graphs(noise="uniform"):
            g, _ = discover(df, method)
            truth = dag_edges(parents)
            r = grade(edges_of(g), truth, truth)
            agg["cases"] += 1
            for k in agg:
                if k != "cases":
                    agg[k] += int(r[k])
        result["discovery"][method] = {"random_5_node_uniform": agg}
    return result


def report(result: dict) -> str:
    lines = [
        "# causalsim's known-answer discovery benchmark on causal-finder",
        "",
        f"causal-finder {result['version']}, Python {result['python']}. causalsim 0.7.0 numbers are from its "
        "recorded results. A regression is any number worse than causalsim's.",
        "",
        "## Named graphs (Gaussian, n = 3,000)",
        "",
        "| Graph | Method | Learned graph | Exact |",
        "|---|---|---|---|",
    ]
    for name in result["discovery"]["pc"]["named"]:
        for m in ["pc", "ges", "hybrid"]:
            row = result["discovery"][m]["named"][name]
            lines.append(f"| {name} | {m.upper()} | {', '.join(row['graph'])} | {'yes' if row['exact'] else 'NO'} |")
    lines += [
        "",
        "## 12 random 5-node graphs",
        "",
        "| Method | Measure | causalsim 0.7.0 | causal-finder | |",
        "|---|---|---|---|---|",
    ]
    regressions = 0
    for m, ref in CAUSALSIM_070.items():
        key = "random_5_node" if m in ("pc", "ges", "hybrid") else "random_5_node_uniform"
        got = result["discovery"][m][key]
        for k, v in ref.items():
            worse = got[k] < v if k in HIGHER_IS_BETTER else got[k] > v
            better = got[k] > v if k in HIGHER_IS_BETTER else got[k] < v
            regressions += worse
            flag = "regression" if worse else ("better" if better else "same")
            lines.append(f"| {m.upper()} | {k.replace('_', ' ')} | {v} | {got[k]} | {flag} |")
    got = result["discovery"]["lingam_adaptive_lasso"]["random_5_node_uniform"]
    lines += [
        "",
        "DirectLiNGAM with causal-finder's default adaptive-lasso pruning (causalsim used t-tests): "
        + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in got.items() if k != "cases")
        + " (of 12).",
        "",
        f"**Regressions: {regressions}.**",
        "",
    ]
    if result["discovery"]["pc"]["random_5_node"]["unsupported_arrows"] > CAUSALSIM_070["pc"]["unsupported_arrows"]:
        lines += [
            'PC\'s unsupported arrow comes from its collider rule, `"majority"` by default after 0.2.0 '
            '(causalsim and causal-finder up to 0.2.0 used "standard"). On the random graph with seed 1011 '
            "both rules miss the edge v1 - v3, which leaves v3 - v4 open to orientation. The standard rule "
            "points it the wrong way (v4 -> v3, a wrong arrow); the majority rule points it the true way "
            "(v3 -> v4), but the true class leaves it undirected, so it counts as unsupported. Wrong arrows "
            "fall from 3 to 2. Across a larger grid the majority rule is closer to the truth: see "
            "pc_collider_rules.md.",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    res = run()
    OUT.mkdir(exist_ok=True)
    (OUT / "known_answers.json").write_text(json.dumps(res, indent=1))
    text = report(res)
    (OUT / "known_answers.md").write_text(text)
    print(text)
