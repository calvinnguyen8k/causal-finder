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
# Derived from PyCausalSim (tests/test_discovery_known_truth.py).
# Modified for causal-finder: the fit/estimate interface, Graph results, the same data and
# thresholds otherwise, so the audited known answers carry over unchanged.
"""Known-truth tests for causal discovery, carried over from causalsim's audit.

Data are generated from a known graph and each method is checked against what
it can in principle recover: the equivalence class for PC, GES and the hybrid,
the full graph for LiNGAM and NOTEARS under their own assumptions.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.core.exceptions import AssumptionWarning
from causal_finder.discovery import GES, NOTEARS, PC, DirectLiNGAM, Hybrid

CLASS_METHODS = {"pc": PC, "ges": GES, "hybrid": Hybrid}
ALL = {**CLASS_METHODS, "lingam": DirectLiNGAM, "notears": NOTEARS}


def _noise(rng, n, kind):
    return rng.normal(0, 1, n) if kind == "gauss" else rng.uniform(-1.73, 1.73, n)


def _make(name, n=3000, seed=0, kind="gauss", columns=None):
    rng = np.random.default_rng(seed)
    e = lambda: _noise(rng, n, kind)  # noqa: E731
    if name == "chain":
        a = e()
        b = 0.8 * a + e()
        c = 0.8 * b + e()  # noqa: E702
        df, truth = pd.DataFrame({"a": a, "b": b, "c": c}), {("a", "b"), ("b", "c")}
    elif name == "fork":
        a = e()
        b = 0.8 * a + e()
        c = 0.8 * a + e()  # noqa: E702
        df, truth = pd.DataFrame({"a": a, "b": b, "c": c}), {("a", "b"), ("a", "c")}
    elif name == "collider":
        a = e()
        b = e()
        c = 0.8 * a + 0.8 * b + e()  # noqa: E702
        df, truth = pd.DataFrame({"a": a, "b": b, "c": c}), {("a", "c"), ("b", "c")}
    elif name == "diamond":
        a = e()
        b = 0.8 * a + e()
        c = 0.8 * a + e()
        d = 0.7 * b + 0.7 * c + e()  # noqa: E702
        df = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})
        truth = {("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")}
    else:
        df, truth = pd.DataFrame({"a": e(), "b": e(), "c": e()}), set()
    return (df[columns] if columns else df), truth


def _edges(graph):
    """causalsim's encoding: an undirected edge appears in both directions."""
    out = set()
    for e in graph.edges:
        out.add((e.u, e.v))
        if e.type == "--":
            out.add((e.v, e.u))
    return out


def _skeleton(edges):
    return {frozenset(e) for e in edges}


def _directed(graph):
    return {(e.u, e.v) for e in graph.edges if e.type == "->"}


def _undirected(graph):
    return sorted(tuple(sorted((e.u, e.v))) for e in graph.edges if e.type == "--")


def _discover(df, method, target=None, tiers=None, **kw):
    if target is not None:
        tiers = dict(tiers or {})
        tiers[target] = max(tiers.values(), default=0) + 1
    if tiers:
        kw["tiers"] = tiers
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        return ALL[method](**kw).fit(cf.CausalData(df)).estimate().estimate


# ---------------------------------------------------------------------------
# Equivalence-class methods
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", CLASS_METHODS)
@pytest.mark.parametrize("shape", ["chain", "fork"])
def test_chain_and_fork_are_left_undirected(method, shape):
    df, truth = _make(shape)
    graph = _discover(df, method)
    assert _skeleton(_edges(graph)) == _skeleton(truth)
    assert _directed(graph) == set()
    assert len(_undirected(graph)) == 2


@pytest.mark.parametrize("method", CLASS_METHODS)
def test_collider_is_oriented(method):
    df, truth = _make("collider")
    graph = _discover(df, method)
    assert _edges(graph) == truth
    assert _undirected(graph) == []


@pytest.mark.parametrize("method", CLASS_METHODS)
def test_diamond_orients_only_the_collider(method):
    df, truth = _make("diamond")
    graph = _discover(df, method)
    assert _skeleton(_edges(graph)) == _skeleton(truth)
    assert _directed(graph) == {("b", "d"), ("c", "d")}
    assert _undirected(graph) == [("a", "b"), ("a", "c")]


@pytest.mark.parametrize("method", CLASS_METHODS)
def test_unrelated_variables_get_no_edges(method):
    df, _ = _make("empty", seed=3)
    kw = {} if method == "ges" else {"alpha": 0.001}
    assert _edges(_discover(df, method, **kw)) == set()


@pytest.mark.parametrize("method", CLASS_METHODS)
def test_target_is_treated_as_an_outcome(method):
    df, _ = _make("chain")
    graph = _discover(df, method, target="c")
    assert ("b", "c") in _directed(graph)
    assert _undirected(graph) == [("a", "b")]


@pytest.mark.parametrize("method", ["pc", "ges"])
def test_result_does_not_depend_on_column_order(method):
    df, _ = _make("diamond", seed=5)
    forward = _edges(_discover(df, method))
    backward = _edges(_discover(df[["d", "c", "b", "a"]], method))
    assert forward == backward


def _random_dag(d, p, rng):
    order = rng.permutation(d)
    names = [f"v{i}" for i in range(d)]
    parents = {n: set() for n in names}
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < p:
                parents[names[order[b]]].add(names[order[a]])
    return names, order, parents


def _sample(names, order, parents, n, rng):
    X = {}
    for k in order:
        v = names[k]
        X[v] = sum(rng.uniform(0.7, 1.2) * X[p] for p in sorted(parents[v])) + rng.normal(0, 1, n)
    return pd.DataFrame(X)[names]


def _random_cases(count, d=5, p=0.4, n=5000):
    for s in range(count):
        rng = np.random.default_rng(1000 + s)
        names, order, parents = _random_dag(d, p, rng)
        yield names, parents, _sample(names, order, parents, n, rng)


def _true_class(names, parents):
    return cf.DAG(names, [(p, c) for c, ps in parents.items() for p in ps]).to_cpdag()


@pytest.mark.parametrize("method,kw", [("pc", {"alpha": 0.01}), ("ges", {}), ("hybrid", {"alpha": 0.01})])
def test_random_graphs_recover_the_true_equivalence_class(method, kw):
    exact, wrong_marks, wrong_arrows, arrows = 0, 0, 0, 0
    cases = list(_random_cases(12))
    for names, parents, df in cases:
        truth_dag = {(p, c) for c, ps in parents.items() for p in ps}
        truth = _edges(_true_class(names, parents))
        got_graph = _discover(df, method, **kw)
        got = _edges(got_graph)
        exact += got == truth
        wrong_marks += len(got ^ truth)
        arrows += len(_directed(got_graph))
        wrong_arrows += len({a for a in _directed(got_graph) if (a[1], a[0]) in truth_dag})
    assert exact >= 8
    assert wrong_marks / len(cases) <= 1.5
    assert wrong_arrows <= 0.15 * max(arrows, 1)


# ---------------------------------------------------------------------------
# LiNGAM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "shape,columns",
    [("chain", ["c", "b", "a"]), ("fork", ["c", "a", "b"]), ("diamond", ["d", "b", "c", "a"])],
)
@pytest.mark.parametrize("prune", ["adaptive_lasso", "ttest"])
def test_lingam_recovers_direction_from_non_gaussian_noise(shape, columns, prune):
    df, truth = _make(shape, kind="uniform", columns=columns)
    assert _edges(_discover(df, "lingam", prune=prune)) == truth


def test_lingam_warns_when_noise_is_gaussian():
    df, _ = _make("chain", kind="gauss")
    with pytest.warns(AssumptionWarning, match="not identify|cannot identify"):
        res = DirectLiNGAM().fit(cf.CausalData(df)).estimate()
    assert res.estimate.kind == "dag"
    assert res.diagnostics["noise_gaussianity"].status == "warn"


# ---------------------------------------------------------------------------
# NOTEARS
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", ["chain", "fork", "collider", "diamond", "empty"])
def test_notears_recovers_graphs_with_equal_noise_scales(shape):
    df, truth = _make(shape)
    graph = _discover(df, "notears")
    assert _edges(graph) == truth
    assert graph.is_acyclic()


def test_notears_never_returns_a_self_loop_or_cycle():
    for seed in range(4):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(rng.normal(0, 1, (300, 4)), columns=list("wxyz"))
        df["z"] = df["w"] * rng.uniform(0.5, 2) + df["z"]
        graph = _discover(df, "notears")
        assert all(e.u != e.v for e in graph.edges)
        assert graph.kind == "dag"


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def test_meek_rule_one_orients_away_from_a_known_arrow():
    g = cf.PDAG("abc", [("a", "b", "->"), ("b", "c", "--")]).apply_meek_rules()
    assert g.has_edge("b", "c", "->")


def test_equivalence_class_of_a_dag_and_its_extension():
    dag = cf.DAG("abcd", [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
    cpdag = dag.to_cpdag()
    assert _directed(cpdag) == {("b", "d"), ("c", "d")}
    ext = cpdag.consistent_extension()
    assert ext.to_cpdag() == cpdag


def test_bad_inputs_raise_clear_errors():
    df, _ = _make("chain", n=200)
    with pytest.raises(TypeError, match="CausalData"):
        PC().fit(df)
    with pytest.raises(ValueError, match="numeric"):
        PC(ci_test="fisherz").fit(cf.CausalData(df.assign(label=(["x", "y", "z", "w"] * 50))))
    with pytest.raises(ValueError, match="missing values"):
        PC().fit(cf.CausalData(df.assign(a=df["a"].where(df.index > 3))))
    with pytest.raises(ValueError, match="constant"):
        PC().fit(cf.CausalData(df.assign(k=1.0)))
    with pytest.raises(ValueError, match="too few rows"):
        PC().fit(cf.CausalData(df.head(5)))
    with pytest.raises(ValueError, match="at least two"):
        PC().fit(cf.CausalData(df[["a"]]))


# ---------------------------------------------------------------------------
# Background knowledge
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", list(ALL))
def test_tiers_settle_what_the_data_cannot(method):
    df, truth = _make("chain")
    graph = _discover(df, method, tiers={"a": 0, "b": 1, "c": 2})
    assert _edges(graph) == truth
    assert _undirected(graph) == []


def test_tiers_must_name_columns():
    df, _ = _make("chain", n=200)
    with pytest.raises(ValueError, match="not in the data"):
        _discover(df, "pc", tiers={"z": 0})


@pytest.mark.parametrize("method", list(CLASS_METHODS))
def test_declared_outcome_is_never_made_a_cause(method):
    rng = np.random.default_rng(21)
    n = 6000
    s = rng.normal(0, 1, n)
    m = 1.0 * s + rng.normal(0, 1, n)
    y = -1.0 * m + 1.0 * s + rng.normal(0, 1, n)
    df = pd.DataFrame({"s": s, "m": m, "y": y})
    assert abs(np.corrcoef(s, y)[0, 1]) < 0.05
    graph = _discover(df, method, target="y")
    assert not graph.has_edge("y", "m") and not graph.has_edge("y", "s")
    assert graph.has_edge("m", "y")
