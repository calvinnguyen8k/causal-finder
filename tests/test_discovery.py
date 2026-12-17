"""Discovery: building blocks, mixed types, background knowledge, time series, ensembles and the interface."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import clone

import causal_finder as cf
from causal_finder.core.exceptions import AssumptionWarning, NotFittedError
from causal_finder.discovery import (
    GES,
    NOTEARS,
    PC,
    BootstrapEnsemble,
    DirectLiNGAM,
    Granger,
    Hybrid,
    ICALiNGAM,
    VARLiNGAM,
)
from causal_finder.discovery._common import prepare
from causal_finder.discovery.ci_tests import FisherZ, GSquared, MixedLRT
from causal_finder.discovery.granger import lag_matrices
from causal_finder.discovery.scores import BDeu, GaussianBIC
from causal_finder.evaluate import graph_metrics, score
from causal_finder.simulate import Linear, TemporalSCM, Uniform, linear_gaussian_scm, random_dag, random_scm


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        yield


# --------------------------------------------------------------------------- core graph pieces
def test_meek_rule_four_uses_knowledge_oriented_edges():
    # a adjacent to b, c, d; d -> c -> b; d and b not adjacent  =>  a -> b
    g = cf.PDAG("abcd", [("a", "b", "--"), ("a", "c", "--"), ("a", "d", "--"), ("d", "c", "->"), ("c", "b", "->")])
    assert g.apply_meek_rules().has_edge("a", "b", "->")


def test_meek_rules_never_close_a_cycle_on_inconsistent_input():
    g = cf.PDAG("abc", [("a", "b", "->"), ("b", "c", "--"), ("c", "a", "->")])
    out = g.apply_meek_rules()
    assert out.is_acyclic()


def test_consistent_extension_exists_only_for_extendable_pdags():
    cycle = cf.PDAG("abcd", [("a", "b", "--"), ("b", "c", "--"), ("c", "d", "--"), ("d", "a", "--")])
    assert cycle.consistent_extension() is None
    chain = cf.PDAG("abc", [("a", "b", "--"), ("b", "c", "--")])
    ext = chain.consistent_extension()
    assert ext.kind == "dag" and ext.to_cpdag() == chain


# --------------------------------------------------------------------------- CI tests and scores
def _prep(df, types=None):
    return prepare(cf.CausalData(df, types=types))


@pytest.mark.parametrize("kind", ["fisherz", "gsq", "mixed_cc", "mixed_dc", "mixed_dd"])
def test_ci_tests_are_calibrated_under_independence(kind):
    """p-values of a true independence are uniform: about alpha of them fall below alpha."""
    rng = np.random.default_rng(1)
    pvals = []
    for _ in range(300):
        n = 400
        z = rng.normal(size=n)
        if kind in ("fisherz", "mixed_cc"):
            x, y = z + rng.normal(size=n), z + rng.normal(size=n)
        elif kind == "mixed_dc":
            x, y = (z + rng.normal(size=n) > 0).astype(int) + (z > 1), z + rng.normal(size=n)
        else:
            x, y = (z + rng.normal(size=n) > 0).astype(int), (z + rng.normal(size=n) > 0.5).astype(int)
        if kind == "gsq":
            zc = (z > 0).astype(int)
            df = pd.DataFrame(
                {"x": (zc + rng.random(n) > 0.8).astype(int), "y": (zc + rng.random(n) > 0.8).astype(int), "z": zc}
            )
            p = GSquared(_prep(df)).pvalue(0, 1, (2,))
        else:
            df = pd.DataFrame({"x": x, "y": y, "z": z})
            types = {"x": "categorical"} if kind == "mixed_dc" else None
            test = FisherZ if kind == "fisherz" else MixedLRT
            p = test(_prep(df, types)).pvalue(0, 1, (2,))
        pvals.append(p)
    pvals = np.array(pvals)
    assert 0.02 <= np.mean(pvals < 0.05) <= 0.10
    assert stats.kstest(pvals, "uniform").pvalue > 0.001


def test_ci_tests_detect_dependence():
    rng = np.random.default_rng(2)
    n = 500
    x = rng.normal(size=n)
    y = 0.4 * x + rng.normal(size=n)
    c = (x + rng.normal(size=n) > 0).astype(int)
    df = pd.DataFrame({"x": x, "y": y, "c": c, "k": np.where(y > 0.5, "hi", np.where(y < -0.5, "lo", "mid"))})
    prep = _prep(df)
    m = MixedLRT(prep)
    assert FisherZ(_prep(df[["x", "y"]])).pvalue(0, 1) < 1e-6
    assert m.pvalue(0, 2) < 1e-6  # continuous and binary
    assert m.pvalue(1, 3) < 1e-6  # categorical made from y


@pytest.mark.parametrize("score_cls", [GaussianBIC, BDeu])
def test_scores_are_score_equivalent(score_cls):
    rng = np.random.default_rng(3)
    n = 2000
    a = rng.normal(size=n)
    b = 0.8 * a + rng.normal(size=n)
    c = 0.8 * b + rng.normal(size=n)
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    if score_cls is BDeu:
        df = (df > 0).astype(int)
    sc = score_cls(_prep(df))

    def total(parents):
        return sum(sc.local(i, ps) for i, ps in parents.items())

    chain = total({0: (), 1: (0,), 2: (1,)})
    reverse = total({0: (1,), 1: (2,), 2: ()})
    collider = total({0: (), 1: (0, 2), 2: ()})
    assert chain == pytest.approx(reverse, rel=1e-9)
    assert collider < chain


# --------------------------------------------------------------------------- mixed and categorical data
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mixed_type_data_recover_the_skeleton(seed):
    dag = random_dag(7, 2.0, random_state=seed)
    scm = random_scm(dag, kinds={"continuous": 0.5, "binary": 0.25, "categorical": 0.25}, random_state=seed)
    ds = cf.simulate.simulate(scm, 4000, random_state=seed + 10)
    for method in (PC(alpha=0.01), GES()):
        res = method.fit(ds.data).estimate()
        m = score(res, ds.truth)
        assert m["adjacency_f1"] >= 0.85, (type(method).__name__, m)
    assert PC().fit(ds.data).ci_test_ == "mixed"


def test_categorical_data_use_g_squared_and_bdeu():
    dag = random_dag(6, 2.0, random_state=7)
    scm = random_scm(dag, kinds={"categorical": 0.5, "binary": 0.5}, random_state=7)
    ds = cf.simulate.simulate(scm, 5000, random_state=8)
    pc = PC(alpha=0.01).fit(ds.data)
    ges = GES().fit(ds.data)
    assert pc.ci_test_ == "gsq" and ges.score_ == "bdeu"
    for m in (pc, ges):
        assert score(m.estimate(), ds.truth)["adjacency_f1"] >= 0.8


def test_linear_methods_refuse_unordered_categories():
    df = pd.DataFrame({"x": np.arange(30.0), "k": ["a", "b", "c"] * 10})
    for m in (DirectLiNGAM(), NOTEARS()):
        with pytest.raises(ValueError, match="categorical"):
            m.fit(cf.CausalData(df))


# --------------------------------------------------------------------------- background knowledge
def _chain_data(n=3000, seed=0, weak=0.8):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = weak * a + rng.normal(size=n)
    c = 0.8 * b + rng.normal(size=n)
    return cf.CausalData(pd.DataFrame({"a": a, "b": b, "c": c}))


@pytest.mark.parametrize("method", [PC, GES, Hybrid, DirectLiNGAM])
def test_required_edges_are_kept_and_oriented(method):
    data = _chain_data(weak=0.0)  # a has no effect on b in the data
    g = method(required=[("a", "b")]).fit(data).estimate().estimate
    assert g.has_edge("a", "b", "->")


@pytest.mark.parametrize("method", [PC, GES, Hybrid, DirectLiNGAM, NOTEARS])
def test_forbidden_adjacency_is_absent(method):
    data = _chain_data()
    g = method(forbidden=[("a", "b"), ("b", "a")]).fit(data).estimate().estimate
    assert not g.adjacent("a", "b")


def test_inconsistent_knowledge_is_refused():
    data = _chain_data(n=200)
    with pytest.raises(ValueError, match="both required and forbidden"):
        PC(required=[("b", "a")], tiers={"a": 0, "b": 1}).fit(data)
    with pytest.raises(ValueError, match="are required"):
        PC(required=[("a", "b"), ("b", "a")]).fit(data)
    with pytest.raises(ValueError, match="not in the data"):
        GES(forbidden=[("a", "zz")]).fit(data)


# --------------------------------------------------------------------------- time series
def _temporal(contemporaneous=0.0, n=60, steps=80, seed=1):
    noise = Uniform(-1.7, 1.7)
    mech = {
        "x": Linear({"x[t-1]": 0.5}, noise=noise),
        "y": Linear({"x[t-1]": 0.8, "y[t-1]": 0.4}, noise=noise),
        "z": Linear({"y[t-1]": 0.6, "z[t-1]": 0.3, **({"y": contemporaneous} if contemporaneous else {})}, noise=noise),
    }
    m = TemporalSCM(mech, init={"x": 0.0, "y": 0.0, "z": 0.0})
    td = m.simulate(n=n, n_steps=steps, random_state=seed)
    return m.graph, cf.CausalData(td.frame, unit="unit", time="time")


def test_lag_matrices_never_cross_units():
    frame = pd.DataFrame({"u": [0, 0, 0, 1, 1, 1], "t": [2, 0, 1, 0, 1, 2], "x": [2.0, 0, 1, 10, 11, 12]})
    Y, (L1,) = lag_matrices(cf.CausalData(frame, unit="u", time="t"), ["x"], 1, min_rows=0)
    assert Y.ravel().tolist() == [1, 2, 11, 12]
    assert L1.ravel().tolist() == [0, 1, 10, 11]


def test_granger_recovers_a_lagged_graph():
    truth, data = _temporal()
    res = Granger(lags=1, alpha=0.01).fit(data).estimate()
    assert res.represents == "time"
    assert res.estimate == truth


def test_varlingam_recovers_lagged_and_contemporaneous_effects():
    truth, data = _temporal(contemporaneous=0.7)
    res = VARLiNGAM(lags=1).fit(data).estimate()
    assert res.estimate == truth


# --------------------------------------------------------------------------- ensembles
def test_bootstrap_ensemble_reports_edge_frequencies():
    dag = random_dag(5, 2.0, random_state=3)
    ds = cf.simulate.simulate(linear_gaussian_scm(dag, random_state=3), 2000, random_state=4)
    res = BootstrapEnsemble(PC(alpha=0.01), n_bootstrap=20, random_state=0).fit(ds.data).estimate()
    assert res.edge_confidence and all(0 < f <= 1 for f in res.edge_confidence.values())
    assert res.represents == "cpdag"
    single = PC(alpha=0.01).fit(ds.data).estimate()
    assert score(res, ds.truth)["shd"] <= score(single, ds.truth)["shd"]
    true_pairs = {frozenset((e.u, e.v)) for e in dag.edges}
    table = BootstrapEnsemble(PC(alpha=0.01), n_bootstrap=20, random_state=0).fit(ds.data).edge_frequencies_
    strong = table[table.adjacency_frequency >= 0.9]
    assert {frozenset((u, v)) for u, v in zip(strong.u, strong.v, strict=True)} <= true_pairs
    weak = table[table.adjacency_frequency <= 0.2]
    assert len(weak) > 0  # unstable edges are visible as such
    json.loads(res.to_json())


def test_bootstrap_ensemble_is_reproducible_and_resamples_panels_by_unit():
    _, data = _temporal(n=20, steps=40)
    a = BootstrapEnsemble(Granger(lags=1), n_bootstrap=5, random_state=1).fit(data).estimate()
    b = BootstrapEnsemble(Granger(lags=1), n_bootstrap=5, random_state=1).fit(data).estimate()
    assert a.edge_confidence == b.edge_confidence
    assert a.represents == "time"


# --------------------------------------------------------------------------- interface
ALL_METHODS = [PC(), GES(), Hybrid(), DirectLiNGAM(), ICALiNGAM(random_state=0), NOTEARS()]


@pytest.mark.parametrize("method", ALL_METHODS, ids=lambda m: type(m).__name__)
def test_interface(method):
    data = _chain_data(n=500)
    with pytest.raises(NotFittedError):
        clone(method).estimate()
    m = clone(method).fit(data)
    res = m.estimate()
    assert isinstance(res, cf.GraphResult)
    assert res.represents in ("cpdag", "dag")
    assert res.provenance.n_rows == 500
    assert "uncertainty" in res.diagnostics
    assert any("sufficiency" in a.name for a in res.assumptions)
    json.loads(res.to_json())
    with pytest.raises(TypeError):
        m.estimate(cf.ATE("a", "c"))
    assert clone(method).get_params() == method.get_params()


def test_cpdag_results_are_scored_against_the_true_class_even_when_fully_directed():
    from causal_finder.simulate import SCM

    # a collider then a chain: the whole equivalence class is one DAG
    scm = SCM({"a": Linear({}), "b": Linear({}), "c": Linear({"a": 0.8, "b": 0.8}), "d": Linear({"c": 0.8})})
    ds = cf.simulate.simulate(scm, 3000, random_state=1)
    res = PC(alpha=0.01).fit(ds.data).estimate()
    assert res.estimate.kind == "dag"
    assert score(res, ds.truth)["shd"] == 0
    assert graph_metrics(res.estimate, ds.truth.graph.to_cpdag())["shd"] == 0


@pytest.mark.parametrize("seed", range(15))
def test_equivalence_class_round_trips_on_random_dags(seed):
    """CPDAG -> consistent extension -> CPDAG is the identity, and the internal builder matches the core one."""
    from causal_finder.discovery._pdag import cpdag_from_parents

    dag = random_dag(9, 3.0, random_state=seed)
    cpdag = dag.to_cpdag()
    ext = cpdag.consistent_extension()
    assert ext is not None and ext.to_cpdag() == cpdag
    names = list(dag.nodes)
    parents = {names.index(v): {names.index(p) for p in dag.parents(v)} for v in names}
    assert cpdag_from_parents(len(names), parents).to_pdag(names) == cpdag
