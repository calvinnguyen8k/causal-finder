"""Failure modes of the discovery methods, pinned down on data where the cause of failure is known.

These tests document what goes wrong and how it shows up, so a change that
silently alters the behaviour is caught. docs/discovery.md describes each one.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.core.exceptions import AssumptionWarning
from causal_finder.discovery import GES, NOTEARS, PC, DirectLiNGAM, Granger
from causal_finder.evaluate import graph_metrics
from causal_finder.simulate import SCM, Linear, TemporalSCM, linear_gaussian_scm, random_dag
from causal_finder.simulate.mechanisms import Custom, Gaussian, Uniform


def _standardised_shuffled(ds, seed):
    """Equal marginal scales and a random column order remove two shortcuts real data do not offer."""
    frame = ds.data.frame
    cols = list(frame.columns)
    np.random.default_rng(seed).shuffle(cols)
    return cf.CausalData(((frame - frame.mean()) / frame.std())[cols])


def _temporal_with_contemporaneous_effect():
    noise = Uniform(-1.7, 1.7)
    m = TemporalSCM(
        {
            "x": Linear({"x[t-1]": 0.5}, noise=noise),
            "y": Linear({"x[t-1]": 0.8, "y[t-1]": 0.4}, noise=noise),
            "z": Linear({"y[t-1]": 0.6, "z[t-1]": 0.3, "y": 0.7}, noise=noise),
        },
        init={"x": 0.0, "y": 0.0, "z": 0.0},
    )
    td = m.simulate(n=60, n_steps=80, random_state=1)
    return m.graph, cf.CausalData(td.frame, unit="unit", time="time")


def _arrow_accuracy(est, dag):
    """Share of the estimate's adjacencies that are true edges pointing the true way."""
    true = {(e.u, e.v) for e in dag.edges}
    adj = [(e.u, e.v) for e in est.edges if frozenset((e.u, e.v)) in {frozenset(t) for t in true}]
    return sum(a in true for a in adj), len(adj)


def test_lingam_directions_are_arbitrary_with_gaussian_noise_and_it_says_so():
    right = {"gaussian": [0, 0], "uniform": [0, 0]}
    warned = {"gaussian": 0, "uniform": 0}
    for seed in range(8):
        dag = random_dag(6, 2.0, random_state=seed)
        for noise in right:
            ds = cf.simulate.simulate(
                linear_gaussian_scm(dag, noise=noise, random_state=seed), 3000, random_state=50 + seed
            )
            data = _standardised_shuffled(ds, seed)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = DirectLiNGAM().fit(data).estimate()
            warned[noise] += any(issubclass(x.category, AssumptionWarning) for x in w)
            ok, total = _arrow_accuracy(res.estimate, dag)
            right[noise][0] += ok
            right[noise][1] += total
    acc = {k: v[0] / v[1] for k, v in right.items()}
    assert acc["uniform"] >= 0.95
    assert acc["gaussian"] <= 0.85
    assert warned["gaussian"] == 8 and warned["uniform"] == 0


@pytest.mark.parametrize("method", [PC(alpha=0.01), GES()], ids=["PC", "GES"])
def test_hidden_confounder_produces_a_spurious_adjacency(method):
    """x <- h -> y with h unmeasured: x and y look directly connected. Nothing in the data can say otherwise."""
    scm = SCM(
        {"h": Linear({}), "x": Linear({"h": 1.0}), "y": Linear({"h": 1.0}), "z": Linear({"y": 0.8})}, hidden=("h",)
    )
    ds = cf.simulate.simulate(scm, 4000, random_state=0)
    g = method.fit(ds.data).estimate().estimate
    assert g.adjacent("x", "y")
    assert ds.truth.admg.has_edge("x", "y", "<->")


def test_purely_non_linear_dependence_is_invisible_to_linear_tests():
    """y = x^2 with symmetric x has zero correlation, so Fisher-z (and the linear scores) miss the edge."""
    scm = SCM(
        {"x": Linear({}, noise=Uniform(-2, 2)), "y": Custom(lambda pa, u: pa["x"] ** 2 + u, ["x"], noise=Gaussian(0.3))}
    )
    ds = cf.simulate.simulate(scm, 3000, random_state=0)
    for m in (PC(alpha=0.01), GES()):
        assert not m.fit(ds.data).estimate().estimate.adjacent("x", "y")


def test_notears_directions_follow_variable_scale():
    """Rescaling one column changes NOTEARS's answer on raw data; PC's equivalence class does not change."""
    rng = np.random.default_rng(0)
    n = 3000
    a = rng.normal(size=n)
    b = 0.8 * a + rng.normal(size=n)
    raw = pd.DataFrame({"a": a, "b": b})
    rescaled = raw.assign(a=raw["a"] * 10)
    g1 = NOTEARS().fit(cf.CausalData(raw)).estimate().estimate
    g2 = NOTEARS(w_threshold=0.05).fit(cf.CausalData(rescaled)).estimate().estimate
    assert g1.has_edge("a", "b") and g2.has_edge("b", "a")
    assert PC().fit(cf.CausalData(raw)).graph_ == PC().fit(cf.CausalData(rescaled)).graph_


def test_granger_turns_a_within_step_effect_into_spurious_lagged_edges():
    truth, data = _temporal_with_contemporaneous_effect()
    g = Granger(lags=1, alpha=0.01).fit(data).estimate().estimate
    assert ("x", 1) in g.parents("z")  # x -> y -> z within a step looks like x(t-1) -> z(t)
    assert ("x", 1) not in truth.parents("z")


def test_small_samples_miss_weak_edges_rather_than_invent_strong_ones():
    dag = random_dag(8, 2.0, random_state=11)
    scm = linear_gaussian_scm(dag, coef_range=(0.1, 0.3), random_state=11)
    small = cf.simulate.simulate(scm, 150, random_state=1)
    m = graph_metrics(PC(alpha=0.01).fit(small.data).estimate().estimate, dag.to_cpdag())
    assert m["adjacency_recall"] < 0.6
    assert m["adjacency_precision"] >= 0.75
