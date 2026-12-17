"""Invariants that must hold for any model (property-based)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import causal_finder as cf
from causal_finder.simulate import random_dag, random_scm

models = st.builds(
    lambda n, deg, seed, nl: (
        random_scm(
            random_dag(n, deg, random_state=seed),
            kinds={"continuous": 0.5, "binary": 0.2, "categorical": 0.15, "count": 0.15},
            nonlinear=nl,
            random_state=seed,
        ),
        seed,
    ),
    n=st.integers(2, 7),
    deg=st.floats(0.5, 3.0),
    seed=st.integers(0, 10_000),
    nl=st.floats(0, 1),
)


@settings(max_examples=40, deadline=None)
@given(models)
def test_do_observed_values_is_a_no_op(model):
    scm, seed = model
    noise = scm.sample_noise(64, seed)
    f = scm.evaluate(noise)
    node = scm.nodes[seed % len(scm.nodes)]
    cf_vals = scm._do_codes({node: f[node]}).evaluate(noise)
    for k in f:
        assert np.array_equal(f[k], cf_vals[k])


@settings(max_examples=40, deadline=None)
@given(models)
def test_interventions_only_move_descendants(model):
    scm, seed = model
    noise = scm.sample_noise(64, seed)
    f = scm.evaluate(noise)
    node = scm.nodes[seed % len(scm.nodes)]
    value = 1 if scm.specs[node].kind.is_discrete else 2.5
    after = scm._do_codes({node: np.full(64, value)}).evaluate(noise)
    for k in scm.nodes:
        if k != node and k not in scm.graph.descendants(node):
            assert np.array_equal(f[k], after[k])


@settings(max_examples=25, deadline=None)
@given(models)
def test_sampled_kinds_match_specs(model):
    scm, seed = model
    df = scm.sample(200, seed)
    for v, spec in scm.specs.items():
        col = df[v]
        if spec.kind.value == "binary":
            assert set(np.unique(col)) <= {0, 1}
        elif spec.kind.value == "categorical":
            assert set(col.cat.categories) == set(spec.levels)
        elif spec.kind.value == "count":
            assert (col >= 0).all()
        else:
            assert np.isfinite(col).all()


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 1000))
def test_identical_scenarios_have_zero_effect(seed):
    from causal_finder.simulate import Gaussian, Linear, TemporalSCM

    m = TemporalSCM({"x": Linear({"x[t-1]": 0.5}), "y": Linear({"x": 1.0, "y[t-1]": 0.3}, noise=Gaussian(2.0))})
    ds = m.simulate(20, 10, random_state=seed)
    s = cf.Scenario("a").at(3, x=1.0)
    assert np.all(ds.scenario_effect(s, cf.Scenario("b").at(3, x=1.0), "y") == 0.0)
