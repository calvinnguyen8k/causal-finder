import numpy as np
import pandas as pd
import pytest
from scipy import special

from causal_finder.core.exceptions import GraphError
from causal_finder.simulate import (
    SCM,
    Additive,
    Bernoulli,
    Categorical,
    Custom,
    Deterministic,
    Gaussian,
    Linear,
    Poisson,
    Threshold,
    Uniform01,
    WeibullTime,
)


def simple():
    return SCM(
        {
            "z": Linear(),
            "t": Threshold({"z": 1.0}),
            "m": Linear({"t": 2.0}),
            "y": Linear({"m": 1.5, "z": 1.0}),
        }
    )


def test_graph_is_read_from_mechanisms():
    s = simple()
    assert s.graph.parents("y") == {"m", "z"} and s.graph.parents("t") == {"z"}
    assert s.nodes.index("z") < s.nodes.index("t") < s.nodes.index("m") < s.nodes.index("y")


def test_unknown_parent_and_cycles_are_errors():
    with pytest.raises(KeyError):
        SCM({"y": Linear({"x": 1.0})})
    with pytest.raises(GraphError):
        SCM({"a": Linear({"b": 1.0}), "b": Linear({"a": 1.0})})
    with pytest.raises(ValueError, match="TemporalSCM"):
        SCM({"a": Linear({"a[t-1]": 1.0})})


def test_same_noise_same_values_and_determinism():
    s = simple()
    noise = s.sample_noise(100, random_state=1)
    a, b = s.evaluate(noise), s.evaluate(noise)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert s.sample(50, random_state=3).equals(s.sample(50, random_state=3))


def test_do_consistency_observed_value_returns_observed_outcome():
    """do(T = observed T) leaves every unit exactly as it was (counterfactual consistency)."""
    s = simple()
    noise = s.sample_noise(500, random_state=2)
    f = s.evaluate(noise)
    cf = s.do(t=f["t"]).evaluate(noise)
    for k in f:
        assert np.array_equal(f[k], cf[k])


def test_intervention_on_non_ancestor_changes_nothing_upstream():
    s = simple()
    noise = s.sample_noise(300, random_state=4)
    f = s.evaluate(noise)
    cf = s.do(y=10.0).evaluate(noise)
    for k in ("z", "t", "m"):
        assert np.array_equal(f[k], cf[k])


def test_counterfactual_matches_hand_computation():
    s = simple()
    noise = s.sample_noise(200, random_state=5)
    f = s.evaluate(noise)
    cf = s.do(t=1).evaluate(noise)
    # y = 1.5 * m + z + u_y, m = 2 t + u_m, so y(1) - y(observed) = 1.5 * 2 * (1 - t)
    assert np.allclose(cf["y"] - f["y"], 3.0 * (1 - f["t"]))


def test_shift_cut_policy_replace():
    s = simple()
    noise = s.sample_noise(200, random_state=6)
    f = s.evaluate(noise)
    assert np.allclose(s.shift(m=1.0).evaluate(noise)["y"] - f["y"], 1.5)
    cut = s.cut("z", "y", value=0.0)
    assert not cut.intervened_graph().has_edge("z", "y")
    assert np.allclose(cut.evaluate(noise)["y"], f["y"] - f["z"])
    pol = s.policy("t", lambda v, rng: (v["z"] > 0).astype(int), parents=["z"])
    assert np.array_equal(pol.evaluate(noise)["t"], (f["z"] > 0).astype(int))
    assert pol.intervened_graph().parents("t") == {"z"}
    r = s.replace("y", Linear({"m": 0.0}))
    assert r.graph.parents("y") == {"m"}
    assert s.reset().interventions == {} and s.do(t=1).interventions


def test_original_model_is_not_mutated():
    s = simple()
    s.do(t=1)
    s.shift(m=2.0)
    assert s.interventions == {}


def test_threshold_probability_is_logistic(rng):
    s = SCM({"x": Linear(), "b": Threshold({"x": 1.2}, intercept=-0.5)})
    noise = s.sample_noise(400_000, rng)
    v = s.evaluate(noise)
    bins = np.digitize(v["x"], [-1, 0, 1])
    for k in range(4):
        sel = bins == k
        p_hat = v["b"][sel].mean()
        p = special.expit(-0.5 + 1.2 * v["x"][sel]).mean()
        assert abs(p_hat - p) < 4 * np.sqrt(p * (1 - p) / sel.sum())


def test_categorical_frequencies_and_labels(rng):
    s = SCM({"c": Categorical.from_probs(("a", "b", "c"), (0.2, 0.3, 0.5))})
    df = s.sample(200_000, rng)
    freq = df["c"].value_counts(normalize=True)
    assert freq["a"] == pytest.approx(0.2, abs=0.005) and freq["c"] == pytest.approx(0.5, abs=0.005)
    assert isinstance(df["c"].dtype, pd.CategoricalDtype)


def test_categorical_parent_coefficients_and_do_by_label(rng):
    s = SCM(
        {
            "seg": Categorical.from_probs(("x", "y"), (0.5, 0.5)),
            "out": Linear({"seg": {"y": 3.0}}, noise=Gaussian(0.01)),
        }
    )
    noise = s.sample_noise(1000, rng)
    v = s.do(seg="y").evaluate(noise)
    assert np.allclose(v["out"], 3.0, atol=0.1)
    with pytest.raises(ValueError, match="no level"):
        s.do(seg="z")
    with pytest.raises(ValueError, match="no levels"):
        SCM({"seg": Categorical.from_probs(("x", "y"), (0.5, 0.5)), "o": Linear({"seg": {"q": 1.0}})})


def test_poisson_mean(rng):
    s = SCM({"k": Poisson(intercept=np.log(3.0))})
    assert s.sample(200_000, rng)["k"].mean() == pytest.approx(3.0, abs=0.03)


def test_weibull_survival_matches_formula(rng):
    m = WeibullTime(scale=0.05, shape=1.3)
    s = SCM({"t": m})
    times = s.sample(200_000, rng)["t"].to_numpy()
    for h in (3.0, 6.0, 12.0):
        assert np.mean(times > h) == pytest.approx(np.exp(-0.05 * h**1.3), abs=0.005)


def test_weibull_hazard_ratio_is_exp_coef(rng):
    s = SCM({"g": Bernoulli(0.5), "t": WeibullTime({"g": np.log(2.0)}, scale=0.1, shape=1.0)})
    noise = s.sample_noise(200_000, rng)
    t1 = s.do(g=1).evaluate(noise)["t"]
    t0 = s.do(g=0).evaluate(noise)["t"]
    # exponential times: same uniform noise means T(1) = T(0) / 2 exactly
    assert np.allclose(t1, t0 / 2.0)


def test_additive_custom_deterministic():
    s = SCM(
        {
            "x": Custom(lambda pa, u: 2.0 * u, parents=(), noise=Uniform01()),
            "y": Additive(lambda pa: np.sin(pa["x"]), parents=["x"], noise=Gaussian(0.0)),
            "z": Deterministic(lambda pa: pa["x"] + pa["y"], parents=["x", "y"]),
        }
    )
    v = s.evaluate(s.sample_noise(100, 0))
    assert np.allclose(v["z"], v["x"] + np.sin(v["x"]))


def test_hidden_nodes_are_dropped_from_sample():
    s = SCM({"u": Linear(), "x": Linear({"u": 1.0})}, hidden=["u"])
    assert list(s.sample(10, 0, hidden=False).columns) == ["x"]
    with pytest.raises(KeyError):
        SCM({"x": Linear()}, hidden=["nope"])
