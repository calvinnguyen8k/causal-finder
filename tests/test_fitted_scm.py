"""FittedSCM: unit counterfactuals against the stored truth of simulated worlds.

- Additive-noise worlds: points match the truth (linear, cross-fitted or not; non-linear with "auto").
- Misspecification is reported: a linear mechanism for a non-linear one, noise that grows with a parent.
- Invariants: do(observed values) returns the observed outcome; intervening on a non-ancestor changes nothing.
- Binary outcomes: under the threshold noise model the counterfactual probability equals the true posterior
  probability; without it, bounds contain the truth, including in a world whose noise is not a threshold.
- Categorical variables: Gumbel-max posterior; a discrete mediator needs a noise model.
"""

import json
import warnings

import numpy as np
import pytest
from scipy import special

import causal_finder as cf
from causal_finder.core.exceptions import AssumptionWarning, GraphError, NotIdentified
from causal_finder.counterfactual.fitted_scm import _binary_bounds, _gumbel_posterior
from causal_finder.simulate.mechanisms import Additive, Categorical, Custom, Gaussian, Linear, Threshold, Uniform01


def fit(ds, **kw):
    kw.setdefault("random_state", 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        return cf.counterfactual.FittedSCM(ds.graph, **kw).fit(ds.data)


def quiet(m, q):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        return m.estimate(q)


LINEAR = cf.simulate.SCM(
    {
        "z": Linear(),
        "x": Linear({"z": 1.0}),
        "m": Linear({"x": 0.7, "z": 0.4}, noise=Gaussian(0.5)),
        "y": Linear({"m": 1.5, "z": -1.0, "x": 0.3}),
    }
)


@pytest.mark.parametrize("n_folds", [5, None])
def test_linear_counterfactuals_match_truth(n_folds):
    ds = cf.simulate.simulate(LINEAR, 3000, random_state=1)
    m = fit(ds, mechanisms="linear", n_folds=n_folds)
    q = cf.Counterfactual(do={"x": 2.0}, outcome=["m", "y"], units=list(range(300)))
    res = m.estimate(q)
    truth = ds.truth.counterfactual(q)
    assert res.bounds is None and res.uncertainty is None
    assert list(res.estimate.columns) == ["m", "y"]
    np.testing.assert_allclose(res.estimate.to_numpy(), truth.to_numpy(), atol=0.15)
    assert res.diagnostics["mechanism_fit"].status == "pass"
    assert res.diagnostics["noise_independence"].status == "pass"
    assert res.diagnostics["identification"].value == "point"
    assert res.diagnostics["uncertainty"].status == "not_run"


def test_per_unit_do_values_and_all_units():
    ds = cf.simulate.simulate(LINEAR, 2000, random_state=2)
    m = fit(ds, mechanisms="linear")
    xs = np.linspace(-2, 2, len(ds))
    q = cf.Counterfactual(do={"x": xs}, outcome="y")
    res = m.estimate(q)
    assert res.estimate.index.equals(ds.data.index)
    err = np.abs(res.estimate["y"] - ds.truth.counterfactual(q)["y"])
    assert err.mean() < 0.06 and err.quantile(0.99) < 0.25  # estimation error of the coefficients only
    with pytest.raises(ValueError, match="values for"):
        m.estimate(cf.Counterfactual(do={"x": xs[:10]}, outcome="y", units=[0, 1]))


NONLINEAR = cf.simulate.SCM(
    {
        "z": Linear(),
        "x": Linear({"z": 1.0}),
        "m": Additive(lambda pa: 2 * np.sin(pa["x"]) + pa["z"], ["x", "z"], noise=Gaussian(0.5)),
        "y": Linear({"m": 1.5, "z": -1.0}, noise=Gaussian(0.5)),
    }
)


def test_nonlinear_auto_matches_truth_and_linear_is_flagged():
    ds = cf.simulate.simulate(NONLINEAR, 4000, random_state=3)
    q = cf.Counterfactual(do={"x": 1.0}, outcome="y", units=list(range(400)))
    truth = ds.truth.counterfactual(q)["y"].to_numpy()
    good = quiet(fit(ds, mechanisms="auto"), q)
    assert good.diagnostics["mechanism_fit"].status == "pass"
    # boosting approximates 2 sin(x) in steps; the leftover structure in its residuals is reported
    assert good.diagnostics["noise_independence"].value["m"] < 0.05
    err_good = np.mean(np.abs(good.estimate["y"].to_numpy() - truth))
    assert err_good < 0.4
    bad_model = fit(ds, mechanisms="linear")
    with pytest.warns(AssumptionWarning, match="misspecified"):
        bad = bad_model.estimate(q)
    assert bad.diagnostics["mechanism_fit"].status == "warn"
    assert bad.diagnostics["mechanism_fit"].value["m"]["alternative_gain"] > 0.01
    err_bad = np.mean(np.abs(bad.estimate["y"].to_numpy() - truth))
    assert err_bad > 2 * err_good


def test_noise_that_depends_on_a_parent_is_flagged():
    scm = cf.simulate.SCM(
        {
            "x": Linear(),
            "y": Custom(lambda pa, u: pa["x"] + (0.2 + np.abs(pa["x"])) * u, ["x"], noise=Gaussian(1.0)),
        }
    )
    ds = cf.simulate.simulate(scm, 3000, random_state=4)
    m = fit(ds, mechanisms="linear")
    with pytest.warns(AssumptionWarning, match="noise"):
        res = m.estimate(cf.Counterfactual(do={"x": 0.0}, outcome="y", units=[0, 1, 2]))
    assert res.diagnostics["noise_independence"].status == "warn"
    assert res.diagnostics["noise_independence"].value["y"] > 0.01


def test_consistency_and_non_ancestor_invariants():
    ds = cf.simulate.simulate(NONLINEAR, 2000, random_state=5)
    m = fit(ds, mechanisms="boosting")
    units = list(range(200))
    observed = ds.data.frame.loc[units]
    # do(x = observed x) returns every unit's observed outcome exactly
    res = quiet(m, cf.Counterfactual(do={"x": observed["x"].to_numpy()}, outcome=["m", "y"], units=units))
    np.testing.assert_array_equal(res.estimate.to_numpy(), observed[["m", "y"]].to_numpy())
    # intervening on y does not change its non-descendants
    res = quiet(m, cf.Counterfactual(do={"y": 10.0}, outcome=["x", "m", "z"], units=units))
    np.testing.assert_array_equal(res.estimate.to_numpy(), observed[["x", "m", "z"]].to_numpy())
    assert "not affected" in res.diagnostics["identification"].message


# ----------------------------------------------------------------------------- binary outcomes
BINARY = cf.simulate.SCM(
    {
        "z": Linear(),
        "t": Threshold({"z": 0.8}),
        "y": Threshold({"t": 1.2, "z": 0.7}, intercept=-0.3),
    }
)


def true_probabilities(ds, units, t_new):
    """P(Y' = 1 | observed y) under the threshold model with the true mechanism."""
    f = ds.full.loc[units]
    eta = -0.3 + 1.2 * f["t"].to_numpy() + 0.7 * f["z"].to_numpy()
    eta1 = -0.3 + 1.2 * t_new + 0.7 * f["z"].to_numpy()
    p, p1 = special.expit(eta), special.expit(eta1)
    y = f["y"].to_numpy()
    return np.where(y == 1, np.minimum(1, p1 / p), np.maximum(0, p1 - p) / (1 - p)), p, p1, y


def test_binary_noise_model_gives_the_true_posterior_probability():
    ds = cf.simulate.simulate(BINARY, 6000, random_state=6)
    units = list(range(1000))
    m = fit(ds, mechanisms="linear", discrete="noise-model")
    res = m.estimate(cf.Counterfactual(do={"t": 1}, outcome="y", units=units))
    q_true, *_ = true_probabilities(ds, units, 1)
    est = res.estimate["y"].to_numpy()
    assert np.sqrt(np.mean((est - q_true) ** 2)) < 0.03
    assert res.bounds is None
    # calibrated against the stored truth: units observed with y = 0
    tr = ds.truth.counterfactual(cf.Counterfactual(do={"t": 1}, outcome="y", units=units))["y"].to_numpy()
    y0 = ds.data["y"].to_numpy()[units] == 0
    se = np.sqrt(np.mean(est[y0] * (1 - est[y0])) / y0.sum())
    assert abs(est[y0].mean() - tr[y0].mean()) < 4 * se
    assert any("monotone threshold" in a.name for a in res.assumptions)


def test_binary_bounds_contain_the_truth_under_any_noise_model():
    ds = cf.simulate.simulate(BINARY, 6000, random_state=7)
    units = list(range(1000))
    m = fit(ds, mechanisms="linear")
    res = m.estimate(cf.Counterfactual(do={"t": 1}, outcome="y", units=units))
    assert res.estimate["y"].isna().all()
    lo, hi = (b["y"].to_numpy() for b in res.bounds)
    q_true, *_ = true_probabilities(ds, units, 1)
    assert np.mean((lo <= q_true + 0.03) & (q_true <= hi + 0.03)) > 0.99
    assert res.diagnostics["identification"].value == "bounds"
    assert "bounds" in res.summary()
    json.loads(res.to_json())


def test_bounds_hold_where_the_threshold_model_is_wrong():
    # Same P(y | t, z) as BINARY, but the noise flips direction with t: Y = 1[u < p] if t = 0 and 1[u > 1 - p]
    # if t = 1. The truth for an untreated unit with y = 1 is then the lower Frechet bound, not the upper.
    def f(pa, u):
        p = special.expit(-0.3 + 1.2 * pa["t"] + 0.7 * pa["z"])
        return np.where(pa["t"] == 1, u > 1 - p, u < p).astype(np.int64)

    scm = cf.simulate.SCM(
        {"z": Linear(), "t": Threshold({"z": 0.8}), "y": Custom(f, ["t", "z"], noise=Uniform01(), kind="binary")}
    )
    ds = cf.simulate.simulate(scm, 8000, random_state=8)
    obs = ds.data.frame
    units = obs.index[(obs["t"] == 0) & (obs["y"] == 1)][:800].tolist()
    q = cf.Counterfactual(do={"t": 1}, outcome="y", units=units)
    truth = ds.truth.counterfactual(q)["y"].to_numpy().mean()
    lo, hi = (b["y"].mean() for b in fit(ds, mechanisms="linear").estimate(q).bounds)
    se = np.sqrt(truth * (1 - truth) / len(units))
    assert lo - 4 * se <= truth <= hi + 4 * se
    assumed = fit(ds, mechanisms="linear", discrete="noise-model").estimate(q).estimate["y"].mean()
    assert assumed > truth + 10 * se  # the noise model's answer is wrong here, as the bounds warn


def test_frechet_bounds_formula():
    rng = np.random.default_rng(0)
    p, p1 = rng.uniform(0.01, 0.99, 1000), rng.uniform(0.01, 0.99, 1000)
    for y in (0, 1):
        lo, hi = _binary_bounds(np.full(1000, y), p, p1)
        assert (lo <= hi + 1e-12).all()
        # comonotone (threshold) answer is the upper bound for y = 1 and the lower bound for y = 0
        mono = np.minimum(1, p1 / p) if y == 1 else np.maximum(0, p1 - p) / (1 - p)
        np.testing.assert_allclose(mono, hi if y == 1 else lo, atol=1e-12)
        # averaging over the observed y recovers p1 at either end: law of total probability
    lo1, hi1 = _binary_bounds(np.ones(1000), p, p1)
    lo0, hi0 = _binary_bounds(np.zeros(1000), p, p1)
    np.testing.assert_allclose(p * hi1 + (1 - p) * lo0, p1, atol=1e-12)
    np.testing.assert_allclose(p * lo1 + (1 - p) * hi0, p1, atol=1e-12)


# ----------------------------------------------------------------------------- categorical variables
CATEGORICAL = cf.simulate.SCM(
    {
        "z": Linear(),
        "t": Threshold({"z": 0.8}),
        "c": Categorical(["a", "b", "c"], scores={"b": {"t": 1.0, "z": 0.5}, "c": {"t": -1.0, "z": -0.5}}),
        "w": Linear({"c": {"b": 1.0, "c": -2.0}, "z": 0.3}),
    }
)


def test_gumbel_posterior_reproduces_the_observed_level():
    rng = np.random.default_rng(0)
    logp = np.log(rng.dirichlet(np.ones(4), size=5000))
    y = np.array([rng.choice(4, p=np.exp(r)) for r in logp])
    g = _gumbel_posterior(logp, y, rng)
    np.testing.assert_array_equal(np.argmax(logp + g, axis=1), y)
    # with the same logits for every unit, the posterior noise averages back to the Gumbel prior
    logp = np.tile(np.log([0.2, 0.3, 0.5]), (20000, 1))
    y = rng.choice(3, size=20000, p=[0.2, 0.3, 0.5])
    g = _gumbel_posterior(logp, y, rng)
    assert abs(g.mean() - np.euler_gamma) < 0.03


def test_categorical_outcome_noise_model_and_bounds():
    ds = cf.simulate.simulate(CATEGORICAL, 8000, random_state=9)
    units = list(range(2000))
    q = cf.Counterfactual(do={"t": 1}, outcome="c", units=units)
    truth = ds.truth.counterfactual(q)["c"].astype(str).to_numpy()
    res = fit(ds, mechanisms="linear", discrete="noise-model", n_samples=200).estimate(q)
    assert list(res.estimate.columns) == ["c=a", "c=b", "c=c"]
    np.testing.assert_allclose(res.estimate.sum(axis=1), 1.0)
    for lv in "abc":
        share = (truth == lv).mean()
        assert abs(res.estimate[f"c={lv}"].mean() - share) < 4 * np.sqrt(share * (1 - share) / len(units)) + 0.01
    lo, hi = fit(ds, mechanisms="linear").estimate(q).bounds
    for lv in "abc":
        assert lo[f"c={lv}"].mean() - 0.02 <= (truth == lv).mean() <= hi[f"c={lv}"].mean() + 0.02


def test_discrete_mediator_needs_a_noise_model():
    ds = cf.simulate.simulate(CATEGORICAL, 6000, random_state=10)
    units = list(range(1500))
    q = cf.Counterfactual(do={"t": 1}, outcome="w", units=units)
    with pytest.raises(NotIdentified, match="noise-model"):
        fit(ds, mechanisms="linear").estimate(q)
    res = fit(ds, mechanisms="linear", discrete="noise-model", n_samples=200).estimate(q)
    truth = ds.truth.counterfactual(q)["w"].to_numpy()
    assert abs(res.estimate["w"].mean() - truth.mean()) < 0.05
    assert res.diagnostics["posterior_draws"].value == 200


def test_categorical_do_by_label():
    ds = cf.simulate.simulate(CATEGORICAL, 2000, random_state=11)
    m = fit(ds, mechanisms="linear")
    q = cf.Counterfactual(do={"c": "b"}, outcome="w", units=list(range(100)))
    np.testing.assert_allclose(m.estimate(q).estimate["w"], ds.truth.counterfactual(q)["w"], atol=0.15)
    with pytest.raises(ValueError, match="no level"):
        m.estimate(cf.Counterfactual(do={"c": "zzz"}, outcome="w", units=[0]))


# ----------------------------------------------------------------------------- errors
def test_hidden_common_causes_are_not_identified():
    ds = cf.simulate.simulate(LINEAR, 500, random_state=12)
    data = cf.CausalData(ds.data.frame.drop(columns="z"))
    with pytest.raises(NotIdentified, match="not in the data"):
        cf.counterfactual.FittedSCM(ds.graph).fit(data)
    admg = cf.ADMG(["x", "m", "y"], ["x -> m", "m -> y", "x <-> y"])
    with pytest.raises(NotIdentified, match="bidirected"):
        cf.counterfactual.FittedSCM(admg).fit(data)
    pdag = cf.PDAG(["x", "m"], ["x -- m"])
    with pytest.raises(GraphError, match="DAG"):
        cf.counterfactual.FittedSCM(pdag).fit(data)


def test_bad_queries_and_parameters():
    ds = cf.simulate.simulate(LINEAR, 500, random_state=13)
    m = fit(ds, mechanisms="linear", check_mechanisms=False)
    with pytest.raises(TypeError, match="Counterfactual"):
        m.estimate(cf.ATE("x", "y"))
    with pytest.raises(ValueError, match="evidence"):
        m.estimate(cf.Counterfactual(do={"x": 1.0}, outcome="y", evidence={"z": 0}))
    with pytest.raises(KeyError, match="units"):
        m.estimate(cf.Counterfactual(do={"x": 1.0}, outcome="y", units=[10_000]))
    with pytest.raises(KeyError, match="node"):
        m.estimate(cf.Counterfactual(do={"q": 1.0}, outcome="y"))
    with pytest.raises(ValueError, match="graph"):
        cf.counterfactual.FittedSCM().fit(ds.data)
    with pytest.raises(ValueError, match="discrete"):
        cf.counterfactual.FittedSCM(ds.graph, discrete="maybe").fit(ds.data)
    with pytest.raises(ValueError, match="n_folds"):
        cf.counterfactual.FittedSCM(ds.graph, n_folds=1).fit(ds.data)


def test_time_to_event_nodes_are_rejected():
    ds = cf.simulate.worlds.churn(n=500, random_state=0)
    g = cf.DAG(["tenure", "churn"], [("tenure", "churn")])
    with pytest.raises(ValueError, match="time-to-event"):
        cf.counterfactual.FittedSCM(g).fit(ds.data)
