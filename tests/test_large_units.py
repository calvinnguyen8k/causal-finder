"""Estimates must not depend on the units of a covariate, such as a balance in a currency with large numbers.

Before the fix, a balance of about 1e8 made least squares lose its constant: ``CampaignEstimator(adjust="lin")``
returned an effect of 0 with a standard error of 0.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.agents import Bernoulli, ClusterRandomization, ExposureRegression, stochastic_block
from causal_finder.discovery import Granger
from causal_finder.discovery.lingam import prune
from causal_finder.estimation import AIPW, DRLearner, RegressionAdjustment, RLearner, TwoStageLS
from causal_finder.experiments import CampaignEstimator, CampaignPlan
from causal_finder.futures import ScenarioSimulator
from causal_finder.simulate.mechanisms import Gaussian, Linear


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def world(unit):
    rng = np.random.default_rng(0)
    n = 4_000
    z = rng.integers(0, 2, n)
    activity = rng.normal(size=n)
    contacted = np.where(rng.random(n) < 0.1, 1 - z, z)
    y = (rng.random(n) < np.clip(0.1 + 0.03 * activity + 0.05 * contacted, 0, 1)).astype(int)
    group = np.where(z == 1, "campaign", "holdout")
    balance = unit * (activity + 3)
    return pd.DataFrame({"arm": "all", "group": group, "z": z, "contacted": contacted, "balance": balance, "y": y})


def campaign(f, adjust):
    design = cf.FactorialCampaign("arm", "group", "contacted")
    data = cf.CausalData(f, outcome="y", covariates=["balance"])
    t = CampaignEstimator(design, adjust=adjust).fit(data).estimate().table()
    return t.loc[t["causal"], ["estimate", "se", "ci_low", "ci_high"]].to_numpy().ravel()


def regression(f):
    r = RegressionAdjustment().fit(cf.CausalData(f, treatment="contacted", outcome="y", covariates=["balance"]))
    r = r.estimate()
    assert "collinearity" not in r.diagnostics
    return [r.estimate, r.uncertainty.se]


def two_stage(f):
    est = TwoStageLS("z").fit(cf.CausalData(f, treatment="contacted", outcome="y", covariates=["balance"]))
    r = est.estimate()
    return [r.estimate, r.uncertainty.se, *est.anderson_rubin(0.95).as_interval()]


def dr_learner(f):
    data = cf.CausalData(f, treatment="contacted", outcome="y", covariates=["balance"])
    r = DRLearner(final_model="linear", random_state=0).fit(data).estimate()
    lo, hi = r.ci()
    return np.concatenate([np.asarray(r.estimate, float).ravel(), np.ravel(lo), np.ravel(hi)])


@pytest.mark.parametrize(
    "estimate",
    [lambda f: campaign(f, "lin"), regression, two_stage, dr_learner],
    ids=["campaign", "regression", "two_stage", "dr_learner"],
)
def test_large_units_change_nothing(estimate):
    small = estimate(world(1.0))
    for unit in (1e6, 1e8, 1e10):
        assert estimate(world(unit)) == pytest.approx(small, rel=1e-6)


def two_covariates(unit):
    """The effect of ``t`` is 1 + act; ``balance`` matters for the outcome only."""
    rng = np.random.default_rng(1)
    n = 4_000
    base, act, t = rng.normal(size=n), rng.normal(size=n), rng.integers(0, 2, n)
    y = base + act + t * (1 + act) + rng.normal(size=n)
    f = pd.DataFrame({"t": t, "y": y, "balance": unit * (base + 3), "act": act})
    return cf.CausalData(f, treatment="t", outcome="y", covariates=["balance", "act"])


@pytest.mark.parametrize("learner", [DRLearner, RLearner])
def test_an_ordinary_modifier_survives_next_to_a_large_one(learner):
    def effects(unit):
        est = learner(outcome_model="linear", final_model="linear", random_state=0).fit(two_covariates(unit))
        predicted = est.predict(two_covariates(unit)).to_numpy(float).ravel()
        return np.r_[predicted, est.coefficients(1).loc["act", ["coef", "se"]]] if learner is DRLearner else predicted

    small = effects(1.0)
    act = two_covariates(1.0).frame["act"]
    assert np.polyfit(act, small[: len(act)], 1)[0] == pytest.approx(1.0, abs=0.15)
    for unit in (1e6, 1e8, 1e10):
        assert effects(unit) == pytest.approx(small, rel=1e-6, abs=1e-6)


def test_linear_outcome_models_and_planning_keep_ordinary_covariates():
    def aipw(unit):
        r = AIPW(outcome_model="linear", propensity_model="linear", random_state=0).fit(two_covariates(unit)).estimate()
        return [r.estimate, r.uncertainty.se]

    def r2(unit):
        return CampaignPlan.from_history(two_covariates(unit), arms={"a": 100}, effect=0.1).get("r2", "a")

    assert aipw(1e8) == pytest.approx(aipw(1.0), rel=1e-4)  # the logistic propensity is solved to a tolerance
    assert r2(1e8) == pytest.approx(r2(1.0), rel=1e-6)
    assert r2(1.0) > 0.5


def panel(unit):
    """``x`` drives ``y`` one step later; ``x`` is far from zero, like a balance."""
    world = cf.simulate.TemporalSCM(
        {"x": Linear({"x[t-1]": 0.5}, intercept=2.0), "y": Linear({"y[t-1]": 0.4, "x[t-1]": 0.8}, noise=Gaussian(1.0))}
    )
    f = world.simulate(20, 40, random_state=0).frame
    return world.graph, cf.CausalData(f.assign(x=f["x"] * unit), unit="unit", time="time")


def test_time_series_methods():
    graph, data = panel(1.0)
    small = ScenarioSimulator(graph).fit(data)
    edges = Granger(lags=2).fit(data).graph_.edges
    for unit in (1e6, 1e8, 1e10):
        _, large = panel(unit)
        sim = ScenarioSimulator(graph).fit(large)
        order = [p[0] for p in small.design_["y"]]
        back = np.array([1.0] + [unit if p == "x" else 1.0 for p in order])
        assert sim.cov_["y"] * np.outer(back, back) == pytest.approx(small.cov_["y"], rel=1e-6)
        assert set(Granger(lags=2).fit(large).graph_.edges) == set(edges)


@pytest.mark.parametrize("method", ["ttest", "adaptive_lasso"])
def test_lingam_pruning(method):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(2_000, 2)) + 3
    y = X @ [1.0, 1.0] + rng.uniform(size=2_000)
    small = prune(y, X, method, 0.01)
    assert (small > 0.8).all()
    for unit in (1e6, 1e8, 1e10):
        assert prune(y, X * [unit, 1.0], method, 0.01) * [unit, 1.0] == pytest.approx(small, rel=1e-6)


@pytest.mark.parametrize("clustered", [False, True])
def test_network_regression(clustered):
    A, blocks = stochastic_block([20] * 30, 0.3, 0.0, random_state=0)
    n = A.shape[0]
    design = ClusterRandomization(clusters=blocks, p=0.5) if clustered else Bernoulli(n=n, p=0.5)
    t = np.asarray(design.draw(1).treatment)
    act = np.random.default_rng(0).normal(size=n)
    y = t + act + np.random.default_rng(1).normal(size=n)

    def effects(unit):
        f = pd.DataFrame({"t": t, "y": y, "balance": unit * (act + 3)})
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=["balance"], network=A)
        r = ExposureRegression(design).fit(data).estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0))
        return np.concatenate([r.estimate.to_numpy(float), r.uncertainty.se.to_numpy(float)])

    small = effects(1.0)
    for unit in (1e6, 1e8, 1e10):
        assert effects(unit) == pytest.approx(small, rel=1e-6)
