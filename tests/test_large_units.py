"""Estimates must not depend on the units of a covariate, such as a balance in a currency with large numbers.

Before the fix, a balance of about 1e8 made least squares lose its constant: ``CampaignEstimator(adjust="lin")``
returned an effect of 0 with a standard error of 0.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.estimation import DRLearner, RegressionAdjustment, TwoStageLS
from causal_finder.experiments import CampaignEstimator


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
