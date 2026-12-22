"""Known-truth checks for the effect estimators (Section 8 of docs/design.md).

Assumptions hold: the estimate is within 4 standard errors of the truth.
Assumptions broken: the documented failure happens (and the matching
diagnostic fires where one exists).
"""

import warnings

import numpy as np
import pytest
from estimation_worlds import (
    PLR_HETEROGENEOUS_ESTIMAND,
    confounded_binary,
    continuous_treatment,
    randomized_binary,
)
from sklearn.dummy import DummyClassifier, DummyRegressor

import causal_finder as cf
from causal_finder.estimation import AIPW, DML, IPW, DifferenceInMeans, RegressionAdjustment


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cf.AssumptionWarning)
        yield


def _close(res, truth, k=4.0):
    return abs(res.estimate - truth) < k * res.uncertainty.se


QUERIES = [cf.ATE("t", "y"), cf.ATT("t", "y"), cf.ATC("t", "y")]

CONFOUNDED = {
    "regression": lambda s: RegressionAdjustment(),
    "ipw": lambda s: IPW(random_state=s),
    "ipw_ht": lambda s: IPW(normalize=False, random_state=s),
    "aipw_linear": lambda s: AIPW(outcome_model="linear", random_state=s),
    "aipw_boosting": lambda s: AIPW(random_state=s),
    "dml_irm": lambda s: DML("irm", random_state=s, n_rep=2),
}


@pytest.mark.parametrize("name", list(CONFOUNDED))
@pytest.mark.parametrize("seed", range(3))
def test_confounded_world_ate_att_atc(name, seed):
    ds = confounded_binary(3_000, seed=10 + seed)
    est = CONFOUNDED[name](seed).fit(ds.data)
    for q in QUERIES:
        res = est.estimate(q)
        assert _close(res, ds.truth.answer(q)), (q.population, res.estimate, ds.truth.answer(q), res.uncertainty.se)


@pytest.mark.parametrize("seed", range(3))
def test_doubly_robust_wrong_outcome_model_right_propensity(seed):
    """Non-linear outcome, linear outcome model: AIPW stays consistent through the propensity model."""
    ds = confounded_binary(4_000, seed=20 + seed, nonlinear=True)
    for q in QUERIES:
        res = AIPW(outcome_model="linear", random_state=seed).fit(ds.data).estimate(q)
        assert _close(res, ds.truth.answer(q))


@pytest.mark.parametrize("seed", range(3))
def test_doubly_robust_wrong_propensity_right_outcome_model(seed):
    """A propensity model that ignores the covariates: AIPW stays consistent through the outcome model."""
    ds = confounded_binary(4_000, seed=30 + seed)
    est = AIPW(outcome_model="linear", propensity_model=DummyClassifier(strategy="prior"), random_state=seed)
    res = est.fit(ds.data).estimate()
    assert _close(res, ds.truth.answer(cf.ATE("t", "y")))
    # IPW with the same wrong propensity is badly biased
    ipw = IPW(propensity_model=DummyClassifier(strategy="prior"), random_state=seed).fit(ds.data).estimate()
    assert not _close(ipw, ds.truth.answer(cf.ATE("t", "y")))
    assert ipw.diagnostics["weighted_balance"].status is cf.Status.WARN


def test_both_models_wrong_is_biased():
    ds = confounded_binary(20_000, seed=40, nonlinear=True)
    res = (
        AIPW(outcome_model=DummyRegressor(), propensity_model=DummyClassifier(strategy="prior"), random_state=0)
        .fit(ds.data)
        .estimate()
    )
    assert not _close(res, ds.truth.answer(cf.ATE("t", "y")))


@pytest.mark.parametrize("seed", range(3))
def test_binary_outcome(seed):
    ds = confounded_binary(4_000, seed=50 + seed, binary_outcome=True)
    for make in (
        lambda: AIPW(random_state=seed),
        lambda: IPW(random_state=seed),
        lambda: DML("plr", random_state=seed),
    ):
        res = make().fit(ds.data).estimate()
        assert _close(res, ds.truth.answer(cf.ATE("t", "y")))


@pytest.mark.parametrize("seed", range(2))
def test_churn_world_low_base_rate_three_arms(seed):
    ds = cf.simulate.worlds.churn(8_000, random_state=60 + seed)
    est = AIPW(random_state=seed).fit(ds.data)
    for arm in ("fee_waiver", "rate_bump"):
        for q in (cf.ATE("offer", "churned_6m", (arm, "none")), cf.ATT("offer", "churned_6m", (arm, "none"))):
            res = est.estimate(q)
            assert _close(res, ds.truth.answer(q)), (arm, q.population, res.estimate, ds.truth.answer(q))
    # the effect between two real offers is answered from the same fit
    q = cf.ATE("offer", "churned_6m", ("rate_bump", "fee_waiver"))
    assert _close(est.estimate(q), ds.truth.answer(q))


@pytest.mark.parametrize("seed", range(2))
def test_nba_world_four_arms(seed):
    ds = cf.simulate.worlds.nba_nbo(8_000, random_state=70 + seed)
    est = AIPW(random_state=seed).fit(ds.data)
    for arm in ("credit_card", "personal_loan", "savings_plus"):
        q = cf.ATE("offer", "converted", (arm, "none"))
        res = est.estimate(q)
        assert _close(res, ds.truth.answer(q)), (arm, res.estimate, ds.truth.answer(q))


@pytest.mark.parametrize("seed", range(3))
def test_randomised_experiment(seed):
    ds = randomized_binary(1_000, seed=80 + seed)
    truth = ds.truth.answer(cf.ATE("t", "y"))
    dim = DifferenceInMeans().fit(ds.data).estimate()
    lin = RegressionAdjustment().fit(ds.data).estimate()
    assert _close(dim, truth) and _close(lin, truth)
    # under randomisation, DiM answers ATT and ATC too
    assert _close(DifferenceInMeans().fit(ds.data).estimate(cf.ATT("t", "y")), ds.truth.answer(cf.ATT("t", "y")))


def test_regression_adjustment_is_more_precise_than_difference_in_means():
    """Lin (2013): adjusting for a prognostic covariate shrinks the interval in an experiment."""
    ds = randomized_binary(2_000, seed=90)
    dim = DifferenceInMeans().fit(ds.data).estimate()
    lin = RegressionAdjustment().fit(ds.data).estimate()
    assert lin.uncertainty.se < 0.8 * dim.uncertainty.se


@pytest.mark.parametrize("seed", range(3))
def test_plr_continuous_treatment_constant_effect(seed):
    ds = continuous_treatment(3_000, seed=100 + seed, heterogeneous=False)
    for om in ("linear", "boosting"):
        res = DML("plr", outcome_model=om, treatment_model=om, random_state=seed).fit(ds.data).estimate()
        assert _close(res, 1.8), (om, res.estimate)


def test_plr_targets_a_variance_weighted_effect_when_effects_vary():
    """Failure mode (documented): with heterogeneous effects PLR is not the ATE."""
    ds = continuous_treatment(20_000, seed=110, heterogeneous=True)
    res = DML("plr", outcome_model="linear", treatment_model="linear", random_state=0).fit(ds.data).estimate()
    ate = ds.truth.answer(cf.ATE("d", "y", (1, 0), scope="superpopulation"))
    assert ate == pytest.approx(1.8, abs=0.02)
    assert _close(res, PLR_HETEROGENEOUS_ESTIMAND)
    assert not _close(res, ate)
    assert any("same for every unit" in a.name for a in res.assumptions)


# --------------------------------------------------------------------------- assumptions broken
def test_hidden_confounding_biases_every_adjustment_estimator():
    ds = confounded_binary(20_000, seed=120, hidden=1.5)
    truth = ds.truth.answer(cf.ATE("t", "y"))
    for make in (lambda: AIPW(outcome_model="linear", random_state=0), lambda: RegressionAdjustment()):
        res = make().fit(ds.data).estimate()
        assert not _close(res, truth), res.estimate
        a = next(a for a in res.assumptions if "unmeasured" in a.name)
        assert a.testable is False


def test_difference_in_means_is_biased_on_observational_data():
    ds = confounded_binary(20_000, seed=130)
    res = DifferenceInMeans().fit(ds.data).estimate()
    assert not _close(res, ds.truth.answer(cf.ATE("t", "y")))
    assert res.diagnostics["randomization_balance"].status is cf.Status.WARN


def test_poor_overlap_inflates_the_interval_and_warns():
    good = AIPW(outcome_model="linear", random_state=0).fit(confounded_binary(4_000, 140, overlap=1.0).data).estimate()
    bad = AIPW(outcome_model="linear", random_state=0).fit(confounded_binary(4_000, 140, overlap=4.0).data).estimate()
    assert bad.uncertainty.se > 1.5 * good.uncertainty.se
    assert bad.diagnostics["overlap"].status is cf.Status.WARN
    assert good.diagnostics["overlap"].status is cf.Status.PASS


def test_adjusting_for_a_collider_is_caught_by_the_graph():
    """Adding a common effect of treatment and outcome to the adjustment set biases the estimate."""
    from causal_finder.simulate import SCM, Gaussian, Linear, Threshold, simulate

    scm = SCM(
        {
            "x": Linear({}, noise=Gaussian(1.0)),
            "t": Threshold({"x": 0.8}),
            "y": Linear({"t": 1.0, "x": 1.0}, noise=Gaussian(1.0)),
            "c": Linear({"t": 1.0, "y": 1.0}, noise=Gaussian(1.0)),
        }
    )
    ds = simulate(scm, 20_000, 0, treatment="t", outcome="y")
    truth = ds.truth.answer(cf.ATE("t", "y"))
    wrong = RegressionAdjustment(covariates=["x", "c"]).fit(ds.data).estimate()
    right = RegressionAdjustment().fit(ds.data, graph=ds.graph).estimate()
    assert not _close(wrong, truth)
    assert _close(right, truth)
    with pytest.raises(cf.NotIdentified):
        RegressionAdjustment(covariates=["x", "c"]).fit(ds.data, graph=ds.graph)


def test_n_rep_spreads_into_the_standard_error():
    ds = confounded_binary(1_500, seed=150)
    one = AIPW(random_state=0).fit(ds.data).estimate()
    many = AIPW(random_state=0, n_rep=5).fit(ds.data).estimate()
    assert "crossfit_spread" in many.diagnostics
    assert np.isfinite(many.uncertainty.se) and many.uncertainty.se > 0.5 * one.uncertainty.se


def _small_programme(n: int, seed: int):
    """A small treated group against a large comparison pool (like a training programme against survey
    controls): most comparison units have a propensity far below 1%."""
    from causal_finder.simulate import SCM, Custom, Gaussian, Linear, Logistic, simulate

    mechs = {"x1": Linear({}, noise=Gaussian(1.0)), "x2": Linear({}, noise=Gaussian(1.0))}
    mechs["t"] = Custom(
        lambda pa, e: (-5.0 + 1.5 * pa["x1"] + 0.5 * pa["x2"] + e > 0).astype(np.int64),
        parents=("x1", "x2"),
        noise=Logistic(1.0),
        kind="binary",
    )
    mechs["y"] = Custom(
        lambda pa, e: 2 + 3 * pa["x1"] + pa["x2"] + pa["t"] * (1 + pa["x1"]) + e,
        parents=("t", "x1", "x2"),
        noise=Gaussian(1.0),
    )
    return simulate(SCM(mechs), n, seed, treatment="t", outcome="y", covariates=["x1", "x2"])


@pytest.mark.parametrize("seed", range(3))
def test_att_with_a_small_programme_and_a_large_comparison_pool(seed):
    """Only the reference arm's propensity is clipped for the ATT. Clipping the treated arm's propensity up to
    1% too gave every comparison unit unlike the treated (most of the pool) a weight of about 0.01, which
    biased IPW badly; the real-data track's LaLonde tasks found it (about $5,000 off with CPS controls)."""
    ds = _small_programme(20_000, seed)
    q = cf.ATT("t", "y")
    truth = ds.truth.answer(q)
    est = IPW(random_state=seed).fit(ds.data)
    e = est.reps_[0]["e"][:, 1]
    t = ds.data.frame["t"].to_numpy()
    assert np.mean(e[t == 0] < 0.01) > 0.5  # the regime this test is about
    res = est.estimate(q)
    assert _close(res, truth), (res.estimate, truth, res.uncertainty.se)
    assert _close(AIPW(outcome_model="linear", random_state=seed).fit(ds.data).estimate(q), truth)
    # the old, symmetric clipping, by hand: far off
    ec = np.clip(e, 0.01, 0.99)
    y = ds.data.frame["y"].to_numpy()
    w = ec[t == 0] / (1 - ec[t == 0])
    old = y[t == 1].mean() - np.sum(w * y[t == 0]) / w.sum()
    assert abs(old - truth) > 4 * res.uncertainty.se


def test_the_clipping_check_says_which_propensities_were_clipped():
    ds = _small_programme(5_000, 0)
    est = IPW(random_state=0).fit(ds.data)
    att, atc, ate = (
        est.estimate(q("t", "y")).diagnostics["propensity_clipping"].message for q in (cf.ATT, cf.ATC, cf.ATE)
    )
    assert "at least 0.01 (arm '0' only)" in att
    assert "at least 0.01 (arm '1' only)" in atc
    assert "[0.01, 0.99]" in ate
