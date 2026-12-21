"""The overlap-weighted effect (ATO): ``ATE(..., population="overlap")``.

Known truth: the simulator's ATO uses the treatment mechanism's own
propensity; it matches a closed form, equals the ATE under a constant effect,
and AIPW and IPW recover it on worlds with weak and with good overlap.
Invariants: overlap weights lie in ``[0, 1/4]``; with a maximum-likelihood
logistic propensity they balance every covariate's mean exactly (Li, Morgan
and Zaslavsky, 2018). Interval coverage is in tests/test_estimation_coverage.py
(slow) and the statsmodels reference in tests/test_reference_estimation.py.
"""

import warnings

import numpy as np
import pytest
from estimation_worlds import confounded_binary, overlap_world
from scipy import special

import causal_finder as cf
from causal_finder.estimation import AIPW, DML, IPW, DifferenceInMeans, RegressionAdjustment
from causal_finder.estimation.ate import aipw_score
from causal_finder.validate.overlap import overlap_arm_weights, overlap_checks, overlap_weights

ATO = cf.ATE("t", "y", population="overlap")


def _true_e(ds, overlap=3.0):
    f = ds.full
    return special.expit(overlap * (0.8 * f["x1"] - 0.5 * f["x2"]) + 0.5 * f["x3"] - 0.3).to_numpy()


@pytest.fixture(scope="module")
def weak():
    return overlap_world(4_000, seed=3, overlap=3.0)


# ---------------------------------------------------------------------- query and weights
def test_query_label():
    assert ATO.estimand == "overlap-weighted effect (ATO)"
    assert cf.ATT("t", "y").estimand == "ATT"
    with pytest.raises(ValueError, match="overlap"):
        cf.ATE("t", "y", population="overlapping")


def test_overlap_weights_are_bounded_and_reduce_to_e_one_minus_e():
    rng = np.random.default_rng(0)
    e = rng.uniform(0, 1, 10_000)
    h = overlap_weights(e, 1 - e)
    assert np.allclose(h, e * (1 - e))
    assert h.min() >= 0 and h.max() <= 0.25
    p = rng.dirichlet(np.ones(4), 10_000)  # four arms: pairwise weights
    h = overlap_weights(p[:, 0], p[:, 2])
    assert h.min() >= 0 and h.max() <= 0.25
    wa, wb = overlap_arm_weights(p[:, 0], p[:, 2])
    assert np.allclose(wa * p[:, 0], h) and np.allclose(wb * p[:, 2], h)
    assert wa.max() <= 1 and wb.max() <= 1


def test_overlap_check_does_not_warn_on_extreme_propensities():
    e = np.r_[np.full(500, 0.001), np.full(500, 0.5)]
    t = np.r_[np.zeros(500, bool), np.arange(500) % 2 == 0]
    ate_checks = {c.name: c for c in overlap_checks(e, 1 - e, t, ~t, "all")}
    ato_checks = {c.name: c for c in overlap_checks(e, 1 - e, t, ~t, "overlap")}
    assert ate_checks["overlap"].status.value == "warn"
    assert ato_checks["overlap"].status.value == "pass"
    assert ato_checks["propensity_clipping"].value["share_clipped"] == 0.0


# ---------------------------------------------------------------------- simulator truth
def test_truth_propensity_is_the_mechanism_probability(weak):
    e = weak.truth.propensity("t")
    assert list(e.columns) == [0, 1]
    assert np.allclose(e[1].to_numpy(), _true_e(weak))


def test_truth_propensity_by_monte_carlo_for_a_custom_mechanism():
    ds = confounded_binary(1_000, seed=1, overlap=3.0)  # Custom treatment mechanism: no closed form
    e = ds.truth.propensity("t", n_mc=4_000)[1].to_numpy()
    exact = _true_e(ds)
    assert np.max(np.abs(e - exact)) < 0.035  # 4.5 binomial SDs at p = 0.5
    h, h_exact = e * (1 - e), exact * (1 - exact)
    tau = 2 + ds.full["x1"].to_numpy()
    assert abs(np.sum(h * tau) / h.sum() - np.sum(h_exact * tau) / h_exact.sum()) < 0.005


def test_truth_ato_matches_closed_form(weak):
    e = _true_e(weak)
    h = e * (1 - e)
    tau = 2 + weak.full["x1"].to_numpy()
    assert weak.truth.ate(ATO) == pytest.approx(np.sum(h * tau) / h.sum(), abs=1e-10)
    # the superpopulation ATO is E[h tau] / E[h] = 2 + E[h x1] / E[h]
    sup = weak.truth.ate(cf.ATE("t", "y", population="overlap", scope="superpopulation"))
    assert abs(sup - weak.truth.ate(ATO)) < 0.1


def test_truth_ato_equals_ate_under_a_constant_effect():
    ds = overlap_world(2_000, seed=4, constant_effect=True)
    assert ds.truth.ate(ATO) == pytest.approx(2.0)
    assert ds.truth.ate(cf.ATE("t", "y")) == pytest.approx(2.0)


def test_truth_raises_with_a_hidden_parent_of_the_treatment():
    ds = confounded_binary(500, seed=0, hidden=1.0)
    with pytest.raises(ValueError, match="hidden"):
        ds.truth.ate(ATO)


def test_truth_raises_when_a_design_set_the_treatment():
    ds = overlap_world(500, seed=0)
    rand = ds.with_assignment("t", np.random.default_rng(0).integers(0, 2, 500))
    with pytest.raises(ValueError, match="not assigned by its mechanism"):
        rand.truth.ate(ATO)


# ---------------------------------------------------------------------- estimators
@pytest.mark.parametrize("make", [lambda: AIPW(random_state=0), lambda: IPW(random_state=0)], ids=["aipw", "ipw"])
@pytest.mark.parametrize("overlap", [3.0, 1.0], ids=["weak", "good"])
def test_estimators_recover_the_true_ato(make, overlap):
    ds = overlap_world(4_000, seed=11, overlap=overlap)
    truth = ds.truth.ate(ATO)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = make().fit(ds.data).estimate(ATO)
    assert abs(r.estimate - truth) < 4 * r.uncertainty.se, (r.estimate, truth, r.uncertainty.se)
    d = r.diagnostics
    assert d["overlap"].status.value == "pass"
    assert d["propensity_clipping"].value["share_clipped"] == 0.0
    assert d["overlap_population"].value["n"] == 4_000
    assert "overlap-weighted effect (ATO)" in r.summary()


def test_ate_still_warns_on_the_same_data(weak):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = AIPW(random_state=0).fit(weak.data).estimate(cf.ATE("t", "y"))
    assert r.diagnostics["overlap"].status.value == "warn"


def test_logistic_overlap_weights_balance_covariates_exactly(weak):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # n_folds=1 warns: no cross-fitting
        r = IPW(n_folds=1).fit(weak.data).estimate(ATO)
    assert r.diagnostics["weighted_balance"].value["max_abs_smd"] < 1e-3
    assert r.diagnostics["ipw_variance"].value == "adjusted"


def test_aipw_score_with_true_nuisances_is_the_weighted_formula(weak):
    """With the true propensity and outcome means, the score is the textbook DR ATO."""
    f = weak.full
    e = _true_e(weak)
    x1, x2, x3 = (f[c].to_numpy() for c in ("x1", "x2", "x3"))
    base = 1 + x1 + 0.5 * x2 - x3 + np.sin(2 * x1) + x2**2 / 2
    mu1, mu0 = base + 2 + x1, base
    t, y = f["t"].to_numpy(), f["y"].to_numpy()
    est, psi = aipw_score(y, t == 1, t == 0, mu1, mu0, e, 1 - e, "overlap")
    h = e * (1 - e)
    c = (1 - 2 * e) * (t - e)
    aug = t * (1 - e) * (y - mu1) - (1 - t) * e * (y - mu0)
    expected = np.sum((h + c) * (mu1 - mu0) + aug) / np.sum(h + c)
    assert est == pytest.approx(expected)
    assert abs(psi.mean()) < 1e-10
    assert abs(est - weak.truth.ate(ATO)) < 4 * psi.std() / np.sqrt(len(psi))


def test_multiarm_overlap_uses_the_two_arms_propensities():
    ds = cf.simulate.worlds.nba_nbo(6_000, random_state=2)
    q = cf.ATE("offer", "converted", ("credit_card", "none"), population="overlap")
    truth = ds.truth.ate(q)
    e = ds.truth.propensity("offer")
    h = overlap_weights(e["credit_card"].to_numpy(), e["none"].to_numpy())
    po = ds.truth.potential_outcomes("offer", "converted", ["credit_card", "none"])
    d = (po["credit_card"] - po["none"]).to_numpy()
    assert truth == pytest.approx(np.sum(h * d) / h.sum())
    r = AIPW(outcome_model="linear", random_state=0).fit(ds.data).estimate(q)
    assert abs(r.estimate - truth) < 4 * r.uncertainty.se


def test_other_estimators_reject_overlap(weak):
    for est in (DifferenceInMeans(), RegressionAdjustment(), DML("plr", random_state=0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = est.fit(weak.data)
        with pytest.raises(ValueError, match="not supported"):
            fitted.estimate(ATO)


def test_ipw_overlap_needs_normalised_weights(weak):
    with pytest.raises(ValueError, match="normalised"):
        IPW(normalize=False, random_state=0).fit(weak.data).estimate(ATO)


def test_sensitivity_is_not_defined_for_overlap(weak):
    est = AIPW(random_state=0).fit(weak.data)
    with pytest.raises(ValueError, match="not supported"):
        est.sensitivity(ATO)


@pytest.mark.reference
def test_ipw_overlap_equals_statsmodels_weighted_least_squares(weak):
    """Hajek overlap weighting is the coefficient on ``t`` in a WLS of ``y`` on ``(1, t)`` with weights ``h / e_t``."""
    sm = pytest.importorskip("statsmodels.api")
    est = IPW(random_state=0).fit(weak.data)
    r = est.estimate(ATO)
    e = est.reps_[0]["e"][:, 1]
    f = weak.data.frame
    t, y = f["t"].to_numpy(), f["y"].to_numpy()
    w = np.where(t == 1, 1 - e, e)
    fit = sm.WLS(y, sm.add_constant(t.astype(float)), weights=w).fit()
    assert r.estimate == pytest.approx(fit.params[1], rel=1e-10)
