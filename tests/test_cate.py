"""CATE learners, uplift metrics and calibration: interface, known truth, failure modes, leakage."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary, randomized_binary
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor

import causal_finder as cf
from causal_finder.core.result import CATEResult, Provenance
from causal_finder.estimation import (
    AIPW,
    DRLearner,
    RLearner,
    SLearner,
    TLearner,
    XLearner,
    cate_calibration,
)
from causal_finder.evaluate import (
    auuc,
    auuc_random,
    pehe,
    policy_value,
    qini_coefficient,
    rank_correlation,
    uplift_at_k,
    uplift_curves,
    uplift_report,
)

LINEAR = {
    "t": lambda: TLearner(outcome_model="linear", random_state=0),
    "x": lambda: XLearner(outcome_model="linear", final_model="linear", random_state=0),
    "r": lambda: RLearner(outcome_model="linear", random_state=0),
    "dr": lambda: DRLearner(outcome_model="linear", random_state=0),
}
BOOSTING = {
    "t": lambda: TLearner(random_state=0),
    "x": lambda: XLearner(random_state=0),
    "r": lambda: RLearner(random_state=0),
    "dr": lambda: DRLearner(random_state=0),
    "dr_boost_final": lambda: DRLearner(final_model="boosting", random_state=0),
}


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cf.AssumptionWarning)
        yield


@pytest.fixture(scope="module")
def split():
    ds = confounded_binary(6_000, seed=2)
    return ds.split(0.5, random_state=0)


def _true_tau(ds):
    return 2 + ds.full["x1"].to_numpy()  # the confounded world's CATE given (x1, x2, x3)


# --------------------------------------------------------------------------- interface
@pytest.mark.parametrize("make", [*LINEAR.values(), lambda: SLearner(outcome_model="linear")])
def test_interface(make, split):
    train, test = split
    est = make().fit(train.data)
    res = est.estimate()
    assert isinstance(res, CATEResult)
    assert res.query == cf.Uplift("t", "y", arms=(1,), control=0)
    assert list(res.estimate.columns) == [1] and len(res.estimate) == len(train)
    pred = res.predict(test.data)
    assert pred.index.equals(test.data.index) and np.isfinite(pred.to_numpy()).all()
    # a DataFrame works as new data too
    np.testing.assert_allclose(res.predict(test.data.frame).to_numpy(), pred.to_numpy())
    json.dumps(res.to_dict())
    c = est.estimate(cf.CATE("t", "y", (1, 0), by=("x1", "x2", "x3")))
    np.testing.assert_allclose(c.estimate.to_numpy(), res.estimate[1].to_numpy())


def test_only_dr_learner_has_intervals(split):
    train, _ = split
    dr = DRLearner(outcome_model="linear").fit(train.data).estimate()
    lo, hi = dr.ci()
    assert np.all(lo < dr.estimate.to_numpy()) and np.all(dr.estimate.to_numpy() < hi)
    t = TLearner(outcome_model="linear").fit(train.data).estimate()
    assert t.uncertainty is None and t.diagnostics["pointwise_intervals"].status is cf.Status.NOT_RUN


def test_query_checks(split):
    train, _ = split
    est = DRLearner(outcome_model="linear").fit(train.data)
    with pytest.raises(ValueError, match="effect modifiers"):
        est.estimate(cf.CATE("t", "y", (1, 0), by=("x1",)))
    with pytest.raises(ValueError, match="control"):
        est.estimate(cf.Uplift("t", "y", arms=(0,), control=1))
    with pytest.raises(ValueError, match="fitted for"):
        est.estimate(cf.Uplift("t", "x1"))
    with pytest.raises(TypeError, match="does not estimate the ATE"):
        TLearner(outcome_model="linear").fit(train.data).estimate(cf.ATE("t", "y"))


def test_effect_modifiers_subset_and_projection(split):
    """With V = {x1}, the DR learner targets E[tau(X) | x1] = 2 + x1 too."""
    train, test = split
    est = DRLearner(outcome_model="linear", effect_modifiers=["x1"], random_state=0).fit(train.data)
    coef = est.coefficients(1)
    assert list(coef.index) == ["intercept", "x1"]
    assert abs(coef.loc["x1", "coef"] - 1) < 4 * coef.loc["x1", "se"]
    pred = est.estimate(cf.CATE("t", "y", (1, 0), by=("x1",))).predict(test.data.frame[["x1"]])
    assert len(pred) == len(test)


def test_s_and_t_learners_need_the_whole_adjustment_set(split):
    train, _ = split
    with pytest.raises(ValueError, match="effect_modifiers must include"):
        TLearner(effect_modifiers=["x1"]).fit(train.data)


def test_post_treatment_effect_modifier_is_refused():
    from causal_finder.simulate import SCM, Gaussian, Linear, Threshold, simulate

    scm = SCM(
        {
            "x": Linear({}, noise=Gaussian(1.0)),
            "t": Threshold({"x": 0.5}),
            "m": Linear({"t": 1.0}, noise=Gaussian(1.0)),
            "y": Linear({"m": 1.0, "x": 1.0}, noise=Gaussian(1.0)),
        }
    )
    ds = simulate(scm, 500, 0, treatment="t", outcome="y")
    with pytest.raises(ValueError, match="affected by the treatment"):
        DRLearner(effect_modifiers=["x", "m"]).fit(ds.data, graph=ds.graph)


def test_r_learner_final_model_needs_sample_weight(split):
    train, _ = split
    with pytest.raises(ValueError, match="sample_weight"):
        RLearner(outcome_model="linear", final_model=KNeighborsRegressor()).fit(train.data)


def test_dr_learner_ate_equals_aipw(split):
    train, _ = split
    a = AIPW(outcome_model="linear", random_state=3).fit(train.data).estimate()
    d = DRLearner(outcome_model="linear", random_state=3).fit(train.data).estimate(cf.ATE("t", "y"))
    assert d.estimate == pytest.approx(a.estimate) and d.uncertainty.se == pytest.approx(a.uncertainty.se)


def test_dr_learner_without_modifiers_is_the_aipw_ate(split):
    # no effect modifiers: the linear final stage is the intercept alone, which is the mean pseudo-outcome
    train, test = split
    a = AIPW(outcome_model="linear", random_state=3).fit(train.data).estimate()
    est = DRLearner(outcome_model="linear", effect_modifiers=(), random_state=3).fit(train.data)
    coef = est.coefficients(1)
    assert list(coef.index) == ["intercept"]
    assert coef.loc["intercept", "coef"] == pytest.approx(a.estimate)
    assert coef.loc["intercept", "se"] == pytest.approx(a.uncertainty.se)
    iv = est.predict_interval(test.data)
    assert np.allclose(iv["estimate"], a.estimate) and np.allclose(iv["se"], a.uncertainty.se)


# --------------------------------------------------------------------------- known truth
def test_dr_learner_recovers_the_linear_cate(split):
    train, _ = split
    coef = DRLearner(outcome_model="linear", random_state=0).fit(train.data).coefficients(1)
    truth = {"intercept": 2.0, "x1": 1.0, "x2": 0.0, "x3": 0.0}
    for name, value in truth.items():
        assert abs(coef.loc[name, "coef"] - value) < 4 * coef.loc[name, "se"], (name, coef.loc[name].to_dict())


@pytest.mark.parametrize("name", list(LINEAR))
def test_linear_learners_recover_the_cate_on_held_out_units(name, split):
    train, test = split
    pred = LINEAR[name]().fit(train.data).estimate().predict(test.data)[1]
    assert pehe(pred, _true_tau(test)) < 0.25
    assert rank_correlation(pred, _true_tau(test)) > 0.97


@pytest.mark.parametrize("name", list(BOOSTING))
def test_learned_models_rank_units_by_their_effect(name, split):
    train, test = split
    pred = BOOSTING[name]().fit(train.data).estimate().predict(test.data)[1]
    assert rank_correlation(pred, _true_tau(test)) > 0.85
    assert pehe(pred, _true_tau(test)) < 0.6


def test_s_learner_with_a_linear_model_misses_heterogeneity(split):
    """Failure mode (documented): a model without arm interactions gives one effect for everyone."""
    train, test = split
    pred = SLearner(outcome_model="linear").fit(train.data).estimate().predict(test.data)[1]
    assert np.ptp(pred.to_numpy()) < 1e-8
    assert pehe(pred, _true_tau(test)) > 0.9  # sd of x1 is 1


@pytest.mark.parametrize("randomized", [False, True], ids=["targeted", "randomised"])
def test_nba_multi_arm_uplift_targets_better_than_any_single_offer(randomized):
    """Recommend the offer with the largest predicted uplift; compare true conversion rates on held-out customers."""
    ds = cf.simulate.worlds.nba_nbo(16_000, randomized=randomized, random_state=5)
    train, test = ds.split(0.5, random_state=0)
    arms = ("credit_card", "personal_loan", "savings_plus")
    q = cf.Uplift("offer", "converted", arms=arms, control="none")
    res = DRLearner(final_model="boosting", random_state=0).fit(train.data).estimate(q)
    pred = res.predict(test.data)
    rec = np.where(pred.max(axis=1) > 0, pred.idxmax(axis=1), "none")
    po = test.truth.potential_outcomes("offer", "converted", ("none", *arms))
    learned = policy_value(rec, po)
    best_single = max(po[a].mean() for a in po.columns)
    assert learned > best_single + 0.01, (learned, best_single)
    # the predicted uplift ranks customers by their true conditional uplift for every offer
    covs = ("age", "log_income", "digital", "products_held")
    sub = test.data.frame.iloc[:1_500]
    for a in arms:
        true = test.truth.cate(cf.CATE("offer", "converted", (a, "none"), by=covs), X=sub, n_mc=1_000)
        rho = rank_correlation(pred[a].iloc[:1_500], true)
        # credit-card uplift varies most (with age and digital use); the others vary less and are harder to rank
        assert rho > (0.7 if a == "credit_card" else 0.2), (a, rho)


# --------------------------------------------------------------------------- uplift metrics
def test_uplift_report_refuses_training_rows_and_labels_in_sample():
    ds = randomized_binary(2_000, 0)
    train, test = ds.split(0.5, random_state=1)
    res = TLearner(outcome_model="linear").fit(train.data).estimate()
    with pytest.raises(cf.LeakageError):
        uplift_report(res, train.data)
    assert bool(uplift_report(res, train.data, allow_in_sample=True)["in_sample"].iloc[0]) is True
    rep = uplift_report(res, test.data)
    assert bool(rep["in_sample"].iloc[0]) is False
    assert rep.loc[1, "qini"] > 0  # the effect grows with x, and the learner finds that
    with pytest.raises(cf.LeakageError):
        cate_calibration(res, train.data)


def _half_uplift_population(n=20_000, u=0.2, seed=0):
    rng = np.random.default_rng(seed)
    responder = rng.random(n) < 0.5
    t = rng.random(n) < 0.5
    y = (rng.random(n) < 0.3 + u * (responder & t)).astype(float)
    return responder, t, y


def test_qini_of_a_perfect_ranking_is_about_u_over_8():
    responder, t, y = _half_uplift_population()
    q = qini_coefficient(responder.astype(float) + 1e-9 * np.arange(len(t)), t, y)
    assert q == pytest.approx(0.2 / 8, abs=0.006)


def test_random_scores_give_about_zero_and_auuc_random():
    responder, t, y = _half_uplift_population(seed=1)
    rng = np.random.default_rng(2)
    qs = [qini_coefficient(rng.random(len(t)), t, y) for _ in range(20)]
    assert abs(np.mean(qs)) < 0.003
    a = [auuc(rng.random(len(t)), t, y) for _ in range(20)]
    assert np.mean(a) == pytest.approx(auuc_random(t, y), abs=0.005)
    assert auuc(responder.astype(float), t, y) > auuc_random(t, y)


def test_uplift_curves_and_uplift_at_k():
    s = np.array([0.9, 0.8, 0.7, 0.6])
    t = np.array([1, 0, 1, 0], dtype=bool)
    y = np.array([1.0, 0.0, 1.0, 1.0])
    c = uplift_curves(s, t, y)
    assert c.loc[2, "lift"] == pytest.approx(1.0) and c.loc[4, "lift"] == pytest.approx(0.5)
    assert c.loc[4, "qini"] == pytest.approx(2 - 1 * 2 / 2)
    assert np.isnan(c.loc[1, "lift"])
    top = uplift_at_k(s, t, y, k=1.0)
    assert top["uplift"] == pytest.approx(0.5)


def test_lower_is_better_flips_the_ranking():
    """Churn: rank by the largest predicted reduction."""
    ds = cf.simulate.worlds.churn(12_000, randomized=True, random_state=3)
    train, test = ds.split(0.5, random_state=0)
    q = cf.Uplift("offer", "churned_6m", arms=("fee_waiver", "rate_bump"), control="none")
    res = DRLearner(random_state=0).fit(train.data).estimate(q)
    good = uplift_report(res, test.data, higher_is_better=False)
    bad = uplift_report(res, test.data, higher_is_better=True)
    assert (good["qini"] > 0).all()
    assert (good["auuc"] > good["auuc_random"]).all()
    assert (bad["qini"] < good["qini"]).all()


def test_policy_value():
    po = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    assert policy_value(["a", "b"], po) == 1.0
    assert policy_value(["b", "a"], po) == 0.0
    with pytest.raises(ValueError, match="no potential outcomes"):
        policy_value(["c", "a"], po)


# --------------------------------------------------------------------------- calibration
def _stub(scores_fn, query):
    """A result that predicts with ``scores_fn`` and was fitted on no rows."""
    return CATEResult(query=query, estimate=None, provenance=Provenance(), predictor=scores_fn)


def test_calibration_adjusts_for_the_graph_set_not_a_mediator():
    # t -> m -> y with confounder x: the data's covariates include the mediator m. Without the graph the
    # pseudo-outcomes adjust for m and measure the direct effect (1); with it they measure the total (1 + 2 * 1.5 = 4).
    from causal_finder.simulate import SCM, Custom, Gaussian, Linear, Logistic, simulate

    mechs = {
        "x": Linear({}, noise=Gaussian(1.0)),
        "t": Custom(
            lambda pa, e: (0.5 * pa["x"] + e > 0).astype(np.int64), parents=("x",), noise=Logistic(1.0), kind="binary"
        ),
        "m": Linear({"t": 2.0, "x": 0.5}, noise=Gaussian(1.0)),
        "y": Linear({"t": 1.0, "m": 1.5, "x": 1.0}, noise=Gaussian(1.0)),
    }
    ds = simulate(SCM(mechs), 6_000, 4, treatment="t", outcome="y", covariates=["x", "m"], name="mediated")
    q = cf.CATE("t", "y", (1, 0), by=("x",))
    flat = _stub(lambda d: pd.Series(np.zeros(len(d.index)), index=d.index), q)
    kw = {"outcome_model": "linear", "random_state": 0}
    naive = cate_calibration(flat, ds.data, **kw).blp.loc["ate"]
    right = cate_calibration(flat, ds.data, graph=ds.graph, **kw).blp.loc["ate"]
    assert abs(right["coef"] - 4.0) < 4 * right["se"]
    assert abs(naive["coef"] - 1.0) < 4 * naive["se"]


def test_calibration_of_true_scores_and_of_noise():
    ds = confounded_binary(8_000, seed=9)
    q = cf.CATE("t", "y", (1, 0), by=("x1", "x2", "x3"))
    perfect = _stub(lambda d: pd.Series(2 + d.frame["x1"].to_numpy(), index=d.index), q)
    rep = cate_calibration(perfect, ds.data, outcome_model="linear", random_state=0)
    b = rep.blp
    assert abs(b.loc["heterogeneity", "coef"] - 1) < 4 * b.loc["heterogeneity", "se"]
    assert abs(b.loc["ate", "coef"] - 2) < 4 * b.loc["ate", "se"]
    assert all(c.status is cf.Status.PASS for c in rep.checks)
    assert rep.gates["effect"].is_monotonic_increasing
    rng = np.random.default_rng(0)
    noise = _stub(lambda d: pd.Series(rng.normal(size=len(d)), index=d.index), q)
    rep = cate_calibration(noise, ds.data, outcome_model="linear", random_state=0)
    assert rep.checks[0].name == "heterogeneity_detected" and rep.checks[0].status is cf.Status.WARN
    # scores twice as spread out as the effects: slope about 1/2, flagged
    spread = _stub(lambda d: pd.Series(2 * (2 + d.frame["x1"].to_numpy()), index=d.index), q)
    rep = cate_calibration(spread, ds.data, outcome_model="linear", random_state=0)
    assert rep.blp.loc["heterogeneity", "coef"] == pytest.approx(0.5, abs=0.15)
    assert rep.checks[1].status is cf.Status.WARN


def test_boosting_final_model_is_accepted_as_an_estimator_object(split):
    train, test = split
    est = DRLearner(outcome_model="linear", final_model=HistGradientBoostingRegressor(max_iter=50)).fit(train.data)
    assert est.estimate().uncertainty is None
    assert len(est.predict(test.data)) == len(test)
