"""Time-to-event effects against known truth on the churn world (docs/design.md, Phase 3b).

- Kaplan-Meier: exact small cases, equality with the empirical survival without censoring, weights.
- The yes/no and time-to-churn answers agree where they should: without censoring before the horizon,
  Kaplan-Meier at the horizon is exactly one minus the share churned by then, and the doubly robust risk
  difference matches the AIPW estimate on the yes/no outcome.
- SurvivalAIPW recovers survival, risk and restricted-mean differences with confounding and with
  censoring that depends on the covariates.
- Failure modes: ignoring censoring (censored customers as non-churners) converges to the biased limit
  the simulator predicts; Kaplan-Meier with confounding is biased; IPW without a censoring model is
  biased when censoring depends on the covariates.
- Coverage (slow): survival and restricted-mean differences under independent and dependent censoring.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.core.variables import VariableSpec
from causal_finder.estimation import AIPW
from causal_finder.estimation.survival import (
    KaplanMeierEffect,
    SurvivalAIPW,
    SurvivalIPW,
    kaplan_meier,
    time_to_event_spec,
)

CONTRAST = ("fee_waiver", "none")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def query(measure="survival", horizon=6.0, contrast=CONTRAST):
    return cf.SurvivalEffect("offer", "churn", contrast, horizon=horizon, measure=measure)


def within(result, truth, k=4.0):
    return abs(result.estimate - truth) <= k * result.uncertainty.se


# --------------------------------------------------------------------------- Kaplan-Meier
def test_kaplan_meier_small_example_by_hand():
    # times 1, 2+, 3, 3, 4+, 5: at 1: 6 at risk, 1 event; at 3: 4 at risk, 2 events; at 5: 1 at risk, 1 event
    km = kaplan_meier([1, 2, 3, 3, 4, 5], [1, 0, 1, 1, 0, 1])
    np.testing.assert_allclose(km.times, [1, 3, 5])
    np.testing.assert_allclose(km.at_risk, [6, 4, 1])
    np.testing.assert_allclose(km.survival, [5 / 6, 5 / 6 * 2 / 4, 0.0])
    assert km.at(0.5) == 1.0 and km.at(1) == pytest.approx(5 / 6) and km.at(2.9) == pytest.approx(5 / 6)
    gw = 1 / (6 * 5) + 2 / (4 * 2)
    assert km.variance_at(3.5) == pytest.approx((5 / 12) ** 2 * gw)
    assert km.rmst(4) == pytest.approx(1 * 1 + 2 * 5 / 6 + 1 * 5 / 12)
    assert km.rmst(0.5) == pytest.approx(0.5)


def test_kaplan_meier_without_censoring_is_the_empirical_survival():
    rng = np.random.default_rng(0)
    t = rng.exponential(5, 3000).round(1)  # ties included
    km = kaplan_meier(t, np.ones_like(t))
    for h in (1.0, 3.3, 7.0, 12.0):
        assert km.at(h) == pytest.approx(np.mean(t > h))
        assert km.variance_at(h) == pytest.approx(np.mean(t > h) * np.mean(t <= h) / len(t))
        assert km.rmst(h) == pytest.approx(np.mean(np.minimum(t, h)))
        assert km.rmst_variance(h) == pytest.approx(np.var(np.minimum(t, h)) / len(t), rel=1e-6)


def test_weighted_kaplan_meier_equals_replication():
    rng = np.random.default_rng(1)
    t = rng.exponential(5, 300)
    e = (rng.random(300) < 0.7).astype(int)
    w = rng.integers(1, 4, 300)
    a = kaplan_meier(t, e, weights=w)
    b = kaplan_meier(np.repeat(t, w), np.repeat(e, w))
    np.testing.assert_allclose(a.survival, b.survival)
    assert np.isnan(a.greenwood).all()


def test_kaplan_meier_input_errors():
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1, 2])
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1])
    with pytest.raises(ValueError):
        kaplan_meier([1, np.nan], [1, 0])
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1, 0], weights=[-1, 1])


# --------------------------------------------------------------------------- yes/no and time to churn agree
def test_kaplan_meier_at_the_horizon_is_the_yes_no_share_without_early_censoring():
    ds = cf.simulate.worlds.churn(n=20_000, randomized=True, random_state=3)
    est = KaplanMeierEffect().fit(ds.data)
    f = ds.data.frame
    assert (f.loc[f["churned"] == 0, "months_observed"] >= 6).all()  # no censoring before the horizon
    for arm in ("none", "fee_waiver", "rate_bump"):
        assert est.curves_[arm].at(6.0) == pytest.approx(1 - f.loc[f["offer"] == arm, "churned_6m"].mean())
    r = est.estimate(query("risk"))
    share = f.groupby("offer")["churned_6m"].mean()
    assert r.estimate == pytest.approx(share["fee_waiver"] - share["none"])
    assert within(r, ds.truth.answer(query("risk")))
    assert within(est.estimate(query("rmst")), ds.truth.answer(query("rmst")))


def test_doubly_robust_risk_difference_matches_aipw_on_the_yes_no_outcome():
    ds = cf.simulate.worlds.churn(n=20_000, random_state=4)
    surv = SurvivalAIPW(random_state=0).fit(ds.data).estimate(query("risk"))
    yes_no = AIPW(outcome_model="linear", random_state=0).fit(ds.data).estimate(cf.ATE("offer", "churned_6m", CONTRAST))
    truth = ds.truth.answer(query("risk"))
    assert truth == pytest.approx(ds.truth.answer(cf.ATE("offer", "churned_6m", CONTRAST)))
    assert within(surv, truth) and within(yes_no, truth)
    assert abs(surv.estimate - yes_no.estimate) < 0.5 * surv.uncertainty.se


# --------------------------------------------------------------------------- known truth
@pytest.mark.parametrize("world", [{}, {"dropout": 0.08, "dropout_by": 1.0}])
def test_survival_aipw_recovers_the_truth_with_confounding_and_censoring(world):
    ds = cf.simulate.worlds.churn(n=20_000, random_state=5, **world)
    est = SurvivalAIPW(random_state=0).fit(ds.data)
    for measure in ("survival", "risk", "rmst"):
        r = est.estimate(query(measure))
        assert within(r, ds.truth.answer(query(measure))), (measure, r.estimate, ds.truth.answer(query(measure)))
    assert est.estimate(query("risk")).estimate == pytest.approx(-est.estimate(query("survival")).estimate)
    other = est.estimate(query(contrast=("rate_bump", "none")))
    assert within(other, ds.truth.answer(query(contrast=("rate_bump", "none"))))
    # Kaplan-Meier ignores the confounding and misses
    km = KaplanMeierEffect().fit(ds.data).estimate(query())
    assert abs(km.estimate - ds.truth.answer(query())) > 3 * km.uncertainty.se


def test_survival_ipw_needs_the_censoring_model_when_censoring_depends_on_covariates():
    ds = cf.simulate.worlds.churn(n=20_000, random_state=6, dropout=0.08, dropout_by=1.0)
    truth = ds.truth.answer(query())
    good = SurvivalIPW(random_state=0).fit(ds.data).estimate(query())
    bad = SurvivalIPW(censoring_model=None, random_state=0).fit(ds.data).estimate(query())
    assert within(good, truth)
    assert abs(bad.estimate - truth) > 5 * good.uncertainty.se
    # with censoring independent of the covariates, no censoring model is needed
    ds2 = cf.simulate.worlds.churn(n=20_000, random_state=6, dropout=0.08)
    plain = SurvivalIPW(censoring_model=None, random_state=0).fit(ds2.data).estimate(query())
    assert within(plain, ds2.truth.answer(query()))


def test_ignoring_censoring_gives_the_biased_limit_the_simulator_predicts():
    """Counting customers censored before the horizon as non-churners: AIPW on that yes/no outcome
    converges to the effect on "churn observed by the horizon", not on churn."""
    ds = cf.simulate.worlds.churn(n=40_000, random_state=7, dropout=0.15, dropout_by=1.0)
    f = ds.data.frame
    naive_y = ((f["churned"] == 1) & (f["months_observed"] <= 6)).astype(int)
    data = ds.data.with_columns({"churn_seen_6m": naive_y.to_numpy()})
    data.outcome = "churn_seen_6m"
    naive = AIPW(outcome_model="linear", random_state=0).fit(data).estimate(cf.ATE("offer", "churn_seen_6m", CONTRAST))
    cf_a = ds.truth.answer(cf.Counterfactual(do={"offer": CONTRAST[0]}, outcome=("churn_time", "censor_time")))
    cf_b = ds.truth.answer(cf.Counterfactual(do={"offer": CONTRAST[1]}, outcome=("churn_time", "censor_time")))

    def seen(c):
        return ((c["churn_time"] <= 6) & (c["churn_time"] <= c["censor_time"])).mean()

    limit = seen(cf_a) - seen(cf_b)
    truth = ds.truth.answer(query("risk"))
    assert within(naive, limit)
    assert abs(limit - truth) > 0.004  # censoring hides churn, more in the low-engagement fee-waiver arm
    good = SurvivalAIPW(random_state=0).fit(ds.data).estimate(query("risk"))
    assert within(good, truth)
    assert abs(naive.estimate - truth) > abs(good.estimate - truth)


def test_boosting_and_custom_hazard_models():
    from sklearn.linear_model import PoissonRegressor

    ds = cf.simulate.worlds.churn(n=6000, random_state=8, dropout=0.05)
    truth = ds.truth.answer(query())
    a = SurvivalAIPW(event_model="boosting", censoring_model="boosting", random_state=0).fit(ds.data)
    assert within(a.estimate(query()), truth)
    assert a.estimate(query()).diagnostics["nuisance_models"].value["event_model"] == "HistGradientBoostingRegressor"
    b = SurvivalAIPW(event_model=PoissonRegressor(alpha=1e-6, max_iter=1000), random_state=0).fit(ds.data)
    assert within(b.estimate(query()), truth)


# --------------------------------------------------------------------------- checks, roles and errors
def test_checks_report_follow_up_censoring_and_weights():
    ds = cf.simulate.worlds.churn(n=8000, random_state=9, dropout=0.3, dropout_by=1.5)
    r = SurvivalAIPW(random_state=0).fit(ds.data).estimate(query())
    assert r.diagnostics["censoring_weights"].status == "warn"
    assert r.diagnostics["censoring"].value["none"] > 0.3
    assert r.diagnostics["follow_up"].status == "pass"
    late = SurvivalAIPW(random_state=0).fit(ds.data).estimate(query(horizon=30.0))
    assert late.diagnostics["follow_up"].status == "fail"  # no one is followed beyond 24 months
    names = [a.name for a in r.assumptions]
    assert any("censoring is independent" in n for n in names)


def test_horizons_are_fitted_on_demand_and_cached():
    ds = cf.simulate.worlds.churn(n=4000, random_state=10)
    est = SurvivalAIPW(random_state=0).fit(ds.data)
    assert est.nuisance_ == {}
    est.estimate(query(horizon=3.0))
    est.estimate(query(horizon=6.0, measure="rmst"))
    assert set(est.nuisance_) == {3.0, 6.0}
    with pytest.raises(ValueError, match="horizon"):
        est.estimate()
    fixed = SurvivalAIPW(horizon=6.0, random_state=0).fit(ds.data)
    assert set(fixed.nuisance_) == {6.0}
    with pytest.raises(ValueError, match="contrast"):
        fixed.estimate()  # three arms: say which contrast
    two = cf.simulate.worlds.churn(n=4000, offers=("none", "fee_waiver"), random_state=10)
    r = SurvivalAIPW(horizon=6.0, random_state=0).fit(two.data).estimate()
    assert r.query == cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0)


def test_same_seed_same_answer():
    ds = cf.simulate.worlds.churn(n=3000, random_state=11, dropout=0.05)
    a = SurvivalAIPW(random_state=3).fit(ds.data).estimate(query()).estimate
    b = SurvivalAIPW(random_state=3).fit(ds.data).estimate(query()).estimate
    assert a == b


def test_roles_and_errors():
    ds = cf.simulate.worlds.churn(n=2000, random_state=12)
    assert time_to_event_spec(ds.data, None).name == "churn"
    est = SurvivalAIPW(random_state=0).fit(ds.data)
    with pytest.raises(TypeError):
        est.estimate(cf.ATE("offer", "churned_6m", CONTRAST))
    with pytest.raises(ValueError, match="fitted for"):
        est.estimate(cf.SurvivalEffect("offer", "other", CONTRAST, horizon=6.0))
    with pytest.raises(ValueError, match="population"):
        est.estimate(cf.SurvivalEffect("offer", "churn", CONTRAST, horizon=6.0, population="treated"))
    with pytest.raises(ValueError):
        SurvivalAIPW(outcome="churned_6m").fit(ds.data)
    plain = cf.CausalData(ds.data.frame, treatment="offer", outcome="churned_6m")
    plain.specs.pop("churn", None)
    with pytest.raises(ValueError, match="no time-to-event"):
        SurvivalAIPW().fit(plain)
    f = ds.data.frame.assign(m2=ds.data.frame["months_observed"])
    two = cf.CausalData(
        f,
        treatment="offer",
        outcome="churned_6m",
        covariates=list(ds.data.covariates),
        types={
            "churn": VariableSpec("churn", "time_to_event", duration="months_observed", event="churned"),
            "churn2": VariableSpec("churn2", "time_to_event", duration="m2", event="churned"),
        },
    )
    with pytest.raises(ValueError, match="several"):
        SurvivalAIPW().fit(two)
    assert SurvivalAIPW(outcome="churn2", random_state=0).fit(two).spec_.name == "churn2"
    for bad in ({"n_folds": 1}, {"n_intervals": 0}, {"clip": 0.6}, {"censoring_clip": 0}, {"time_basis": "x"}):
        with pytest.raises(ValueError):
            SurvivalAIPW(**bad).fit(ds.data)
    with pytest.raises(ValueError, match="shortcut"):
        SurvivalAIPW(event_model="forest").fit(ds.data).estimate(query())


def test_kaplan_meier_effect_balance_check_flags_confounding():
    ds = cf.simulate.worlds.churn(n=8000, random_state=13)
    r = KaplanMeierEffect().fit(ds.data).estimate(query())
    assert r.diagnostics["balance"].status == "warn"
    rnd = cf.simulate.worlds.churn(n=8000, randomized=True, random_state=13)
    assert KaplanMeierEffect().fit(rnd.data).estimate(query()).diagnostics["balance"].status == "pass"
    assert pd.notna(r.uncertainty.se)


# --------------------------------------------------------------------------- coverage (slow)
@pytest.mark.slow
@pytest.mark.parametrize("world", [{"dropout": 0.05}, {"dropout": 0.08, "dropout_by": 1.0}])
def test_survival_aipw_coverage(world):
    reps = 200
    hits = {"survival": 0, "rmst": 0}
    errors = []
    for r in range(reps):
        ds = cf.simulate.worlds.churn(n=4000, random_state=50_000 + r, **world)
        est = SurvivalAIPW(horizon=6.0, random_state=r).fit(ds.data)
        for m in hits:
            res = est.estimate(query(m))
            truth = ds.truth.answer(query(m))
            lo, hi = res.ci()
            hits[m] += lo <= truth <= hi
            if m == "survival":
                errors.append(res.estimate - truth)
    for m, h in hits.items():
        # the truth is the effect in the sample at hand, so intervals for the superpopulation can over-cover
        assert 0.91 <= h / reps <= 0.99, (m, h / reps)
    errors = np.asarray(errors)
    assert abs(errors.mean()) < 3 * errors.std() / np.sqrt(reps)  # no bias beyond Monte Carlo noise


@pytest.mark.slow
def test_kaplan_meier_effect_coverage_when_randomised():
    reps, hits = 300, {"survival": 0, "rmst": 0}
    for r in range(reps):
        ds = cf.simulate.worlds.churn(n=3000, randomized=True, dropout=0.05, random_state=51_000 + r)
        est = KaplanMeierEffect().fit(ds.data)
        for m in hits:
            lo, hi = est.estimate(query(m)).ci()
            hits[m] += lo <= ds.truth.answer(query(m)) <= hi
    for m, h in hits.items():
        assert 0.92 <= h / reps <= 0.98, (m, h / reps)


@pytest.mark.slow
def test_survival_ipw_interval_is_conservative():
    reps, hits = 150, 0
    for r in range(reps):
        ds = cf.simulate.worlds.churn(n=4000, random_state=52_000 + r, dropout=0.08, dropout_by=1.0)
        res = SurvivalIPW(horizon=6.0, random_state=r).fit(ds.data).estimate(query())
        lo, hi = res.ci()
        hits += lo <= ds.truth.answer(query()) <= hi
    assert hits / reps >= 0.94


def test_churn_world_dependent_dropout():
    ds = cf.simulate.worlds.churn(n=20_000, dropout=0.08, dropout_by=1.0, random_state=14)
    full = ds.full
    low = full["engagement"] < full["engagement"].median()
    # less engaged customers drop out sooner; churn and drop-out are independent given engagement
    assert full.loc[low, "dropout_time"].median() > 0
    assert full.loc[low, "dropout_time"].median() < 0.6 * full.loc[~low, "dropout_time"].median()
    assert "dropout_time" not in ds.data.frame.columns
    with pytest.raises(ValueError, match="dropout_by"):
        cf.simulate.worlds.churn(n=100, dropout_by=1.0)
