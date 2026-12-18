"""Variance reduction with pre-period data: CUPED and CUPAC (docs/design.md, Section 10.10).

Known truth on campaign_2x2(pre_period=rho): adjusted estimates are unbiased, intervals cover, and the
standard error shrinks by about sqrt(1 - rho^2); a covariate affected by the campaign biases the estimate
and the balance check warns. Reference: cuped() equals ANCOVA by OLS.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, CampaignPlan, CupedResult, cuped, power
from causal_finder.simulate.worlds import campaign_2x2

RULE = "campaign effect (rule), ITT"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def world(seed=0, rho=0.8, outcome="continuous", n_base=60_000, volume=6_000, **kw):
    kw.setdefault("holdout_share", 0.5)
    ds = campaign_2x2(n_base=n_base, volume=volume, outcome=outcome, pre_period=rho, random_state=seed, **kw)
    data = cf.CausalData(ds.data.frame, treatment="contacted", outcome=ds.data.outcome, covariates=["pre_period"])
    return ds, data


# --------------------------------------------------------------------------- the transform
def test_cuped_equals_ancova():
    rng = np.random.default_rng(0)
    n = 5_000
    x = rng.normal(size=(n, 2))
    z = rng.random(n) < 0.3
    y = 3 + 2 * x[:, 0] - x[:, 1] + 0.5 * z + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x0": x[:, 0], "x1": x[:, 1], "group": np.where(z, "campaign", "holdout")})
    res = cuped(df, outcome="y", covariates=["x0", "x1"], groups="group")
    assert isinstance(res, CupedResult)
    # ANCOVA: y ~ 1 + z + x; its z coefficient is the CUPED difference, its x coefficients are theta
    A = np.column_stack([np.ones(n), z, x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    assert res.effect == pytest.approx(beta[1], abs=1e-10)
    assert res.theta.to_numpy() == pytest.approx(beta[2:], abs=1e-10)
    assert res.variance_reduction == pytest.approx(5 / 6, abs=0.02)  # Var(2 x0 - x1) = 5, noise 1
    assert res.adjusted.index.equals(df.index)
    # the adjusted outcome keeps the overall mean
    assert res.adjusted.mean() == pytest.approx(y.mean())
    # without groups: theta over all rows, no effect
    assert cuped(df, outcome="y", covariates=["x0"]).effect is None


def test_cuped_on_causal_data_and_missing_values():
    ds, data = world(seed=1, n_base=20_000, volume=2_000)
    f = ds.data.frame
    one = cf.CausalData(f[f["selection_arm"] == "rule"], outcome="spend", covariates=["pre_period"])
    res = cuped(one, groups="group")
    assert res.theta.index.tolist() == ["pre_period"]
    holes = f.assign(pre_period=f["pre_period"].mask(np.arange(len(f)) % 7 == 0))
    with pytest.raises(ValueError, match="missing"):
        cuped(holes, outcome="spend", covariates=["pre_period"])
    filled = cuped(holes, outcome="spend", covariates=["pre_period"], missing="indicator")
    assert filled.theta.index.tolist() == ["pre_period", "pre_period missing"]
    with pytest.raises(ValueError, match="covariate"):
        cuped(one, covariates=[])


@pytest.mark.reference
def test_cuped_matches_statsmodels_ols():
    sm = pytest.importorskip("statsmodels.api")
    ds, _ = world(seed=2, n_base=20_000, volume=2_000)
    f = ds.data.frame
    f = f[f["selection_arm"] == "model"]
    res = cuped(f, outcome="spend", covariates=["pre_period", "value"], groups="group")
    X = sm.add_constant(np.column_stack([(f["group"] == "campaign").astype(float), f[["pre_period", "value"]]]))
    fit = sm.OLS(f["spend"].to_numpy(), X).fit()
    assert res.effect == pytest.approx(fit.params[1], abs=1e-9)
    assert res.theta.to_numpy() == pytest.approx(fit.params[2:], abs=1e-9)


# --------------------------------------------------------------------------- the estimator
def test_lin_and_cupac_shrink_the_standard_error_by_the_known_amount():
    ds, data = world(seed=3, rho=0.8, n_base=200_000, volume=20_000)
    raw = CampaignEstimator(ds.design, estimands=("itt",)).fit(data).estimate().table()
    for adjust in ("lin", "cupac"):
        res = CampaignEstimator(ds.design, estimands=("itt",), adjust=adjust, random_state=0).fit(data).estimate()
        t = res.table()
        for arm in ("rule", "model"):
            name = f"campaign effect ({arm}), ITT"
            ratio = t.loc[name, "se"] / raw.loc[name, "se"]
            assert ratio == pytest.approx(math.sqrt(1 - 0.8**2), abs=0.05), (adjust, arm, ratio)
            chk = res.diagnostics[f"variance_reduction[{arm}]"]
            assert chk.status == "pass" and chk.value["se_ratio"] == pytest.approx(ratio)
            assert abs(t.loc[name, "estimate"] - ds.truth[arm, "itt"]) < 4 * t.loc[name, "se"]


def test_cupac_beats_lin_when_the_signal_is_not_linear():
    rng = np.random.default_rng(4)
    n = 20_000
    x = rng.uniform(-2, 2, n)
    z = rng.random(n) < 0.5
    y = 10 * np.abs(x) + 1.0 * z + rng.normal(size=n)  # E[y | x] is not linear in x
    df = pd.DataFrame(
        {"arm": "all", "group": np.where(z, "campaign", "holdout"), "contacted": z.astype(int), "y": y, "x": x}
    )
    data = cf.CausalData(df, treatment="contacted", outcome="y", covariates=["x"])
    design = cf.FactorialCampaign(selection="arm", assigned="group", contacted="contacted")
    se = {}
    for adjust in (None, "lin", "cupac"):
        t = CampaignEstimator(design, estimands=("itt",), adjust=adjust, random_state=0).fit(data).estimate().table()
        se[adjust] = t.loc["campaign effect (all), ITT", "se"]
        assert abs(t.loc["campaign effect (all), ITT", "estimate"] - 1.0) < 4 * se[adjust]
    assert se["lin"] > 0.95 * se[None]  # |x| is uncorrelated with x
    assert se["cupac"] < 0.25 * se[None]


def test_cupac_learner_never_sees_assignment():
    ds, data = world(seed=5, n_base=20_000, volume=2_000)
    shuffled = data.with_columns({"group": np.random.default_rng(0).permutation(data.frame["group"].to_numpy())})
    a = CampaignEstimator(ds.design, adjust="cupac", random_state=1).fit(data)
    b = CampaignEstimator(ds.design, adjust="cupac", random_state=1).fit(shuffled)
    assert np.array_equal(a.cupac_prediction_, b.cupac_prediction_)


def test_missing_pre_period_with_indicator():
    ds, data = world(seed=6, n_base=80_000, volume=8_000)
    f = data.frame
    new = np.random.default_rng(1).random(len(f)) < 0.2  # new customers: no pre-period
    holes = cf.CausalData(
        f.assign(pre_period=f["pre_period"].mask(new)),
        treatment="contacted",
        outcome="spend",
        covariates=["pre_period"],
    )
    with pytest.raises(ValueError, match="missing"):
        CampaignEstimator(ds.design, adjust="lin").fit(holes)
    res = CampaignEstimator(ds.design, adjust="lin", missing="indicator").fit(holes).estimate()
    t = res.table()
    full = CampaignEstimator(ds.design, adjust="lin").fit(data).estimate().table()
    raw = CampaignEstimator(ds.design).fit(data).estimate().table()
    assert full.loc[RULE, "se"] < t.loc[RULE, "se"] < raw.loc[RULE, "se"]
    assert abs(t.loc[RULE, "estimate"] - ds.truth["rule", "itt"]) < 4 * t.loc[RULE, "se"]


def test_post_treatment_covariate_biases_and_the_balance_check_warns():
    """Failure mode: a "pre-period" balance measured after the first contact."""
    ds, _ = world(seed=7, n_base=100_000, volume=10_000)
    f = ds.data.frame
    leaked = f.assign(balance_after=f["pre_period"] + 0.5 * f["contacted"])
    data = cf.CausalData(leaked, treatment="contacted", outcome="spend", covariates=["balance_after"])
    res = CampaignEstimator(ds.design, adjust="lin").fit(data).estimate()
    t = res.table()
    assert res.diagnostics["holdout_balance[rule]"].status == "warn"
    assert t.loc[RULE, "estimate"] < ds.truth["rule", "itt"] - 4 * t.loc[RULE, "se"]  # adjusted away


def test_adjustment_that_only_adds_noise_warns():
    ds = campaign_2x2(n_base=4_000, volume=400, holdout_share=0.5, outcome="continuous", random_state=8)
    rng = np.random.default_rng(0)
    f = ds.data.frame
    noise = pd.DataFrame(rng.normal(size=(len(f), 60)), columns=[f"n{i}" for i in range(60)], index=f.index)
    data = cf.CausalData(pd.concat([f, noise], axis=1), treatment="contacted", outcome="spend", covariates=list(noise))
    res = CampaignEstimator(ds.design, estimands=("itt",), adjust="lin").fit(data).estimate()
    assert "warn" in {res.diagnostics[f"variance_reduction[{a}]"].status for a in ("rule", "model")}


def test_errors():
    ds, data = world(seed=9, n_base=20_000, volume=2_000)
    with pytest.raises(ValueError, match="adjust"):
        CampaignEstimator(ds.design, adjust="cuped").fit(data)
    with pytest.raises(ValueError, match="missing"):
        CampaignEstimator(ds.design, missing="drop").fit(data)
    with pytest.raises(ValueError, match="pre_period"):
        campaign_2x2(pre_period=1.0)


def test_pre_period_leaves_the_rest_of_the_world_unchanged():
    a = campaign_2x2(n_base=20_000, volume=2_000, random_state=10)
    b = campaign_2x2(n_base=20_000, volume=2_000, random_state=10, pre_period=0.5)
    cols = list(a.data.frame.columns)
    pd.testing.assert_frame_equal(a.data.frame, b.data.frame[cols])
    assert "pre_period" in b.data.covariates and "pre_period" not in a.data.covariates
    pre = b.full.groupby("selection_arm")["pre_period"]
    assert pre.mean().abs().max() < 0.1 and (pre.std() - 1).abs().max() < 0.1


# --------------------------------------------------------------------------- closing the loop with power
def test_variance_reduction_feeds_the_next_plan():
    ds, data = world(seed=11, n_base=100_000, volume=10_000)
    res = CampaignEstimator(ds.design, estimands=("itt",), adjust="lin").fit(data).estimate()
    vr = res.diagnostics["variance_reduction[rule]"].value["variance_reduction"]
    f = data.frame
    hold = f[(f["selection_arm"] == "rule") & (f["group"] == "holdout")]["spend"]
    plan = CampaignPlan(
        arms={"rule": 10_000},
        holdout_share=0.5,
        outcome="continuous",
        baseline=hold.mean(),
        sd=hold.std(),
        effect=ds.truth["rule", "itt"],
        r2=vr,
    )
    predicted = power(plan).row(RULE)["se"]
    assert predicted == pytest.approx(res.row(RULE)["se"], rel=0.10)


# --------------------------------------------------------------------------- Monte Carlo
@pytest.mark.slow
@pytest.mark.parametrize("outcome", ["continuous", "binary"])
def test_unbiased_and_nominal_coverage_over_replications(outcome):
    R = 200
    rows = {adj: [] for adj in (None, "lin", "cupac")}
    for seed in range(R):
        ds, data = world(seed=100 + seed, outcome=outcome, n_base=30_000, volume=3_000)
        for adj in rows:
            t = CampaignEstimator(ds.design, estimands=("itt",), adjust=adj, random_state=seed).fit(data).estimate()
            r = t.table().loc[RULE]
            rows[adj].append(
                (r["estimate"] - ds.truth["rule", "itt"], r["ci_low"], r["ci_high"], ds.truth["rule", "itt"], r["se"])
            )
    for adj, v in rows.items():
        a = np.array(v)
        err = a[:, 0]
        assert abs(err.mean()) < 3.5 * err.std(ddof=1) / math.sqrt(R), (outcome, adj, err.mean())
        cover = ((a[:, 1] <= a[:, 3]) & (a[:, 3] <= a[:, 2])).mean()
        assert 0.91 <= cover <= 0.985, (outcome, adj, cover)
