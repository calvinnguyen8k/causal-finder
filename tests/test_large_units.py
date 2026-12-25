"""Estimates must not depend on the units of a covariate, such as a balance in a currency with large numbers.

Before the fix, a balance of about 1e8 made least squares lose its constant: ``CampaignEstimator(adjust="lin")``
returned an effect of 0 with a standard error of 0.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.inspection import partial_dependence

import causal_finder as cf
from causal_finder.agents import Bernoulli, ExposureRegression, TwoStageSaturation, stochastic_block
from causal_finder.core.design import HistGradientBoostingRegressor, gram_inverse, is_collinear, least_squares
from causal_finder.discovery import Granger
from causal_finder.discovery.lingam import prune
from causal_finder.estimation import AIPW, DRLearner, RegressionAdjustment, RLearner, TwoStageLS
from causal_finder.estimation.iv import anderson_rubin, first_stage, hc2, tsls
from causal_finder.experiments import CampaignEstimator, CampaignPlan, cuped
from causal_finder.futures import ScenarioSimulator
from causal_finder.futures.policy import rule_arms
from causal_finder.simulate.mechanisms import Gaussian, Linear
from causal_finder.validate import linear_sensitivity

UNITS = (1e-10, 1e6, 1e8, 1e10)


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
    for unit in UNITS:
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
    for unit in UNITS:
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
    for unit in UNITS:
        _, large = panel(unit)
        sim = ScenarioSimulator(graph).fit(large)
        order = [p[0] for p in small.design_["y"]]
        back = np.array([1.0] + [unit if p == "x" else 1.0 for p in order])
        assert sim.cov_["y"] * np.outer(back, back) == pytest.approx(small.cov_["y"], rel=1e-6)
        drawn, _ = sim._draw_parameters(np.random.default_rng(0))["y"]
        assert drawn.std(axis=0) * back == pytest.approx(np.sqrt(np.diag(small.cov_["y"])), rel=0.15)
        assert set(Granger(lags=2).fit(large).graph_.edges) == set(edges)


@pytest.mark.parametrize("method", ["ttest", "adaptive_lasso"])
def test_lingam_pruning(method):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(2_000, 2)) + 3
    y = X @ [1.0, 1.0] + rng.uniform(size=2_000)
    small = prune(y, X, method, 0.01)
    assert (small > 0.8).all()
    for unit in UNITS:
        assert prune(y, X * [unit, 1.0], method, 0.01) * [unit, 1.0] == pytest.approx(small, rel=1e-6)


@pytest.mark.parametrize("clustered", [False, True])
def test_network_regression(clustered):
    A, blocks = stochastic_block([20] * 30, 0.3, 0.0, random_state=0)
    n = A.shape[0]
    design = TwoStageSaturation(clusters=blocks, saturations=(0.0, 0.5)) if clustered else Bernoulli(n=n, p=0.5)
    t = np.asarray(design.draw(1).treatment)
    act = np.random.default_rng(0).normal(size=n)
    y = t + act + np.random.default_rng(1).normal(size=n)

    def effects(unit):
        f = pd.DataFrame({"t": t, "y": y, "balance": unit * (act + 3)})
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=["balance"], network=A)
        r = ExposureRegression(design).fit(data).estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0))
        return np.concatenate([r.estimate.to_numpy(float), r.uncertainty.se.to_numpy(float)])

    small = effects(1.0)
    for unit in UNITS:
        assert effects(unit) == pytest.approx(small, rel=1e-6)


def test_instruments_in_different_units():
    rng = np.random.default_rng(0)
    n = 3_000
    z = rng.normal(size=(n, 2))
    hidden = rng.normal(size=n)
    d = z @ [0.3, 0.1] + hidden + rng.normal(size=n)
    y = d + hidden + rng.normal(size=n)

    def results(unit):
        f = pd.DataFrame({"d": d, "y": y, "strong": z[:, 0] * unit, "weak": z[:, 1]})
        est = TwoStageLS(["strong", "weak"]).fit(cf.CausalData(f, treatment="d", outcome="y"))
        r = est.estimate()
        strength = first_stage(d, f[["strong", "weak"]].to_numpy(), np.ones((n, 1)))["F"]
        return [r.estimate, r.uncertainty.se, strength, *est.anderson_rubin(0.95).as_interval()]

    small = results(1.0)
    for unit in UNITS:
        assert results(unit) == pytest.approx(small, rel=1e-6)


@pytest.mark.parametrize("offset", [2e7, 1e9])
def test_a_covariate_far_from_zero(offset):
    """A date or an account number: its spread is tiny next to its size, and it still confounds."""
    rng = np.random.default_rng(0)
    n = 4_000
    x = np.round(rng.normal(size=n), 3)
    t = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
    y = t + 3 * x + rng.normal(size=n)

    def results(shift):
        f = pd.DataFrame({"t": t, "y": y, "x": x + shift, "z": t})
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=["x"])
        out = []
        for est in (RegressionAdjustment(), TwoStageLS("z"), AIPW(outcome_model="linear", random_state=0)):
            r = est.fit(data).estimate()
            out += [r.estimate, r.uncertainty.se]
        return out

    assert results(offset) == pytest.approx(results(0.0), rel=1e-4)


def test_collinear_covariates_are_still_reported():
    data = two_covariates(1e8)
    f = data.frame.assign(twice=lambda d: 2 * d["balance"] + 5)
    r = RegressionAdjustment().fit(cf.CausalData(f, treatment="t", outcome="y", covariates=["balance", "act", "twice"]))
    alone = RegressionAdjustment().fit(data).estimate()
    r = r.estimate()
    assert r.diagnostics["collinearity"].status.value == "warn"
    assert "collinearity" not in alone.diagnostics
    assert [r.estimate, r.uncertainty.se] == pytest.approx([alone.estimate, alone.uncertainty.se], rel=1e-6)


def test_long_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(1_000_000, 2)) + 3
    y = X @ [1.0, 1.0] + rng.uniform(size=len(X))
    assert prune(y, X * [1e9, 1.0], "ttest", 0.01) * [1e9, 1.0] == pytest.approx([1.0, 1.0], abs=0.01)


# --------------------------------------------------------------------------- what the rescaling must not break
def test_a_covariate_that_is_constant_within_an_arm_is_ignored():
    rng = np.random.default_rng(0)
    n = 4_000
    f = pd.DataFrame({"arm": np.repeat(["a", "b"], n // 2), "z": rng.integers(0, 2, n), "x": rng.normal(size=n)})
    f["group"] = np.where(f["z"] == 1, "campaign", "holdout")
    f["y"] = f["z"] + f["x"] + rng.normal(size=n)
    design = cf.FactorialCampaign("arm", "group")

    def itt(frame, covariates):
        est = CampaignEstimator(design, estimands=("itt",), adjust="lin")
        t = est.fit(cf.CausalData(frame, outcome="y", covariates=covariates)).estimate().table()
        return t[["estimate", "se"]].to_numpy().ravel()

    expected = itt(f, ["x"])
    for fixed in (0.1, 0.1e9, np.where(f["arm"] == "a", 0.1, 0.7)):
        assert itt(f.assign(fixed=fixed), ["x", "fixed"]) == pytest.approx(expected, rel=1e-9)
    by_group = f.assign(fixed=np.where(f["z"] == 1, 0.3, 0.1))
    data = cf.CausalData(by_group, outcome="y", covariates=["x", "fixed"])
    alone = cuped(data, covariates=["x"], groups="group").effect
    assert cuped(data, groups="group").effect == pytest.approx(alone, rel=1e-9)


def test_a_small_difference_between_two_large_covariates_still_adjusts():
    """A total before and after a small change: the change confounds."""
    rng = np.random.default_rng(0)
    n = 3_000
    total, change, z = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    t = (change + z + rng.normal(size=n) > 0).astype(int)
    y = t + 3 * change + rng.normal(size=n)
    f = pd.DataFrame({"t": t, "y": y, "z": z, "before": total, "after": total + 1e-6 * change})
    data = cf.CausalData(f, treatment="t", outcome="y", covariates=["before", "after"])
    for est in (RegressionAdjustment(), TwoStageLS("z")):
        r = est.fit(data).estimate()
        assert "collinearity" not in r.diagnostics
        assert abs(r.estimate - 1) < 4 * r.uncertainty.se < 0.5
    direct = np.linalg.lstsq(np.column_stack([t, np.ones(n), total, change]), y, rcond=None)[0][0]
    assert linear_sensitivity(data).estimate == pytest.approx(direct, rel=1e-6)


def test_intervals_of_the_cate_far_from_zero():
    def se(offset):
        f = two_covariates(1.0).frame.assign(act=lambda d: np.round(d["act"], 3) + offset)
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=["balance", "act"])
        est = DRLearner(outcome_model="linear", final_model="linear", random_state=0).fit(data)
        return est.predict_interval(data)["se"].to_numpy()

    small = se(0.0)
    for offset in (2e7, 1e8, 1e9):
        assert se(offset) == pytest.approx(small, rel=1e-4)


def test_no_first_stage_is_not_rescaled_into_one():
    data = two_covariates(1.0).frame.assign(z=0.3)
    est = TwoStageLS("z").fit(cf.CausalData(data, treatment="t", outcome="y", covariates=["act"]))
    assert np.isnan(est.estimate().estimate) and est.first_["F"] == 0
    # every holdout was contacted: assignment changed nothing
    f = world(1.0).assign(contacted=1)
    r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted")).fit(cf.CausalData(f, outcome="y"))
    r = r.estimate()
    assert r.arms["first_stage_F"].to_list() == [0.0]
    assert [c.status.value for c in r.diagnostics if c.name.startswith("first_stage")] == ["warn"]


@pytest.mark.parametrize("eps", [1e-7, 1e-8, 1e-9, 1e-10, 0.0])
def test_nearly_identical_covariates_leave_the_treatment_effect_alone(eps):
    """One amount in two currencies, say, equal up to rounding."""
    f = world(1.0)
    f["again"] = f["balance"] + eps * np.random.default_rng(1).normal(size=len(f))
    design = cf.FactorialCampaign("arm", "group", "contacted")

    def results(covariates):
        t = CampaignEstimator(design, adjust="lin").fit(cf.CausalData(f, outcome="y", covariates=covariates)).estimate()
        out = list(t.table().loc[lambda t: t["causal"], ["estimate", "se"]].to_numpy().ravel())
        data = cf.CausalData(f, treatment="contacted", outcome="y", covariates=covariates)
        for est in (RegressionAdjustment(), TwoStageLS("z")):
            r = est.fit(data).estimate()
            out += [r.estimate, r.uncertainty.se]
        return out

    assert results(["balance", "again"]) == pytest.approx(results(["balance"]), rel=0.02)


def test_more_columns_than_rows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 30))
    assert X @ gram_inverse(X) @ X.T @ X == pytest.approx(X)
    assert is_collinear(X) and not is_collinear(X[:, :10])
    f = pd.DataFrame(X, columns=[f"x{i}" for i in range(30)]).assign(t=np.arange(20) % 2, y=X[:, 0])
    with pytest.raises(ValueError, match="collinear"):
        linear_sensitivity(cf.CausalData(f, treatment="t", outcome="y", covariates=[f"x{i}" for i in range(30)]))


def test_cuped_with_a_missing_group_label():
    f = world(1.0)
    whole = cuped(cf.CausalData(f, outcome="y", covariates=["balance"]), groups="group").theta
    f.loc[0, "group"] = np.nan
    some = cuped(cf.CausalData(f, outcome="y", covariates=["balance"]), groups="group").theta
    assert np.ravel(some) == pytest.approx(np.ravel(whole), rel=0.1)


def test_a_group_of_two_customers_gives_finite_errors():
    rng = np.random.default_rng(0)
    for _ in range(20):
        f = pd.DataFrame({"arm": np.repeat(["a", "b"], 200), "x": rng.normal(size=400)})
        f["group"] = np.where(rng.random(400) < 0.5, "campaign", "holdout")
        f.loc[f["arm"] == "b", "group"] = ["holdout"] * 2 + ["campaign"] * 198
        f["contacted"] = np.where(f["group"] == "campaign", 1, rng.random(400) < 0.1).astype(int)
        f["y"] = f["contacted"] + f["x"] + rng.normal(size=400)
        est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), adjust="lin")
        r = est.fit(cf.CausalData(f, outcome="y", covariates=["x"])).estimate()
        assert np.isfinite(r.row("campaign effect (a), rollout")["se"])


def test_cuped_and_sensitivity_do_not_depend_on_units():
    def results(unit):
        data = two_covariates(unit)
        s = linear_sensitivity(data)
        c = cuped(data)
        return [s.estimate, s.se, c.variance_reduction]

    small = results(1.0)
    for unit in UNITS:
        assert results(unit) == pytest.approx(small, rel=1e-6)


def test_nothing_is_estimated_if_everyone_is_treated():
    rng = np.random.default_rng(0)
    out = tsls(5 + rng.normal(size=500), np.ones(500), np.arange(500) % 2, np.ones((500, 1)))
    assert np.isnan(out["beta"][0]) and np.isnan(out["cov"][0]).all()
    # one arm without variation in contact leaves the other arm's estimate alone
    f = pd.concat([world(1.0).assign(arm="a"), world(1.0).assign(arm="b", contacted=1)], ignore_index=True)
    r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), estimands=("itt", "cace"))
    cace = r.fit(cf.CausalData(f, outcome="y")).estimate().estimate
    assert np.isfinite(cace.loc["campaign effect (a), CACE", "se"])
    assert np.isnan(cace.loc["campaign effect (b), CACE", "estimate"])


def test_an_instrument_the_covariates_fix_leaves_the_effect_open():
    data = two_covariates(1.0).frame
    data["z"] = 2 * data["act"] + 5
    est = TwoStageLS("z").fit(cf.CausalData(data, treatment="t", outcome="y", covariates=["act"]))
    ar = anderson_rubin(est.y_, est.d_, data["z"].to_numpy(), est.W_)
    assert est.first_["F"] == 0 and ar.as_interval() == (-np.inf, np.inf)


def test_one_customer_does_not_count_as_zero_variance():
    """A single holdout has no residual; its error is that of one customer, not of none."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        f = pd.DataFrame({"arm": "a", "group": ["holdout"] + ["campaign"] * 299})
        f["contacted"] = np.where(f["group"] == "campaign", rng.random(300) < 0.6, 0)
        f["y"] = f["contacted"] + rng.normal(size=300)
        r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted")).fit(cf.CausalData(f, outcome="y"))
        se = r.estimate().estimate["se"]
        assert se["campaign effect (a), ITT"] == pytest.approx(1.1, rel=0.15)
        assert se["campaign effect (a), rollout"] > 0.9


def test_coefficients_are_in_the_covariates_own_units():
    rng = np.random.default_rng(0)
    x, t = rng.normal(500, 100, 2_000), rng.integers(0, 2, 2_000)
    f = pd.DataFrame({"x": x, "t": t, "y": 3 + 0.02 * x + t + rng.normal(size=2_000)})
    data = cf.CausalData(f, treatment="t", outcome="y", covariates=["x"])
    est = RegressionAdjustment().fit(data)
    Z = np.column_stack([np.ones(2_000), x])
    for k in (0, 1):
        assert est.coef_[k] == pytest.approx(np.linalg.lstsq(Z[t == k], f["y"][t == k], rcond=None)[0])
        assert est.bread_[k] == pytest.approx(np.linalg.inv(Z[t == k].T @ Z[t == k]))
    assert (est.Z_ == Z).all()


def test_no_residuals_at_all_give_no_error():
    f = pd.DataFrame({"arm": "a", "group": ["holdout"] * 2 + ["campaign"] * 2, "contacted": [0, 0, 1, 1]})
    f["x"], f["y"] = [0.1, 1.0, -0.4, 0.7], [0.3, -1.0, 0.2, 0.9]
    est = CampaignEstimator(
        cf.FactorialCampaign("arm", "group", "contacted"), adjust="lin", estimands=("itt", "rollout")
    )
    table = est.fit(cf.CausalData(f, outcome="y", covariates=["x"])).estimate().estimate
    assert table.loc[["campaign effect (a), ITT", "campaign effect (a), rollout"], "se"].isna().all()


def test_a_lone_customer_gets_the_others_covariance():
    """HC2 for two outcomes with opposite residuals: a customer alone in a category must not make them move together."""
    rng = np.random.default_rng(0)
    e = rng.normal(size=200)
    f = pd.DataFrame({"group": np.repeat(["A", "B"], 200), "orders": 5.0, "visits": 10.0, "new": 0})
    f["orders"] += np.tile(e, 2)
    f["visits"] -= np.tile(e, 2)
    f.loc[0, "new"] = 1
    f.loc[200:299, "new"] = 1
    est = cf.experiments.ABTest("group", "A", [cf.experiments.Ratio("orders", "visits")], adjust="lin")
    est.fit(cf.CausalData(f, covariates=["new"]))
    mean = est._group_means(np.column_stack([f["orders"], f["visits"]]), [f[["new"]].to_numpy(float) - 0.2525] * 2)[0]
    V = mean.cov
    assert V[0, 1] == pytest.approx(-V[0, 0])


def test_infinite_covariates_are_refused():
    f = world(1.0)
    f.loc[0, "balance"] = np.inf
    est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), adjust="lin")
    with pytest.raises(ValueError, match="infinite"):
        est.fit(cf.CausalData(f, outcome="y", covariates=["balance"])).estimate()


def test_no_break_even_if_one_arm_was_contacted_at_equal_rates():
    rng = np.random.default_rng(0)
    for n in range(30, 330, 30):
        a = pd.DataFrame({"arm": "a", "group": ["holdout"] * n + ["campaign"] * 2 * n, "contacted": [1, 0, 0] * n})
        b = a.assign(arm="b", contacted=[1, 0, 0] * (n // 3) + [1, 1, 0] * (2 * n // 3))
        f = pd.concat([a, b], ignore_index=True)
        f["y"] = f["contacted"] + rng.normal(size=len(f))
        est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"))
        r = est.fit(cf.CausalData(f, outcome="y")).estimate()
        assert r.rollout["break_even"].isna().all()


@pytest.mark.parametrize("n", [82, 512])
def test_perfect_compliance_is_a_strong_first_stage(n):
    f = pd.DataFrame({"arm": "a", "group": ["holdout"] * n + ["campaign"] * n, "contacted": [0] * n + [1] * n})
    f["y"] = np.random.default_rng(0).normal(size=2 * n) + f["contacted"]
    est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), estimands=("itt", "cace"))
    r = est.fit(cf.CausalData(f, outcome="y")).estimate()
    assert r.arms["first_stage_F"].iloc[0] > 1e6
    cace, itt = r.row("campaign effect (a), CACE"), r.row("campaign effect (a), ITT")
    assert cace["estimate"] == pytest.approx(itt["estimate"])
    data = cf.CausalData(f.assign(z=f["contacted"]), treatment="contacted", outcome="y")
    assert TwoStageLS("z").fit(data).estimate().diagnostics["first_stage"].status.value == "pass"


def test_a_lone_holdout_borrows_only_from_its_own_arm():
    rng = np.random.default_rng(0)
    e = rng.normal(size=600)

    def errors(noise):
        f = pd.DataFrame({"arm": np.repeat(["a", "b"], 300), "group": "campaign"})
        f.loc[[0, *range(300, 450)], "group"] = "holdout"
        f["contacted"] = (f["group"] == "campaign").astype(int)
        f["y"] = e * np.where(f["arm"] == "a", 1.0, noise)
        est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"))
        se = est.fit(cf.CausalData(f, outcome="y")).estimate().estimate["se"]
        return se[["campaign effect (a), ITT", "campaign effect (a), rollout"]].to_numpy()

    assert errors(100.0) == pytest.approx(errors(1.0))
    assert errors(1.0) == pytest.approx(1.0, rel=0.1)


def test_scenarios_with_nearly_identical_parents():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    for eps in (1e-8, 1e-10, 1e-12):
        f = pd.DataFrame({"x": x, "again": x + eps * rng.normal(size=400), "t": np.arange(400), "id": 0})
        f["y"] = f["x"] + rng.normal(size=400)
        g = cf.TimeGraph(["x", "again", "y"], [("x", "y", 0), ("again", "y", 0)])
        sim = ScenarioSimulator(g).fit(cf.CausalData(f, unit="id", time="t"))
        assert sim.coef_["y"][1:] == pytest.approx([0.5, 0.5], abs=0.1)


def test_a_redundant_instrument_does_not_weaken_the_others():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 500))
    d, W = 0.3 * z + x + rng.normal(size=500), np.column_stack([np.ones(500), x])
    alone = first_stage(d, z, W)["F"]
    assert first_stage(d, np.column_stack([z, 2 * x + 1]), W)["F"] == pytest.approx(alone)


# ---------------------------------------------------------------- the outcome's own units, and other methods
@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1e9])
@pytest.mark.parametrize("make", [AIPW, cf.estimation.DML, DRLearner])
def test_boosting_does_not_depend_on_the_outcomes_units(make, unit):
    """scikit-learn stopped training early for outcomes in small units, such as a rate of 0.001."""
    data = two_covariates(1.0).frame

    def estimate(unit):
        d = cf.CausalData(data.assign(y=data["y"] * unit), treatment="t", outcome="y", covariates=["act", "balance"])
        return make(random_state=0).fit(d).estimate(cf.ATE("t", "y", (1, 0))).estimate / unit

    assert estimate(unit) == pytest.approx(estimate(1.0), rel=1e-6)


def test_survival_in_other_time_units():
    frame = cf.simulate.worlds.churn(n=1_500, dropout=0.04, dropout_by=1.0, random_state=0).data.frame
    frame = frame[frame["offer"].isin(["none", "fee_waiver"])]

    def results(unit, model):
        spec = cf.VariableSpec("churn", "time_to_event", duration="time", event="churned")
        d = frame.assign(time=frame["months_observed"] * unit)
        data = cf.CausalData(d, treatment="offer", covariates=["tenure", "engagement"], types={"churn": spec})
        est = cf.estimation.SurvivalAIPW(horizon=6.0 * unit, event_model=model, random_state=0).fit(data)
        q = cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0 * unit, measure="risk")
        r = est.estimate(q)
        return [r.estimate, r.uncertainty.se]

    for model in ("linear", "boosting"):
        for unit in (1e-6, 1e6):
            assert results(unit, model) == pytest.approx(results(1.0, model), rel=1e-3)


@pytest.mark.parametrize(
    "make", [cf.discovery.GES, cf.discovery.Hybrid, lambda: cf.discovery.ICALiNGAM(random_state=0)]
)
def test_discovery_does_not_depend_on_units(make):
    dag = cf.simulate.random_dag(5, expected_degree=2.0, random_state=1)
    f = cf.simulate.simulate(
        cf.simulate.linear_gaussian_scm(dag, noise="uniform", random_state=1), 2_000, random_state=1
    )
    f = f.data.frame
    found = make().fit(cf.CausalData(f)).estimate().estimate
    for units in ([1e-9, 1, 1, 1, 1], [1, 1e9, 1, 1e-9, 1], [1e3, 1, 1e-3, 1, 1e2]):
        assert make().fit(cf.CausalData(f * units)).estimate().estimate == found


def test_ipw_errors_with_a_covariate_far_from_zero():
    data = two_covariates(1.0).frame

    def se(shift, population):
        d = cf.CausalData(
            data.assign(act=data["act"] + shift), treatment="t", outcome="y", covariates=["act", "balance"]
        )
        est = cf.estimation.IPW(random_state=0).fit(d)
        return est.estimate(cf.ATE("t", "y", (1, 0), population=population)).uncertainty.se

    for population in ("all", "overlap"):
        assert se(1e9, population) == pytest.approx(se(0.0, population), rel=1e-5)


def test_granger_and_coefficients_far_from_zero():
    _, data = panel(1.0)
    f = data.frame
    edges = Granger(lags=2).fit(data).graph_.edges
    shifted = cf.CausalData(f.assign(x=f["x"] + 1e9, y=f["y"] + 1e9), unit="unit", time="time")
    assert Granger(lags=2).fit(shifted).graph_.edges == edges
    x = np.random.default_rng(0).normal(size=1_000)
    X, y = np.column_stack([np.ones(1_000), x + 1e9]), 2 * x + 1e9
    assert np.abs(y - X @ least_squares(X, y)).max() < 1e-5


@pytest.mark.parametrize("unit,shift", [(1e-9, 0.0), (1e9, 0.0), (1.0, 1e9)])
def test_policies_do_not_depend_on_the_moneys_units(unit, shift):
    data = two_covariates(1.0).frame.iloc[:1_500]

    def treated(make, unit, shift):
        f = data.assign(y=data["y"] * unit + shift)
        d = cf.CausalData(f, treatment="t", outcome="y", covariates=["act", "balance"])
        q = cf.Policy("t", "y", cost={1: 0.3 * unit}, budget_per_unit=0.1 * unit)
        return make(random_state=0).fit(d).estimate(q).assign(f)

    for make in (cf.futures.DRPolicyLearner, cf.futures.PolicyTree):
        same = treated(make, unit, shift) == treated(make, 1.0, 0.0)
        assert same.mean() > 0.995 and 0 < (treated(make, unit, shift) == 1).mean() < 1


# ---------------------------------------------------------------- degenerate data
def test_a_tiny_arm_does_not_touch_the_others():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"arm": "a", "group": np.repeat(["holdout", "campaign"], [200, 203])})
    f.loc[400:, "arm"] = "b"  # 1 holdout and 2 campaign customers
    f.loc[400, "group"] = "holdout"
    f["contacted"] = (f["group"] == "campaign").astype(int)
    f["x"] = rng.normal(size=403)
    f["y"] = (f["x"] + rng.normal(size=403) > 0).astype(int)
    for adjust in (None, "lin"):

        def errors(frame, reference, adjust=adjust):
            design = cf.FactorialCampaign("arm", "group", "contacted", reference_arm=reference)
            est = CampaignEstimator(design, adjust=adjust)
            t = est.fit(cf.CausalData(frame, outcome="y", covariates=["x"])).estimate()
            rows = ["campaign effect (a), ITT", "campaign effect (a), rollout"]
            bounds = t.rollout.loc[rows[1], ["no_assumption_low", "no_assumption_high"]]
            return [*t.estimate.loc[rows, "se"], *bounds]

        alone = errors(f[f["arm"] == "a"], None)
        assert np.isfinite(alone).all()
        assert errors(f, "b") == pytest.approx(alone, rel=1e-6)


@pytest.mark.parametrize("extra", ["constant", "copy"])
def test_ipw_with_a_redundant_covariate(extra):
    f = two_covariates(1.0).frame
    f["extra"] = 0.3 if extra == "constant" else 2 * f["act"] + 1
    for population in ("all", "overlap"):
        se = []
        for covariates in (["act"], ["act", "extra"]):
            est = cf.estimation.IPW(random_state=0).fit(
                cf.CausalData(f, treatment="t", outcome="y", covariates=covariates)
            )
            se.append(est.estimate(cf.ATE("t", "y", (1, 0), population=population)).uncertainty.se)
        assert se[1] == pytest.approx(se[0], rel=1e-3)


@pytest.mark.parametrize("adjust", [None, "lin"])
def test_no_relative_lift_if_no_holdout_converted(adjust):
    rng = np.random.default_rng(0)
    for n in range(100, 120):
        f = pd.DataFrame(
            {"arm": "a", "group": np.repeat(["holdout", "campaign"], [n, 300]), "x": rng.normal(size=n + 300)}
        )
        f["y"] = np.where(f["group"] == "campaign", rng.random(n + 300) < 0.1, 0).astype(int)
        est = CampaignEstimator(cf.FactorialCampaign("arm", "group"), estimands=("itt",), adjust=adjust)
        r = est.fit(cf.CausalData(f, outcome="y", covariates=["x"])).estimate()
        assert np.isnan(r.row("relative lift (a), ITT")["estimate"])


@pytest.mark.parametrize("group", ["holdout", "campaign"])
def test_a_category_present_in_one_group_only_does_not_take_over_the_effect(group):
    """The interaction of the category with the campaign cannot be estimated, and must not share the effect."""
    f = world(1.0)
    f["contacted"] = (f["group"] == "campaign").astype(int)
    f["rare"] = 0
    f.loc[f.index[f["group"] == group][:3], "rare"] = 1

    def effects(covariates):
        est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), adjust="lin")
        t = est.fit(cf.CausalData(f, outcome="y", covariates=covariates)).estimate().estimate
        data = cf.CausalData(f, treatment="contacted", outcome="y", covariates=covariates)
        ra = RegressionAdjustment().fit(data).estimate()
        return [*t.loc["campaign effect (all), ITT", ["estimate", "se"]], ra.estimate, ra.uncertainty.se]

    assert effects(["balance", "rare"]) == pytest.approx(effects(["balance"]), rel=0.05)


def test_arm_labels_of_mixed_types():
    f = world(1.0)
    f["arm"] = pd.Series([1, "b"] * (len(f) // 2), index=f.index, dtype=object)
    est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), adjust="lin")
    r = est.fit(cf.CausalData(f, outcome="y", covariates=["balance"])).estimate()
    assert np.isfinite(r.estimate["se"]).all()


def test_duplicated_modifiers_share_coefficient_and_error():
    f = two_covariates(1.0).frame
    f["again"] = 2 * f["act"] + 1

    def slopes(covariates):
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=["balance", *covariates])
        return DRLearner(outcome_model="linear", random_state=0).fit(data).coefficients(1)

    both, one = slopes(["act", "again"]), slopes(["act"])
    assert both.loc["act", "coef"] + 2 * both.loc["again", "coef"] == pytest.approx(one.loc["act", "coef"], rel=1e-3)
    ratio = both["coef"] / both["se"]
    assert ratio["again"] == pytest.approx(ratio["act"], rel=1e-6)  # the same information
    assert both.loc["act", "se"] == pytest.approx(one.loc["act", "se"] / 2, rel=0.01)


@pytest.mark.parametrize("cov_type", ["HC1", "HC2"])
def test_no_interval_without_a_standard_error(cov_type):
    f = pd.DataFrame({"arm": "a", "group": ["holdout"] * 2 + ["campaign"] * 2, "contacted": [0, 0, 1, 1]})
    f["x"], f["y"] = [0.1, 1.0, -0.4, 0.7], [0.3, -1.0, 0.2, 0.9]
    est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), adjust="lin", cov_type=cov_type)
    row = est.fit(cf.CausalData(f, outcome="y", covariates=["x"])).estimate().row("campaign effect (a), rollout")
    assert row[["se", "ci_low", "ci_high"]].isna().all()


@pytest.mark.parametrize("shift", [1e9, 1e11])
def test_an_instrument_far_from_zero_keeps_its_strength(shift):
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 2_000))
    d, W = z + x + rng.normal(size=2_000), np.column_stack([np.ones(2_000), x])
    y = d + x + rng.normal(size=2_000)
    assert first_stage(d, z + shift, W)["F"] == pytest.approx(first_stage(d, z, W)["F"], rel=1e-3)
    here, there = anderson_rubin(y, d, z, W), anderson_rubin(y, d, z + shift, W)
    assert there.as_interval() == pytest.approx(here.as_interval(), rel=1e-3)
    moved = tsls(y, d + shift, z, W)["beta"][0]
    assert moved == pytest.approx(tsls(y, d, z, W)["beta"][0], rel=1e-3)


def test_linear_sensitivity_without_noise_says_so():
    f = two_covariates(1.0).frame.assign(y=0.0)
    data = cf.CausalData(f.head(8), treatment="t", outcome="y", covariates=["act"], types={"y": "continuous"})
    with pytest.raises(ValueError, match="no variation"):
        linear_sensitivity(data)
    few = pd.DataFrame({"t": [0, 1, 0], "act": [0.1, 0.5, 0.9], "y": [1.0, 2.5, 0.3]})
    with pytest.raises(ValueError, match="too few"):
        linear_sensitivity(cf.CausalData(few, treatment="t", outcome="y", covariates=["act"]))


@pytest.mark.parametrize("noise", ["gaussian", "bootstrap"])
def test_scenarios_with_a_price_that_never_changed(noise):
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    f = pd.DataFrame({"x": x, "y": x + rng.normal(size=200), "t": np.arange(200), "id": 0})
    graph = cf.TimeGraph(["price", "x", "y"], [("price", "y", 0), ("x", "y", 0)])
    for price in (0.0, 0.1, 1.0, 100.0):
        data = cf.CausalData(f.assign(price=price), unit="id", time="t")
        r = ScenarioSimulator(graph, horizon=3, draws=50, noise=noise, random_state=0).fit(data).estimate()
        assert np.asarray(r.mean("price")) == pytest.approx(price)
        assert np.isfinite(np.asarray(r.mean("y"))).all()


def test_an_excluded_arm_can_cost_anything():
    gains = [[0, 3, 9], [0, 2, 9], [0, -1, 9]]
    for budget in (None, 1.0):
        s = cf.futures.solve_assignment(gains, cost=[0, 1, np.inf], budget_per_unit=budget, allowed=[1, 1, 0])
        assert s.arms.tolist() == [1, 1, 0]


def test_an_exact_copy_brings_no_other_edges():
    rng = np.random.default_rng(0)
    for _ in range(10):
        x = rng.uniform(size=500)
        y = x + rng.uniform(size=500)
        assert prune(2 * x + 1, np.column_stack([x, y]), "ttest", 0.01) == pytest.approx([2.0, 0.0])


@pytest.mark.parametrize("expensive", [1e3, 1e6, 1e9, 1e14])
def test_an_expensive_arm_does_not_break_the_budget(expensive):
    gains = np.column_stack([np.zeros(500), np.random.default_rng(0).normal(0.3, 1.0, (500, 2))])
    s = cf.futures.solve_assignment(gains, cost=[0, 1, expensive], budget_per_unit=0.3)
    alone = cf.futures.solve_assignment(gains[:, :2], cost=[0, 1], budget_per_unit=0.3)
    assert s.mean_cost <= 0.3 + 1e-12
    assert s.objective >= alone.objective - np.abs(gains).max() / 500
    rule = rule_arms(gains, [0, 1, expensive], s.budget_price, s.share_prices, None, 0)
    assert (rule == s.arms).mean() > 0.99


def test_an_arm_with_huge_losses_does_not_hide_the_others():
    gains = np.column_stack([np.zeros(500), np.random.default_rng(0).normal(0.3, 1.0, 500)])
    best = cf.futures.solve_assignment(gains, cost=[0, 1], budget_per_unit=0.3)
    for loss in (1e12, 1e24):
        G = np.column_stack([gains, np.full(500, -loss)])
        s = cf.futures.solve_assignment(G, cost=[0, 1, 1], budget_per_unit=0.3)
        assert s.arms.tolist() == best.arms.tolist()


def test_an_unaffordable_arm_does_not_use_up_the_budget():
    gains = np.column_stack([np.zeros(10), 1 + np.arange(10) / 100, np.full(10, 1e4)])
    s = cf.futures.solve_assignment(gains, cost=[0, 1, 1e5], budget_per_unit=0.5)
    assert s.shares.tolist() == [0.5, 0.5, 0.0]
    assert rule_arms(gains, [0, 1, 1e5], s.budget_price, s.share_prices, None, 0).tolist() == s.arms.tolist()


def test_a_learned_policy_ignores_an_unaffordable_arm():
    rng = np.random.default_rng(0)
    n = 1200
    x, t = rng.normal(size=n), rng.choice(["a", "b", "c"], n)
    f = pd.DataFrame({"x": x, "t": t, "y": (t == "b") * x + 1000.0 * (t == "c") + rng.normal(size=n)})
    data = cf.CausalData(f, treatment="t", outcome="y", covariates=["x"])
    query = cf.Policy("t", "y", cost={"b": 1.0, "c": 1e3}, budget_per_unit=0.3)
    r = cf.futures.DRPolicyLearner(random_state=0).fit(data).estimate(query)
    assert "at least 3334 rows" in r.diagnostics["unaffordable_arms"].message
    assert r.to_dict()["prices"]["shares"] == [0.0, 0.0, None]
    arms = r.assign(f)
    assert 0.25 < (arms == "b").mean() <= 0.3 and not (arms == "c").any()


def test_the_rule_with_an_unaffordable_arm_still_treats():
    assert rule_arms(np.array([[0, 0.4, 0]]), [0, 1, 1e13], 0.1, None, None, 0).tolist() == [1]


@pytest.mark.parametrize("share", [1e-11, 1e-9, 1e-8, 1e-7, 1e-5])
def test_an_instrument_that_nearly_equals_a_covariate_is_weak(share):
    rng = np.random.default_rng(0)
    n = 1000
    x, u = rng.normal(size=(2, n))
    d = x + u + rng.normal(size=n)
    f = pd.DataFrame({"z": x + share * rng.normal(size=n), "x": x, "d": d, "y": d + x + 2 * u})
    data = cf.CausalData(f, treatment="d", outcome="y", covariates=["x"])
    r = TwoStageLS(instrument="z").fit(data).estimate()
    assert r.diagnostics["first_stage"].status != "pass"
    ar = anderson_rubin(f.y.to_numpy(), d, f.z.to_numpy(), np.column_stack([np.ones(n), x]))
    assert ar.shape != "bounded"


def test_one_holdout_next_to_customers_without_conversions_has_no_error():
    y = np.r_[1.0, np.zeros(50)]
    X = np.column_stack([np.ones(51), np.arange(51) > 0])
    U = np.column_stack([np.arange(51) == 0, X[:, 1] / np.sqrt(50)])
    assert np.isnan(hc2([U], [y - np.r_[1.0, np.zeros(50)]], [(U**2).sum(axis=1)])[0, 0])


@pytest.mark.parametrize("share", [1e-9, 9e-8, 5e-7, 1e-5])
def test_errors_of_nearly_duplicated_modifiers_belong_to_their_coefficients(share):
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    t = rng.integers(0, 2, 2000)
    f = pd.DataFrame({"x": x, "w": x + share * rng.normal(size=2000), "t": t, "y": t * x + rng.normal(size=2000)})
    data = cf.CausalData(f, treatment="t", outcome="y", covariates=["x", "w"])
    m = DRLearner(outcome_model="linear", random_state=0).fit(data)
    c = m.coefficients(1)
    assert (c.coef[1:].abs() < 6 * c.se[1:] + 1).all()
    assert c.coef[1:].sum() == pytest.approx(1.0, abs=0.2)
    assert (c.se[1:] < 0.1).all() == (share < 1e-7)


def test_a_single_holdout_in_an_arm_without_conversions_has_an_error():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"arm": "a", "group": rng.integers(0, 2, 400), "y": rng.integers(0, 2, 400) * 1.0})
    b = pd.DataFrame({"arm": "b", "group": np.r_[0, np.ones(50, int)], "y": np.r_[1.0, np.zeros(50)]})
    f = pd.concat([a, b], ignore_index=True)
    f["group"] = np.where(f.group == 1, "campaign", "holdout")
    f["contacted"] = (f.group == "campaign").astype(int)
    r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), estimands=("itt",))
    row = r.fit(cf.CausalData(f, outcome="y")).estimate().row("campaign effect (b), ITT")
    assert row.estimate == pytest.approx(-1.0)
    assert row.se == pytest.approx(0.5, abs=0.06)


def test_a_group_without_conversions_and_a_rare_category_keeps_its_error():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"g": np.repeat(["control", "b"], 200), "rare": 0.0, "y": 0.0})
    f.loc[f.g == "control", "y"] = rng.integers(0, 2, 200) * 1.0
    f.loc[[5, 6, 300], "rare"] = 1.0
    data = cf.CausalData(f, covariates=["rare"])
    r = cf.experiments.ABTest("g", "control", [cf.experiments.Metric("y")], adjust="lin").fit(data).estimate()
    assert r.estimate["se"].between(0.02, 0.05).all()


@pytest.mark.parametrize("n", [50, 51, 52, 53])
def test_one_holdout_with_perfect_compliance_has_an_error(n):
    f = pd.DataFrame({"arm": "a", "group": "campaign", "contacted": 1, "y": np.random.default_rng(n).normal(size=n)})
    f.loc[0, ["group", "contacted"]] = ["holdout", 0]
    r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted")).fit(cf.CausalData(f, outcome="y"))
    table = r.estimate().estimate
    se = table.loc[["campaign effect (a), ITT", "campaign effect (a), rollout"], "se"]
    assert (se > 0.5).all()


@pytest.mark.parametrize("vips, strong", [(1, False), (2, False), (300, True)])
def test_a_tiny_instrument_level_does_not_make_a_weak_instrument_strong(vips, strong):
    rng = np.random.default_rng(0)
    z = np.repeat(["none", "letter", "vip"], [500, 500, vips])
    t = np.r_[np.zeros(500), np.arange(500) < 4, np.ones(vips)].astype(int)
    f = pd.DataFrame({"z": z, "t": t, "y": t + rng.normal(size=len(t))})
    est = TwoStageLS("z").fit(cf.CausalData(f, treatment="t", outcome="y"))
    r = est.estimate()
    assert r.diagnostics["first_stage"].status == ("pass" if strong else "warn")
    dummies, ones = pd.get_dummies(z).to_numpy(float), np.ones((len(t), 1))
    F = [first_stage(t.astype(float), np.delete(dummies, base, axis=1), ones)["F"] for base in range(3)]
    assert F == pytest.approx([est.first_["F"]] * 3) and (F[0] > 10) == strong
    lo, hi = anderson_rubin(f.y.to_numpy(), t, dummies[:, [0, 2]], ones).as_interval()
    assert lo < 1.2 and hi > 1


def test_holdouts_without_contacts_are_no_sign_of_a_weak_instrument():
    z = np.repeat([0.0, 1.0], [25, 1000])
    d = np.r_[np.zeros(25), np.arange(1000) < 100]
    usual = 0.1**2 / (0.1 * 0.9 / 1000)  # nobody in the holdout varies
    assert first_stage(d, z, np.ones((1025, 1)), "HC0")["F"] == pytest.approx(usual)


@pytest.mark.parametrize("customers", [1, 2, 5])
def test_the_interval_of_an_instrument_with_a_few_customers_covers(customers):
    rng = np.random.default_rng(0)
    z, ones = (np.arange(400) < customers) * 1.0, np.ones((400, 1))
    covered = 0
    for _ in range(100):
        u = rng.normal(size=400)
        d = np.where(z == 1, 1.0, rng.random(400) < 0.1)
        assert first_stage(d, z, ones)["F"] < 26
        covered += anderson_rubin(d + u, d, z, ones).contains(1.0)
    assert covered >= 90


def test_fewer_clusters_than_instruments_say_nothing():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(5), 100)
    z = rng.normal(size=(500, 5))
    d = z.sum(axis=1) + rng.normal(size=500)
    assert first_stage(d, z, np.ones((500, 1)), groups=g)["F"] == 0
    assert anderson_rubin(d, d, z, np.ones((500, 1)), groups=g).shape == "unbounded"


def test_json_has_no_infinite_numbers():
    f = world(1.0)
    f["contacted"] = f["z"]
    r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted")).fit(cf.CausalData(f, outcome="y"))
    r = r.estimate()
    assert r.diagnostics["first_stage[all]"].value["F"] == np.inf
    json.loads(r.to_json(), parse_constant=pytest.fail)


def test_an_arm_that_the_whole_budget_cannot_pay_is_never_given():
    gains = np.column_stack([np.zeros(50), np.linspace(0, 5, 50)])
    s = cf.futures.solve_assignment(gains, cost=[0, 100], budget_per_unit=1)
    # fewer than 100 units cannot tell which 1 in 100 should get it
    assert not s.arms.any() and s.share_prices[1] == np.inf
    new = np.array([[0, 1.0], [0, 50.0]])
    assert rule_arms(new, [0, 100], s.budget_price, s.share_prices, None, 0).tolist() == [0, 0]
    with pytest.raises(ValueError, match="must be finite"):
        cf.futures.solve_assignment(gains, cost=[0, np.inf], budget_per_unit=1)


def test_every_output_of_the_boosting_model_has_the_outcomes_units():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    m = HistGradientBoostingRegressor(random_state=0).fit(X, 1e-3 * X[:, 0])
    assert list(m.staged_predict(X))[-1] == pytest.approx(m.predict(X))
    fast, brute = (partial_dependence(m, X, [0], method=k)["average"][0] for k in ("recursion", "brute"))
    assert np.ptp(fast) == pytest.approx(np.ptp(brute), rel=0.05)


def test_rlearner_with_boosting_in_other_units():
    rng = np.random.default_rng(0)
    x, t = rng.normal(size=3000), rng.integers(0, 2, 3000)
    y = t * (1 + 0.5 * x) + x + rng.normal(size=3000)

    def effects(unit):
        f = pd.DataFrame({"x": x, "t": t, "y": y * unit})
        m = RLearner(final_model="boosting", outcome_model="linear", random_state=0)
        r = m.fit(cf.CausalData(f, treatment="t", outcome="y", covariates=["x"]))
        return r.estimate(cf.CATE("t", "y", (1, 0), by=("x",))).estimate.to_numpy() / unit

    for unit in (1.5, 3.0, 1e-3):
        assert effects(unit) == pytest.approx(effects(1.0), rel=1e-6)


def test_one_holdout_does_not_pay_for_leaks_in_another_arm():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"arm": "a", "group": ["holdout"] + ["campaign"] * 199})
    a["contacted"] = (a.group == "campaign").astype(int)
    b = pd.DataFrame({"arm": "b", "group": np.where(rng.random(400) < 0.5, "holdout", "campaign")})
    b["contacted"] = ((b.group == "campaign") ^ (rng.random(400) < 0.3)).astype(int)
    f = pd.concat([a, b], ignore_index=True)
    f["y"] = 5 * f.contacted + 0.3 * rng.normal(size=len(f))
    est = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted"), estimands=("itt", "rollout"))
    r = est.fit(cf.CausalData(f, outcome="y")).estimate()
    alone = est.fit(cf.CausalData(f[f.arm == "a"], outcome="y")).estimate()
    name = "campaign effect (a), rollout"
    assert r.row(name)["se"] == pytest.approx(alone.row(name)["se"], rel=1e-6)


@pytest.mark.parametrize("size, spread", [(1e12, 0.1), (1.7e9, 1e-4), (0.0, 1.0)])
def test_an_outcome_far_from_0_keeps_its_error(size, spread):
    f = world(1.0)
    noise = np.random.default_rng(0).normal(size=len(f))
    f["y"] = size + spread * noise
    r = CampaignEstimator(cf.FactorialCampaign("arm", "group", "contacted")).fit(cf.CausalData(f, outcome="y"))
    se = r.estimate().row("campaign effect (all), ITT")["se"]
    assert se == pytest.approx(spread * 2 / np.sqrt(len(f)), rel=0.05)


@pytest.mark.parametrize("effect, size", [(0.0, 0.0), (0.0, 3.0), (2.0, 0.0)])
def test_the_interval_of_an_outcome_without_noise_is_the_effect(effect, size):
    rng = np.random.default_rng(0)
    z = (np.arange(200) >= 5) * 1.0
    d = z * (rng.random(200) < 0.8)
    ar = anderson_rubin(size + effect * d, d, z, np.ones((200, 1)))
    assert ar.shape == "bounded"
    assert (ar.lo, ar.hi) == pytest.approx((effect, effect), abs=1e-6)


@pytest.mark.parametrize("holdouts", [4, 100])
def test_when_everyone_is_treated_the_effect_can_be_anything(holdouts):
    rng = np.random.default_rng(0)
    z = (np.arange(200) >= holdouts) * 1.0
    ar = anderson_rubin(
        z + rng.normal(size=200), np.full(200, 1.0), z, np.column_stack([np.ones(200), rng.normal(size=200)])
    )
    assert ar.shape == "unbounded"


@pytest.mark.parametrize("decimals", [None, 1, 0])
@pytest.mark.parametrize("clustered", [True, False])
def test_spillover_effects_next_to_a_rounded_copy_of_a_covariate(clustered, decimals):
    rng = np.random.default_rng(0)
    network, blocks = stochastic_block([20] * 30, 0.3, 0.0, random_state=1)
    design = TwoStageSaturation(clusters=blocks, saturations=(0.0, 0.5)) if clustered else Bernoulli(n=600, p=0.5)
    t = np.asarray(design.draw(1).treatment)
    balance = np.round(rng.normal(5000, 1000, 600), 2)
    y = 0.6 * t + balance / 1000 + 0.3 * rng.normal(size=600)
    f = pd.DataFrame({"t": t, "y": y, "a": balance})
    f["b"] = balance + 1e-3 * rng.normal(size=600) if decimals is None else balance.round(decimals)

    def effects(covariates):
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=covariates, network=network)
        r = ExposureRegression(design).fit(data).estimate()
        return np.r_[np.asarray(r.estimate, float), np.asarray(r.uncertainty.se, float)]

    assert effects(["a", "b"]) == pytest.approx(effects(["a"]), abs=0.02)
