"""Planning a campaign test: power, MDE and sample size (docs/design.md, Section 10.9).

Known truth: the rejection rate of CampaignEstimator on tests drawn from the plan (and from the
campaign_2x2 world) matches the predicted power; references: statsmodels' NormalIndPower and
normal_power_het give the same numbers for one arm.
"""

import dataclasses
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, CampaignPlan, PowerResult, power, power_curve, simulate_plan
from causal_finder.simulate.worlds import campaign_2x2

MODEL = "model effect (model - rule), ITT"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def two_arm(**kw):
    base = dict(
        arms={"rule": 20_000, "model": 20_000},
        holdout_share=0.2,
        baseline=0.05,
        effect={"rule": 0.010, "model": 0.015},
        reference_arm="rule",
    )
    base.update(kw)
    return CampaignPlan(**base)


# --------------------------------------------------------------------------- formulas
def test_worked_example_of_the_design_note():
    res = power(two_arm())
    assert isinstance(res, PowerResult)
    t = res.table()
    assert list(t.index) == [
        "campaign effect (rule), ITT",
        "campaign effect (model), ITT",
        "campaign effect (pooled), ITT",
        MODEL,
    ]
    assert t.loc["campaign effect (rule), ITT", "power"] == pytest.approx(0.7218, abs=1e-3)
    assert t.loc[MODEL, "power"] == pytest.approx(0.1460, abs=1e-3)
    assert t.loc[MODEL, "size_factor"] == pytest.approx(9.756, abs=1e-2)
    assert res.diagnostics[f"power[{MODEL}]"].status == "warn"
    assert res.diagnostics["power[campaign effect (model), ITT]"].status == "pass"
    assert "model effect" in res.summary()
    assert res.to_dict()["table"][3]["quantity"] == MODEL


def test_model_effect_variance_is_the_sum_of_the_arms():
    t = power(two_arm()).table()
    se_r, se_m = t.loc["campaign effect (rule), ITT", "se"], t.loc["campaign effect (model), ITT", "se"]
    assert t.loc[MODEL, "se"] == pytest.approx(math.hypot(se_r, se_m), rel=1e-12)
    # equal arms and variances: sqrt(2) x one arm, 2 x the pooled campaign effect
    p = two_arm(outcome="continuous", sd=1.0, baseline=0.0, effect=0.1)
    t = power(p).table()
    assert t.loc[MODEL, "se"] / t.loc["campaign effect (rule), ITT", "se"] == pytest.approx(math.sqrt(2))
    assert t.loc[MODEL, "se"] / t.loc["campaign effect (pooled), ITT", "se"] == pytest.approx(2.0)


def test_holdout_share_r2_and_design_effect_enter_as_stated():
    p = two_arm(outcome="continuous", sd=2.0, baseline=0.0, effect=0.1)
    se = power(p).table().loc["campaign effect (rule), ITT", "se"]
    assert se**2 == pytest.approx(4.0 / (20_000 * 0.2) + 4.0 / (20_000 * 0.8))
    se_r2 = power(dataclasses.replace(p, r2=0.36)).table().loc["campaign effect (rule), ITT", "se"]
    assert se_r2 == pytest.approx(se * 0.8)
    se_de = power(dataclasses.replace(p, design_effect=1.5)).table().loc["campaign effect (rule), ITT", "se"]
    assert se_de == pytest.approx(se * math.sqrt(1.5))


def test_contact_scale_and_lift():
    p = two_arm(effect_scale="contact", contamination={"rule": 0.05, "model": 0.15}, non_delivery=0.1)
    assert p.complier_share("model") == pytest.approx(0.75)
    t = power(p).table()
    assert t.loc["campaign effect (model), ITT", "effect"] == pytest.approx(0.015 * 0.75)
    assert t.loc[MODEL, "effect"] == pytest.approx(0.015 * 0.75 - 0.010 * 0.85)
    row = t.loc["campaign effect (rule), ITT"]
    assert row["mde_contact"] == pytest.approx(row["mde"] / 0.85)
    assert np.isnan(t.loc[MODEL, "mde_contact"])  # complier shares differ: no single contact scale
    assert power(p).assumptions[-1].name.startswith("exclusion")
    lifted = two_arm(effect=None, lift={"rule": 0.2, "model": 0.3})
    assert lifted.itt("model") == pytest.approx(0.015)


def test_one_arm_plan_is_a_plain_ab_test():
    p = CampaignPlan(arms={"all": 10_000}, holdout_share=0.5, baseline=0.1, effect=0.01)
    t = power(p).table()
    assert list(t.index) == ["campaign effect (all), ITT"]


def test_round_trips_mde_and_sample_size():
    for alt, eff in (("two-sided", 0.004), ("larger", 0.004), ("smaller", -0.004)):
        p = two_arm(effect={"rule": 0.01, "model": 0.01 + eff})
        t = power(p, alternative=alt).table()
        for name, row in t.iterrows():
            # power at the MDE is the target
            q = _with_quantity(p, name, row["mde"])
            assert power(q, alternative=alt).table().loc[name, "power"] == pytest.approx(0.8, abs=1e-6)
            # power at the required size is the target (infinite when the effect points the other way)
            if not np.isfinite(row["size_factor"]):
                assert alt != "two-sided" and np.sign(row["effect"]) != np.sign(row["mde"])
                continue
            big = p.scaled(row["size_factor"])
            assert power(big, alternative=alt).table().loc[name, "power"] == pytest.approx(0.8, abs=1e-6)


def _with_quantity(p, name, value):
    eff = {a: p.itt(a) for a in p.arms}
    if name.startswith("campaign effect (pooled)"):
        eff = {a: value for a in p.arms}
    elif name.startswith("campaign effect"):
        eff[name.split("(")[1].split(")")[0]] = value
    else:
        eff["model"] = eff["rule"] + value
    return dataclasses.replace(p, effect=eff, lift=None)


def test_power_moves_the_right_way():
    p = two_arm()
    pw = lambda q: power(q).table().loc[MODEL, "power"]  # noqa: E731
    base = pw(p)
    assert pw(p.scaled(2)) > base
    assert pw(two_arm(effect={"rule": 0.01, "model": 0.02})) > base
    assert pw(dataclasses.replace(p, r2=0.3)) > base
    assert pw(dataclasses.replace(p, holdout_share=0.5)) > base
    assert pw(dataclasses.replace(p, design_effect=2.0)) < base
    c = dataclasses.replace(p, effect_scale="contact")
    assert pw(dataclasses.replace(c, contamination=0.1)) < pw(c)
    assert pw(dataclasses.replace(c, non_delivery=0.2)) < pw(c)
    # no effect: power is alpha
    null = power(dataclasses.replace(p, effect=0.0)).table()
    assert null["power"].to_numpy() == pytest.approx(0.05)
    assert power(dataclasses.replace(p, effect=0.0)).diagnostics[f"power[{MODEL}]"].status == "not_run"


def test_binary_mde_out_of_reach_is_nan():
    p = CampaignPlan(arms={"a": 30}, holdout_share=0.5, baseline=0.97, effect=0.01)
    assert np.isnan(power(p).table().iloc[0]["mde"])


def test_power_curve():
    c = power_curve(two_arm(), "holdout_share", [0.1, 0.2, 0.5])
    m = c[c["quantity"] == MODEL]
    assert list(m["holdout_share"]) == [0.1, 0.2, 0.5]
    assert m["power"].is_monotonic_increasing
    assert len(power_curve(two_arm(), "n_per_arm", [1000, 2000])) == 8
    assert len(power_curve(two_arm(), "scale", [1, 2])) == 8
    with pytest.raises(ValueError, match="vary"):
        power_curve(two_arm(), "colour", [1])


def test_small_cells_warns():
    p = CampaignPlan(arms={"a": 2_000}, holdout_share=0.1, baseline=0.01, effect=0.01)
    assert power(p).diagnostics["small_cells"].status == "warn"
    assert power(two_arm()).diagnostics["small_cells"].status == "pass"


def test_errors():
    with pytest.raises(ValueError, match="baseline"):
        CampaignPlan(arms={"a": 10})
    with pytest.raises(ValueError, match="not both"):
        two_arm(lift=0.1)
    with pytest.raises(ValueError, match="sd"):
        two_arm(outcome="continuous")
    with pytest.raises(ValueError, match="holdout_share"):
        two_arm(holdout_share=1.0)
    with pytest.raises(ValueError, match="no value for arm"):
        two_arm(baseline={"rule": 0.05})
    with pytest.raises(ValueError, match="sum to less"):
        two_arm(contamination=0.6, non_delivery=0.5)
    with pytest.raises(ValueError, match="reference"):
        two_arm(reference_arm="x")
    with pytest.raises(ValueError, match="alternative"):
        power(two_arm(), alternative="bigger")
    with pytest.raises(ValueError, match="method"):
        power(two_arm(), method="exact")
    with pytest.raises(ValueError, match="clustering"):
        power(two_arm(design_effect=2.0), method="simulate")


# --------------------------------------------------------------------------- known truth: Monte Carlo
def _agrees(res, k=3.5):
    t = res.table()
    se = np.sqrt(np.maximum(t["power_analytic"] * (1 - t["power_analytic"]), 0.01) / 400)
    return (abs(t["power"] - t["power_analytic"]) <= k * se).all(), t


@pytest.mark.parametrize(
    "plan",
    [
        # binary, model effect power near 0.5, arm effects near 0.8 to 1
        dict(
            arms={"rule": 6_000, "model": 6_000}, holdout_share=0.3, baseline=0.1, effect={"rule": 0.025, "model": 0.05}
        ),
        # continuous with covariate adjustment (r2) and contamination on the contact scale
        dict(
            arms={"rule": 3_000, "model": 3_000},
            holdout_share=0.2,
            outcome="continuous",
            baseline=100.0,
            sd=40.0,
            r2=0.5,
            effect={"rule": 2.0, "model": 6.0},
            effect_scale="contact",
            contamination={"rule": 0.05, "model": 0.15},
            non_delivery=0.1,
        ),
        # no effect anywhere: the rejection rate is alpha
        dict(arms={"rule": 4_000, "model": 4_000}, holdout_share=0.5, baseline=0.2, effect=0.0),
    ],
)
def test_rejection_rate_of_campaign_estimator_matches_predicted_power(plan):
    p = CampaignPlan(reference_arm="rule", **plan)
    res = power(p, method="simulate", n_sims=400, random_state=7)
    ok, t = _agrees(res)
    assert ok, t[["power", "power_analytic"]]


def test_one_sided_rejection_rate():
    p = CampaignPlan(arms={"a": 3_000}, holdout_share=0.5, baseline=0.3, effect=-0.03)
    res = power(p, alternative="smaller", method="simulate", n_sims=400, random_state=3)
    ok, t = _agrees(res)
    assert ok and 0.4 < t["power_analytic"].iloc[0] < 0.9


def test_simulate_plan_matches_the_plan():
    p = two_arm(r2=0.2, contamination=0.1, non_delivery=0.2)
    data, design = simulate_plan(p, random_state=0)
    f = data.frame
    assert design.reference_arm == "rule" and list(data.covariates) == ["x"]
    rule = f[f["selection_arm"] == "rule"]
    assert (rule["group"] == "holdout").mean() == pytest.approx(0.2)
    hold = rule[rule["group"] == "holdout"]
    assert hold["contacted"].mean() == pytest.approx(0.1, abs=0.02)
    assert 1 - rule.loc[rule["group"] == "campaign", "contacted"].mean() == pytest.approx(0.2, abs=0.02)
    x = f["x"].to_numpy()
    assert set(np.unique(x)) == {0.0, 1.0}
    with pytest.raises(ValueError, match="too large"):
        simulate_plan(CampaignPlan(arms={"a": 100}, holdout_share=0.5, baseline=0.02, r2=0.9, effect=-0.01))


@pytest.mark.slow
def test_power_predicts_campaign_2x2_rejection_rate():
    """Heterogeneous customers, rule versus model selection: the plan built from the world's truth
    predicts how often CampaignEstimator rejects no model effect."""
    kw = dict(n_base=40_000, volume=4_000, holdout_share=0.3, uplift_scale=0.12, model="responders")
    truth = campaign_2x2(random_state=0, **kw).truth.per_arm
    plan = CampaignPlan(
        arms={a: int(truth.loc[a, "n"]) for a in ("rule", "model")},
        holdout_share=0.3,
        baseline={a: truth.loc[a, "holdout_mean"] for a in ("rule", "model")},
        effect={a: truth.loc[a, "itt"] for a in ("rule", "model")},
        reference_arm="rule",
    )
    pred = power(plan).table()
    hits = {name: 0 for name in pred.index if not name.endswith("(pooled), ITT")}
    R = 300
    for seed in range(1, R + 1):
        ds = campaign_2x2(random_state=seed, **kw)
        t = CampaignEstimator(ds.design, estimands=("itt",)).fit(ds.data).estimate().table()
        for name in hits:
            hits[name] += abs(t.loc[name, "estimate"] / t.loc[name, "se"]) > 1.959964
    for name, h in hits.items():
        p = pred.loc[name, "power"]
        # the world's truth varies a little between seeds (selection is redrawn): allow 4 MC SEs
        assert abs(h / R - p) <= 4 * math.sqrt(max(p * (1 - p), 0.01) / R), (name, h / R, p)


# --------------------------------------------------------------------------- guardrails
def test_guardrail_power_by_hand_and_round_trips():
    p = CampaignPlan(arms={"offer": 40_000}, holdout_share=0.5, baseline=0.02, effect=0.001)
    res = power(p, margin=0.004, better="lower")
    row = res.row("campaign effect (offer), ITT")
    se = math.sqrt(0.02 * 0.98 / 20_000 + 0.021 * 0.979 / 20_000)
    # the guardrail is tested with the spread of a variant at the margin: 2.4%
    tested = math.sqrt(0.02 * 0.98 / 20_000 + 0.024 * 0.976 / 20_000)
    from scipy.stats import norm

    assert row["se"] == pytest.approx(se)
    assert row["power"] == pytest.approx(norm.cdf((0.004 - 0.001 - norm.ppf(0.975) * tested) / se))
    bigger = power(p.scaled(row["size_factor"]), margin=0.004, better="lower")
    assert bigger.table()["power"].iloc[0] == pytest.approx(0.8, abs=1e-6)
    assert power(p, margin=row["margin_needed"], better="lower").table()["power"].iloc[0] == pytest.approx(0.8)
    # the same harm where higher is better
    up = power(dataclasses.replace(p, outcome="continuous", sd=1.0, effect=-0.01), margin=0.05)
    down = power(dataclasses.replace(p, outcome="continuous", sd=1.0, effect=0.01), margin=0.05, better="lower")
    pd.testing.assert_frame_equal(up.table().drop(columns="effect"), down.table().drop(columns="effect"))
    assert "guardrail with margin 0.004" in res.summary() and res.to_dict()["margin"] == 0.004


def test_guardrail_without_an_expected_effect_is_checked_not_skipped():
    p = CampaignPlan(arms={"offer": 4_000}, holdout_share=0.5, baseline=0.02)
    check = power(p, margin=0.002, better="lower").diagnostics["power[campaign effect (offer), ITT]"]
    assert check.status == "warn" and "or a margin of" in check.message
    # a variant expected to do more harm than the margin: no size is enough
    res = power(dataclasses.replace(p, effect=0.003), margin=0.002, better="lower")
    assert np.isinf(res.table()["n_required"].iloc[0])
    assert "no size is enough" in res.summary()


@pytest.mark.parametrize("n, baseline, effect, margin", [(4_000, 0.1, 0.005, 0.03), (3_500, 0.005, 0.0, 0.008)])
def test_guardrail_power_matches_the_rate_at_which_abtest_guardrails_hold(n, baseline, effect, margin):
    from causal_finder.experiments import ABTest, Metric

    p = CampaignPlan(arms={"offer": n}, holdout_share=0.4, baseline=baseline, effect=effect)
    test = ABTest("group", "holdout", [Metric("x")], guardrails=[Metric("y", better="lower", margin=margin)])
    rng, reps, holds = np.random.default_rng(0), 600, 0
    for _ in range(reps):
        frame = simulate_plan(p, rng)[0].frame.assign(x=1.0)
        holds += test.fit(cf.CausalData(frame)).estimate().guardrails["finding"].iloc[0] == "holds"
    expected = power(p, margin=margin, better="lower").table()["power"].iloc[0]
    assert 0.5 < expected < 0.9
    assert holds / reps == pytest.approx(expected, abs=3.5 * math.sqrt(expected * (1 - expected) / reps))
    sim = power(p, margin=margin, better="lower", method="simulate", n_sims=300, random_state=1).table()
    assert sim["power"].iloc[0] == pytest.approx(expected, abs=3.5 * sim["power_se"].iloc[0])


def test_simulated_guardrail_power_for_a_very_rare_event():
    """In 14% of these tests nobody has the event. That is too little to show a margin of 0.15 points."""
    p = CampaignPlan(arms={"offer": 4_000}, holdout_share=0.5, baseline=0.0005)
    res = power(p, margin=0.0015, better="lower", method="simulate", n_sims=100, random_state=0).table()
    assert res["power"].iloc[0] < 0.1


def test_guardrail_power_for_several_arms_and_a_covariate():
    p = CampaignPlan(arms={"a": 4_000, "b": 2_000}, holdout_share=0.5, baseline=0.1, r2=0.3)
    t = power(p, margin=0.025, better="lower", method="simulate", n_sims=200, random_state=0).table()
    assert ((t["power"] - t["power_analytic"]).abs() < 4 * t["power_se"]).all()
    assert t["power"].iloc[0] > t["power"].iloc[1]


def test_guardrail_errors():
    for kw in (
        {"margin": 0},
        {"margin": -0.1},
        {"margin": 0.1, "target_power": 80},
        {"margin": 0.1, "better": "up"},
        {"margin": 0.1, "alternative": "larger"},
        {"margin": 0.1, "estimand": "rollout"},
    ):
        with pytest.raises(ValueError):
            power(two_arm(), **kw)


# --------------------------------------------------------------------------- inputs from history
def test_from_history_ratio_predicts_the_tests_standard_error():
    from causal_finder.experiments import ABTest, Ratio
    from causal_finder.simulate.worlds import ab_test

    ratio = ("fees", "transactions")
    before = ab_test(n=20_000, random_state=0).data
    p = CampaignPlan.from_history(before, arms={"offer": 30_000}, holdout_share=0.5, ratio=ratio)
    f = before.frame
    assert p.get("baseline", "offer") == pytest.approx(f["fees"].sum() / f["transactions"].sum())
    assert p.outcome == "continuous" and 0.02 < p.get("r2", "offer") < 0.5
    for adjust, r2 in ((None, 0.0), ("lin", p.r2)):
        predicted = power(dataclasses.replace(p, r2=r2)).table()["se"].iloc[0]
        test = ABTest("variant", "control", [Ratio(*ratio)], adjust=adjust)
        row = test.fit(ab_test(n=30_000, random_state=1).data).estimate().row("fees / transactions", "offer")
        assert row["se"] == pytest.approx(predicted, rel=0.05)
    with pytest.raises(ValueError, match="outcome= role, or give ratio="):
        CampaignPlan.from_history(before, arms={"offer": 100})
    with pytest.raises(ValueError, match="repeats"):
        rows = cf.CausalData(f.assign(customer=np.arange(len(f)) // 2), unit="customer")
        CampaignPlan.from_history(rows, arms={"offer": 100}, ratio=ratio)
    empty = cf.CausalData(f.assign(transactions=0))
    with pytest.raises(ValueError, match="must be positive"):
        CampaignPlan.from_history(empty, arms={"offer": 100}, ratio=ratio)


def test_from_history_cross_fitted_r2():
    rng = np.random.default_rng(0)
    n = 4_000
    x = rng.standard_normal((n, 2))
    y = 50 + 6 * x[:, 0] + 8 * rng.standard_normal(n)  # R2 = 36 / (36 + 64) = 0.36
    df = pd.DataFrame({"y": y, "x0": x[:, 0], "x1": x[:, 1]})
    p = CampaignPlan.from_history(
        cf.CausalData(df, outcome="y", covariates=["x0", "x1"]), arms={"a": 10_000}, holdout_share=0.2, effect=1.0
    )
    assert p.outcome == "continuous"
    assert p.get("r2", "a") == pytest.approx(0.36, abs=0.03)
    assert p.get("baseline", "a") == pytest.approx(50, abs=0.5)
    assert p.get("sd", "a") == pytest.approx(10, abs=0.3)
    # many useless covariates: in-sample R2 would be about 50/300, the cross-fitted one is about 0
    noise = pd.DataFrame(rng.standard_normal((300, 50)), columns=[f"c{i}" for i in range(50)]).assign(y=y[:300])
    p = CampaignPlan.from_history(
        cf.CausalData(noise, outcome="y", covariates=[f"c{i}" for i in range(50)]), arms={"a": 1}, effect=0.0
    )
    assert p.get("r2", "a") < 0.03


def test_from_history_predicts_the_next_tests_standard_error():
    """Close the loop: plan from last campaign's holdouts, run the next campaign, compare SEs."""
    kw = dict(n_base=60_000, volume=6_000, holdout_share=0.3, outcome="continuous")
    last = campaign_2x2(random_state=1, **kw)
    f = last.data.frame
    hold = f[f["group"] == "holdout"]
    history = cf.CausalData(hold, outcome="spend", covariates=list(last.data.covariates))
    nxt = campaign_2x2(random_state=2, **kw)
    t = CampaignEstimator(nxt.design, estimands=("itt",), adjust="lin").fit(nxt.data).estimate().table()
    sizes = nxt.data.frame["selection_arm"].value_counts().to_dict()
    plan = CampaignPlan.from_history(history, arms=sizes, design=last.design, holdout_share=0.3, effect=0.0)
    assert plan.get("r2", "model") > 0.2
    pred = power(plan).table()
    for arm in ("rule", "model"):
        name = f"campaign effect ({arm}), ITT"
        assert pred.loc[name, "se"] == pytest.approx(t.loc[name, "se"], rel=0.10)


def test_from_history_detects_binary_and_needs_rows():
    ds = campaign_2x2(n_base=20_000, volume=2_000, random_state=4)
    f = ds.data.frame
    hist = cf.CausalData(f[f["group"] == "holdout"], outcome="converted", covariates=["value", "engagement"])
    p = CampaignPlan.from_history(hist, arms={"rule": 5_000, "model": 5_000}, design=ds.design, effect=0.01)
    assert p.outcome == "binary" and p.get("baseline", "model") != p.get("baseline", "rule")
    with pytest.raises(ValueError, match="too few rows"):
        CampaignPlan.from_history(hist, arms={"nobody": 10}, design=ds.design, effect=0.01)


# --------------------------------------------------------------------------- finished tests
def test_campaign_result_mde_is_the_achieved_sensitivity():
    ds = campaign_2x2(n_base=40_000, volume=4_000, holdout_share=0.5, random_state=5)
    res = CampaignEstimator(ds.design).fit(ds.data).estimate()
    m = res.mde()
    dof = res.dof[m.index].to_numpy()
    assert 1_800 < dof.min() <= dof.max() < 2_200  # the smaller group, less 1
    reach = stats.t.ppf(0.975, dof) + stats.t.ppf(0.8, dof)
    assert reach == pytest.approx(2.80158, rel=2e-3)
    assert m["mde"].to_numpy() == pytest.approx(reach * m["se"].to_numpy(), rel=1e-5)
    assert MODEL in m.index and "selection difference (model - rule), holdouts" not in m.index
    one = res.mde(alternative="larger")
    assert one["mde"].to_numpy() == pytest.approx(2.4865 * one["se"].to_numpy(), rel=2e-3)


def test_campaign_estimator_accepts_one_arm():
    ds = campaign_2x2(n_base=20_000, volume=2_000, holdout_share=0.5, random_state=6)
    f = ds.data.frame
    rule = cf.CausalData(f[f["selection_arm"] == "rule"], treatment="contacted", outcome="converted")
    t = CampaignEstimator(ds.design).fit(rule).estimate().table()
    assert "campaign effect (rule), ITT" in t.index
    assert not any(i.startswith("model effect") for i in t.index)


# --------------------------------------------------------------------------- references
@pytest.mark.reference
def test_matches_statsmodels_for_one_arm():
    sm_power = pytest.importorskip("statsmodels.stats.power")
    sm_prop = pytest.importorskip("statsmodels.stats.proportion")
    # continuous: NormalIndPower (campaign group is sample 1, ratio = holdout / campaign)
    for n, h, d, alt, sm_alt in ((2_000, 0.2, 0.15, "two-sided", "two-sided"), (900, 0.5, 0.1, "larger", "larger")):
        p = CampaignPlan(arms={"a": n}, holdout_share=h, outcome="continuous", baseline=0.0, sd=1.0, effect=d)
        ours = power(p, alternative=alt).table().iloc[0]
        ref = sm_power.NormalIndPower().power(d, nobs1=n * (1 - h), alpha=0.05, ratio=h / (1 - h), alternative=sm_alt)
        assert ours["power"] == pytest.approx(ref, abs=1e-12)
        n1 = sm_power.NormalIndPower().solve_power(d, nobs1=None, alpha=0.05, power=0.8, ratio=h / (1 - h))
        if alt == "two-sided":
            assert ours["size_factor"] * n == pytest.approx(n1 / (1 - h), rel=1e-6)
    # binary: normal_power_het with the unpooled SD is our test exactly
    p0, tau, n, h = 0.05, 0.012, 8_000, 0.3
    p = CampaignPlan(arms={"a": n}, holdout_share=h, baseline=p0, effect=tau)
    ours = power(p).table().iloc[0]["power"]
    ratio = h / (1 - h)
    sd_alt = math.sqrt((p0 + tau) * (1 - p0 - tau) + p0 * (1 - p0) / ratio)
    ref = sm_power.normal_power_het(tau, n * (1 - h), 0.05, std_null=sd_alt, std_alternative=sd_alt)
    assert ours == pytest.approx(ref, abs=1e-12)
    # power_proportions_2indep uses the pooled SD under the null: close, not equal
    pooled = sm_prop.power_proportions_2indep(tau, p0, n * (1 - h), ratio=ratio, return_results=False)
    assert ours == pytest.approx(pooled, abs=0.05)
