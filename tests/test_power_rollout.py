"""Planning for the rollout effect: power(plan, estimand="rollout") (docs/design.md, Sections 10.9 and 10.12).

Known truth: the share of simulated tests whose rollout interval excludes zero matches the predicted power.
Reference: without a leak the rollout effect is the ITT, whose power test_power.py compares with statsmodels.
"""

import dataclasses
import math
import warnings

import numpy as np
import pytest

from causal_finder.experiments import CampaignEstimator, CampaignPlan, power, power_curve, simulate_plan

MODEL = "model effect (model - rule), rollout"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def leaky(**kw):
    base = dict(
        arms={"rule": 20_000, "model": 20_000},
        holdout_share=0.2,
        baseline=0.05,
        effect={"rule": 0.017, "model": 0.034},
        contamination={"rule": 0.05, "model": 0.15},
        non_delivery=0.1,
    )
    return CampaignPlan(**(base | kw))


def rollout(plan, **kw):
    return power(plan, estimand="rollout", **kw).table()


@pytest.mark.parametrize("alternative", ["two-sided", "larger"])
def test_without_a_leak_it_is_the_itt(alternative):
    plan = leaky(contamination=0.0)
    ours, itt = rollout(plan, alternative=alternative), power(plan, alternative=alternative).table()
    for name, row in ours.iterrows():
        same = itt.loc[name.replace("rollout", "ITT")]
        for col in ("effect", "se", "power"):
            assert row[col] == pytest.approx(same[col], rel=1e-9)
        for col in ("mde", "size_factor"):  # the ITT's also counts the wrong-side tail
            assert row[col] == pytest.approx(same[col], rel=1e-4)
        assert row["mde_floor"] == 0


def test_effects_are_scaled_to_the_rollout():
    t = rollout(leaky())
    assert t.loc["campaign effect (model), rollout", "effect"] == pytest.approx(0.034 * 0.90 / 0.75)
    assert t.loc[MODEL, "effect"] == pytest.approx(0.034 * 0.90 / 0.75 - 0.017 * 0.90 / 0.85)
    # the contact scale: rolled out, everyone delivered to gains the effect of contact
    t = rollout(leaky(effect={"rule": 0.02, "model": 0.04}, effect_scale="contact"))
    assert t.loc[MODEL, "effect"] == pytest.approx(0.9 * 0.02)


@pytest.mark.parametrize("alternative,sign", [("two-sided", 1), ("larger", 1), ("smaller", -1)])
def test_round_trips_mde_and_sample_size(alternative, sign):
    plan = leaky(baseline=0.2, effect={"rule": sign * 0.02, "model": sign * 0.06})
    t = rollout(plan, alternative=alternative)
    factor = {"rule": 0.90 / 0.85, "model": 0.90 / 0.75}
    for name, arm in (("campaign effect (rule), rollout", "rule"), (MODEL, "model")):
        assert np.sign(t.loc[name, "mde"]) == sign
        target = t.loc[name, "mde"] + (plan.effect["rule"] * factor["rule"] if name == MODEL else 0)
        at_mde = dataclasses.replace(plan, effect=plan.effect | {arm: target / factor[arm]})
        assert rollout(at_mde, alternative=alternative).loc[name, "power"] == pytest.approx(0.8, abs=1e-6)
        bigger = plan.scaled(t.loc[name, "size_factor"])
        assert rollout(bigger, alternative=alternative).loc[name, "power"] == pytest.approx(0.8, abs=1e-6)


def test_a_leak_sets_a_floor_that_no_size_beats():
    plan = leaky(effect=0.034)
    # by hand: the model's lowest rollout (response 0) must beat the rule's highest (response 2)
    itt = 0.034 * (1 + 2 * 0.05 / 0.85)
    floor = itt * 0.90 / 0.75 - 0.034 * 0.90 / 0.85
    t = rollout(plan)
    assert t.loc[MODEL, "mde_floor"] == pytest.approx(floor)
    assert t.loc[MODEL, "effect"] < floor and np.isinf(t.loc[MODEL, "n_required"])
    assert rollout(plan.scaled(1e7)).loc[MODEL, "mde"] == pytest.approx(floor, rel=1e-3)
    assert rollout(plan.scaled(1e7)).loc[MODEL, "power"] < 0.01
    res = power(plan, estimand="rollout")
    assert "no number of customers is enough" in res.diagnostics[f"power[{MODEL}]"].message
    assert "no size is enough" in res.summary()
    assert res.to_dict()["leaked_response"] == {"rule": [0.0, 2.0], "model": [0.0, 2.0]}
    # evidence that narrows the range lowers the floor; knowing the response removes it
    assert rollout(plan, leaked_response=(0.5, 1.5)).loc[MODEL, "mde_floor"] < floor
    assert rollout(plan, leaked_response=(1, 1)).loc[MODEL, "mde_floor"] == pytest.approx(0, abs=1e-12)


def test_more_leak_less_power():
    t = power_curve(leaky(), "contamination", [0.0, 0.05, 0.15, 0.3], estimand="rollout")
    model = t[t["quantity"] == MODEL]
    assert (np.diff(model["power"]) < 0).all()
    assert (np.diff(model["mde_floor"]) > 0).all()


def test_standard_error_matches_the_estimator():
    plan = leaky(arms={"rule": 400_000, "model": 400_000}, r2=0.2)
    data, design = simulate_plan(plan, 0)
    res = CampaignEstimator(design, adjust="lin").fit(data).estimate()
    t = rollout(plan)
    for name in t.index:
        assert t.loc[name, "se"] == pytest.approx(res.row(name)["se"], rel=0.02)


def test_an_effect_too_large_for_the_base_rate_is_still_answered():
    t = rollout(leaky(effect={"rule": 0.2, "model": 0.6}))
    assert np.isfinite(t[["se", "power", "mde"]].to_numpy()).all()


def test_errors():
    with pytest.raises(ValueError, match="estimand"):
        power(leaky(), estimand="cace")
    with pytest.raises(ValueError, match="contain 1"):
        power(leaky(), estimand="rollout", leaked_response=(0, 0.5))


@pytest.mark.slow
@pytest.mark.parametrize(
    "plan",
    [
        leaky(),
        leaky(outcome="continuous", sd=1.0, baseline=0.0, effect={"rule": 0.1, "model": 0.21}, r2=0.3),
        leaky(effect={"rule": 0.034, "model": 0.017}),
    ],
    ids=["binary", "continuous with a covariate", "model worse"],
)
def test_simulated_tests_match_the_predicted_power(plan):
    t = rollout(plan, method="simulate", n_sims=400, random_state=1)
    se = np.sqrt(t["power_analytic"] * (1 - t["power_analytic"]) / 400)
    assert (abs(t["power"] - t["power_analytic"]) <= 3.5 * se + 1e-3).all(), t
    assert math.isclose(t.loc[MODEL, "effect"], rollout(plan).loc[MODEL, "effect"])
