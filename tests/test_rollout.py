"""The rollout effect and the verdict of a campaign test whose holdouts leaked (docs/design.md, Section 10.12)."""

import warnings
from itertools import product

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, FactorialCampaign
from causal_finder.simulate.worlds import campaign_2x2

LEAK = {"rule": 0.05, "model": 0.15}


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def world(seed=0, **kw):
    kw = {"n_base": 60_000, "volume": 10_000, "holdout_share": 0.3, "contamination": LEAK, **kw}
    return campaign_2x2(random_state=seed, **kw)


def fit(ds, frame=None, design=None, **kw):
    data = ds.data if frame is None else cf.CausalData(frame, "contacted", ds.data.outcome, ds.data.covariates)
    return CampaignEstimator(design or ds.design, **kw).fit(data).estimate()


def tiny(y, z, d, arm=None):
    """A frame and design from plain arrays."""
    arm = np.repeat("a", len(y)) if arm is None else arm
    f = pd.DataFrame({"arm": arm, "z": z, "d": np.asarray(d, dtype=float), "y": np.asarray(y, dtype=float)})
    f["flag"] = np.arange(len(y)) % 2  # an unrelated column, so that the frame is never all constant
    design = FactorialCampaign(selection="arm", assigned="z", contacted="d", holdout=0, campaign=1)
    return cf.CausalData(f, treatment="d", outcome="y"), design


# ------------------------------------------------------------------ arithmetic
def test_without_a_leak_the_rollout_effect_is_the_itt():
    ds = world(contamination=0.0, non_delivery=0.1)
    tab = fit(ds, adjust="lin").table()
    for q in ("campaign effect (rule)", "campaign effect (model)", "model effect (model - rule)"):
        a, b = tab.loc[f"{q}, ITT"], tab.loc[f"{q}, rollout"]
        cols = ["estimate", "se", "ci_low", "ci_high"]
        np.testing.assert_allclose(a[cols].astype(float), b[cols].astype(float), rtol=1e-9)


@pytest.mark.parametrize("cluster", [None, "household"])
def test_response_zero_is_the_itt_and_one_is_the_cace_times_delivery(cluster):
    ds = world(non_delivery=0.1)
    f = ds.data.frame
    f["household"] = np.arange(len(f)) // 3
    res = fit(ds, f, cluster=cluster, leaked_response=(0.0, 1.0))
    tab = res.table()
    for arm in ("rule", "model"):
        itt, roll = tab.loc[f"campaign effect ({arm}), ITT"], tab.loc[f"campaign effect ({arm}), rollout"]
        p1 = 1 - res.arms.loc[arm, "non_delivery"]
        assert roll["estimate"] == pytest.approx(tab.loc[f"campaign effect ({arm}), CACE", "estimate"] * p1, rel=1e-10)
        det = res.rollout.loc[f"campaign effect ({arm}), rollout"]
        # the envelope is the wider of the ITT's interval (response 0) and the interval at response 1
        assert det["ci_low"] == pytest.approx(min(itt["ci_low"], det["ci_low_at_1"]), rel=1e-9)
        assert det["ci_high"] == pytest.approx(max(itt["ci_high"], det["ci_high_at_1"]), rel=1e-9)


def test_standard_error_matches_the_bootstrap():
    ds = world(volume=4_000, non_delivery=0.1)
    f = ds.data.frame
    row = fit(ds).table().loc["model effect (model - rule), rollout"]
    rng, draws = np.random.default_rng(0), []
    arms = [f[f.selection_arm == a] for a in ("rule", "model")]
    parts = [(g.converted.to_numpy(), (g.group == "campaign").to_numpy(), g.contacted.to_numpy()) for g in arms]
    for _ in range(3000):
        est = []
        for y, z, d in parts:
            i = rng.integers(0, len(y), len(y))
            y_, z_, d_ = y[i], z[i], d[i]
            p1, p0 = d_[z_].mean(), d_[~z_].mean()
            est.append((y_[z_].mean() - y_[~z_].mean()) * p1 / (p1 - p0))
        draws.append(est[1] - est[0])
    assert np.mean(draws) == pytest.approx(row["estimate"], abs=0.1 * row["se"])
    assert np.std(draws) == pytest.approx(row["se"], rel=0.05)


def test_range_covers_every_response_in_it_and_break_even_is_where_the_sign_changes():
    res = fit(world(model="rule_like", uplift_scale=0.4, contamination={"rule": 0.2, "model": 0.05}))
    tab, det = res.table(), res.rollout.loc["model effect (model - rule), rollout"]
    k = {a: r["contamination"] / (1 - r["non_delivery"] - r["contamination"]) for a, r in res.arms.iterrows()}
    itt = {a: tab.loc[f"campaign effect ({a}), ITT", "estimate"] for a in k}

    def effect(r_model, r_rule):
        return itt["model"] * (1 + r_model * k["model"]) - itt["rule"] * (1 + r_rule * k["rule"])

    grid = [effect(a, b) for a, b in product(np.linspace(0, 2, 5), repeat=2)]
    assert det["ci_low"] < min(grid) and max(grid) < det["ci_high"]
    assert effect(1, 1) == pytest.approx(det["estimate"], rel=1e-9)
    assert effect(det["break_even"], det["break_even"]) == pytest.approx(0, abs=1e-12)


def test_no_assumption_bounds_hold_for_extreme_responses_and_are_as_wide_as_the_leak():
    for response in (-1.0, 0.0, 4.0):
        ds = world(always_taker_effect=response, volume=20_000, n_base=100_000)
        res = fit(ds)
        for arm in ("rule", "model"):
            det = res.rollout.loc[f"campaign effect ({arm}), rollout"]
            assert det["no_assumption_low"] <= ds.truth[arm, "rollout"] <= det["no_assumption_high"]
            assert det["no_assumption_high"] - det["no_assumption_low"] > res.arms.loc[arm, "contamination"]
    ds = world(outcome="continuous")
    assert fit(ds).rollout["no_assumption_low"].isna().all()  # a continuous outcome has no natural limits


# ------------------------------------------------------------------ known truth
def test_leak_gap_makes_a_useless_model_win_on_the_itt_but_not_on_the_rollout_effect():
    ds = world(
        1, model="rule_like", outcome="continuous", uplift_scale=0.5, n_base=200_000, volume=80_000,
        holdout_share=0.5, contamination={"rule": 0.3, "model": 0.05},
    )  # fmt: skip
    assert abs(ds.truth.interaction["rollout"]) < 0.1 and ds.truth.interaction["itt"] > 1
    tab = fit(ds).table()
    assert tab.loc["model effect (model - rule), ITT", "ci_low"] > 0  # wrong for a rollout decision
    roll = tab.loc["model effect (model - rule), rollout"]
    assert abs(roll["estimate"] - ds.truth.interaction["rollout"]) < 4 * roll["se"]
    assert roll["ci_low"] < 0 < roll["ci_high"]
    itt_only = fit(ds, estimands=("itt",)).verdict()
    assert itt_only.loc["model effect (model - rule)", "verdict"] == "adds"
    assert fit(ds).verdict().loc["model effect (model - rule)", "verdict"].startswith("cannot say")


def test_world_truth_of_the_rollout_effect():
    ds = world(non_delivery=0.1, always_taker_effect=1.7, contamination_by="score")
    for arm in ("rule", "model"):
        g = ds.full[ds.full.selection_arm == arm]
        assert ds.truth[arm, "rollout"] == pytest.approx((g.contact_effect * g.d_if_campaign).mean(), rel=1e-12)
    clean = world(contamination=0.0, non_delivery=0.1)
    assert clean.truth["rule", "rollout"] == pytest.approx(clean.truth["rule", "itt"], rel=1e-12)


def test_world_record_errors_moved_holdouts_and_late_contact():
    ds = world(unrecorded={"model": 0.5}, moved_holdouts={"rule": 1.0})
    plain = world()
    f, full = ds.data.frame, ds.full
    same = [c for c in full.columns if not c.startswith("recorded_")]
    pd.testing.assert_frame_equal(full[same], plain.full[same])  # the customers and what happened do not change
    rule, model = full.selection_arm == "rule", full.selection_arm == "model"
    leaked = (full.group == "holdout") & (full.contacted == 1)
    assert (f.loc[rule & leaked, "group"] == "campaign").all() and (f.loc[rule & leaked, "contacted"] == 1).all()
    assert f.loc[model & leaked, "contacted"].mean() == pytest.approx(0.5, abs=0.1)
    assert (f.loc[~leaked, "group"] == full.loc[~leaked, "group"]).all()
    # contact at the very end of the window has no effect: the holdouts might as well not have been contacted
    late = world(late_contact=1.0)
    for arm in ("rule", "model"):
        assert late.truth[arm, "itt"] == pytest.approx(late.truth[arm, "rollout"], rel=1e-12)
        assert late.truth[arm, "rollout"] == pytest.approx(plain.truth[arm, "rollout"], rel=1e-12)
    with pytest.raises(ValueError, match="late_contact"):
        world(late_contact=2.0)


@pytest.mark.slow
@pytest.mark.parametrize("response", [0.0, 1.0, 2.0])
def test_rollout_interval_covers_when_the_response_is_in_the_range(response):
    hits = {"range": 0, "at_1": 0}
    reps = 300
    for seed in range(reps):
        ds = world(seed, always_taker_effect=response, volume=5_000, n_base=20_000, non_delivery=0.1)
        det = fit(ds).rollout.loc["model effect (model - rule), rollout"]
        t = ds.truth.interaction["rollout"]
        hits["range"] += det["ci_low"] <= t <= det["ci_high"]
        hits["at_1"] += det["ci_low_at_1"] <= t <= det["ci_high_at_1"]
    assert hits["range"] / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)
    if response == 1.0:
        assert abs(hits["at_1"] / reps - 0.95) <= 3 * np.sqrt(0.95 * 0.05 / reps)


# ------------------------------------------------------------------ contact records
def test_missing_records_cover_every_way_to_fill_them_in():
    rng = np.random.default_rng(3)
    n = 60
    z = np.r_[np.zeros(20, int), np.ones(40, int)]
    d = np.where(z == 1, rng.random(n) < 0.9, rng.random(n) < 0.15).astype(float)
    y = 10 * z + rng.normal(size=n)
    gaps = np.array([0, 1, 2, 30, 31])
    d_gap = d.copy()
    d_gap[gaps] = np.nan
    data, design = tiny(y, z, d_gap)
    res = CampaignEstimator(design).fit(data).estimate()
    roll, cace = res.row("campaign effect (a), rollout"), res.row("campaign effect (a), CACE")
    assert "contact_records[a]" in res.diagnostics
    for fill in product([0.0, 1.0], repeat=len(gaps)):
        d_full = d.copy()
        d_full[gaps] = fill
        full = CampaignEstimator(design).fit(tiny(y, z, d_full)[0]).estimate()
        a, b = full.row("campaign effect (a), rollout"), full.row("campaign effect (a), CACE")
        assert roll["ci_low"] <= a["estimate"] <= roll["ci_high"]
        # with 20 holdouts the first few contacts raise the error faster than the estimate: a little can stick out
        slack = 0.05 * (roll["ci_high"] - roll["ci_low"])
        assert roll["ci_low"] <= a["ci_low"] + slack and a["ci_high"] <= roll["ci_high"] + slack
        assert cace["ci_low"] <= b["estimate"] <= cace["ci_high"]


def test_stated_record_errors_correct_the_contact_rate():
    ds = world(contamination=0.15, volume=20_000, n_base=100_000)
    f = ds.data.frame
    rng = np.random.default_rng(0)
    hidden = (f["group"] == "holdout") & (f["contacted"] == 1) & (rng.random(len(f)) < 2 / 3)
    f.loc[hidden, "contacted"] = 0  # two in three leaks were never written down
    full, wrong = fit(ds), fit(ds, f)
    fixed = fit(ds, f, contact_errors={"holdout": {"missed": (2 / 3, 2 / 3)}})
    ranged = fit(ds, f, contact_errors={"holdout": {"missed": (0.0, 0.8)}})
    for arm in ("rule", "model"):
        q = f"campaign effect ({arm}), rollout"
        right = full.row(q)["estimate"]
        assert wrong.row(q)["estimate"] < right
        assert fixed.row(q)["estimate"] == pytest.approx(right, rel=0.02)
        # tolerances: the platforms' numerical libraries differ in the last digit
        assert ranged.row(q)["ci_low"] <= wrong.row(q)["ci_low"] + 1e-12
        assert ranged.row(q)["ci_high"] > full.row(q)["ci_high"]
        itt = f"campaign effect ({arm}), ITT"
        assert fixed.row(itt)["estimate"] == pytest.approx(full.row(itt)["estimate"], rel=1e-12)


def test_unrecorded_holdout_contacts_need_a_stated_rate():
    ds = world()
    f = ds.data.frame
    f["contacted"] = f["contacted"].astype(float)
    f.loc[f["group"] == "holdout", "contacted"] = np.nan
    res = fit(ds, f)
    assert np.isinf(res.row("model effect (model - rule), rollout")["ci_high"])
    v = res.verdict()
    assert (v["verdict"] == "do not use").all() and v["reason"].str.contains("contact records").all()
    stated = fit(ds, f, contact_errors={a: {"holdout": {"rate": (0.0, 2 * r)}} for a, r in LEAK.items()})
    t = ds.truth.interaction["rollout"]
    row = stated.row("model effect (model - rule), rollout")
    assert row["ci_low"] <= t <= row["ci_high"]
    assert np.isfinite(row["se"])


# ------------------------------------------------------------------ verdict
def test_verdict_rules():
    big = world(volume=25_000, n_base=100_000, uplift_scale=0.3)
    v = fit(big).verdict()
    assert list(v.index) == ["campaign effect (rule)", "campaign effect (model)", "model effect (model - rule)"]
    assert (v["verdict"] == "adds").all() and (v["favourable"] == True).all()  # noqa: E712
    assert (fit(big).verdict(better="lower")["favourable"] == False).all()  # noqa: E712
    few = fit(world(volume=300, n_base=5_000)).verdict()
    assert few.loc["model effect (model - rule)", "verdict"] == "cannot say: too few customers"
    assert few.loc["model effect (model - rule)", "favourable"] is None
    f = big.data.frame
    f["converted"] = 1 - f["converted"]
    assert (fit(big, f).verdict()["verdict"] == "reduces").all()


def test_verdict_says_when_the_answer_rests_on_the_contacted_holdouts():
    # contact adds 10 in the rule arm (5% leak) and 11 in the model arm (40% leak), almost without noise
    rng = np.random.default_rng(0)
    n = 2_000
    arm = np.repeat(["a", "b"], n)
    z = np.tile(np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)], 2)
    leaked = np.tile(np.arange(n) % 100, 2) < np.where(arm == "a", 5, 40)
    d = np.where(z == 1, 1, leaked)
    y = np.where(arm == "a", 10.0, 11.0) * d + 0.1 * rng.normal(size=2 * n)
    data, design = tiny(y, z, d, arm)
    res = CampaignEstimator(design).fit(data).estimate()
    v, det = res.verdict(), res.rollout.loc["model effect (b - a), rollout"]
    assert det["estimate"] == pytest.approx(1.0, abs=0.05) and det["ci_low_at_1"] > 0
    assert v.loc["model effect (b - a)", "verdict"] == "cannot say: depends on the contacted holdouts"
    assert f"{det['break_even']:.2f}" in v.loc["model effect (b - a)", "reason"]
    # with 6.6 against 9.5 at response 0 and 11 against 10 at response 1, the sign changes at 2.9 / 3.9
    assert det["break_even"] == pytest.approx(2.9 / 3.9, abs=0.02)
    assert v.loc["campaign effect (b)", "verdict"] == "adds"  # one arm's sign does not depend on it
    sure = CampaignEstimator(design, leaked_response=(0.9, 1.1)).fit(data).estimate().verdict()
    assert sure.loc["model effect (b - a)", "verdict"] == "adds"


def test_verdict_refuses_broken_tests():
    ratio = fit(world(actual_holdout_share=0.27)).verdict()
    assert (ratio["verdict"] == "do not use").all() and ratio["reason"].str.contains("holdout share").all()
    ds = world()
    f = ds.data.frame
    f.loc[f["group"] == "campaign", "value"] += 0.5  # the campaign group was different before the campaign
    assert (fit(ds, f).verdict()["reason"].str.contains("before the campaign")).all()
    # one bad arm spoils its own answer and the model effect, not the other arm's
    f = ds.data.frame
    f.loc[(f["group"] == "campaign") & (f["selection_arm"] == "model"), "value"] += 0.5
    one = fit(ds, f).verdict()["verdict"]
    assert one["campaign effect (rule)"] != "do not use"
    assert one["campaign effect (model)"] == one["model effect (model - rule)"] == "do not use"
    weak = fit(world(volume=400, n_base=5_000, contamination=0.48, non_delivery=0.48)).verdict()
    assert (weak["verdict"] == "do not use").all()
    with pytest.raises(ValueError, match="better"):
        fit(ds).verdict(better="up")


def test_one_arm_has_a_rollout_effect_and_a_verdict():
    ds = world(contamination=0.1)
    f = ds.data.frame.query("selection_arm == 'rule'").reset_index(drop=True)
    res = fit(ds, f)
    assert list(res.rollout.index) == ["campaign effect (rule), rollout"]
    assert len(res.verdict()) == 1


@pytest.mark.parametrize(
    "kw",
    [
        {"leaked_response": (2.0, 0.0)},
        {"leaked_response": (0.0, 0.5)},
        {"leaked_response": 1.0},
        {"leaked_response": {"rule": (0, 2)}},
        {"contact_errors": {}},
        {"contact_errors": {"holdouts": {"missed": (0, 0.1)}}},
        {"contact_errors": {"holdout": {"lost": (0, 0.1)}}},
        {"contact_errors": {"holdout": {"missed": (0, 1.0)}}},
        {"contact_errors": {"holdout": {"missed": (0, 0.1), "rate": (0, 0.1)}}},
        {"contact_errors": {"rule": {"missed": (0, 0.1)}}},
        {"estimands": ("rollout",)},
    ],
)
def test_bad_settings_are_refused(kw):
    with pytest.raises(ValueError):
        fit(world(volume=500, n_base=5_000), **kw)
