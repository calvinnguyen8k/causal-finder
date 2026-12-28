"""Looks at a running test (docs/design.md, Section 10.14): the levels, and ``ABTest.monitor`` for primary metrics.

Known truth from ``simulate.worlds.ab_test``. References for the levels: published limits, SciPy's
multivariate normal distribution, and simulated paths.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio, report
from causal_finder.experiments._spending import careful, even, levels
from causal_finder.simulate.worlds import ab_test

HALVES = {"control": 0.5, "offer": 0.5}
PLAN = {"entered": "entered", "outcome_days": 7, "start": "2027-01-04", "end": "2027-01-31"}
LAST = "2027-02-07"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def ab(primary=("converted",), **kw):
    primary = [m if isinstance(m, Metric | Ratio) else Metric(m) for m in primary]
    return ABTest("variant", "control", primary, **{"planned_shares": HALVES, **kw})


def limits(shares, spreads, spend, alpha=0.025):
    return stats.norm.isf(levels(shares, spreads, spend, alpha))


# --------------------------------------------------------------------------- levels
def test_last_limits_match_a_published_table():
    """Five equal looks, one-sided 0.025: https://pmc.ncbi.nlm.nih.gov/articles/PMC4024106/table/T2."""
    t = np.arange(1, 6) / 5
    assert limits(t, t, careful)[-1] == pytest.approx(2.03, abs=0.005)
    assert limits(t, t, even)[-1] == pytest.approx(2.39, abs=0.005)


@pytest.mark.parametrize("spend", [careful, even])
def test_levels_spend_the_budget_as_the_multivariate_normal_says(spend):
    shares, spreads = np.array([0.2, 0.5, 0.6, 1.0]), np.array([1.0, 4.0, 4.1, 7.0])
    z = limits(shares, spreads, spend)
    corr = np.sqrt(np.minimum.outer(spreads, spreads) / np.maximum.outer(spreads, spreads))
    for k in range(2, 5):
        inside = stats.multivariate_normal(cov=corr[:k, :k], abseps=1e-7, releps=1e-7, maxpts=2_000_000, seed=0)
        assert 1 - inside.cdf(z[:k]) == pytest.approx(spend(shares[k - 1], 0.025), abs=2e-5)


@pytest.mark.parametrize("spend", [careful, even])
def test_levels_with_tiny_and_empty_steps(spend):
    """A day may bring almost no customers, or none: simulated paths still stop as often as promised."""
    shares = np.array([0.1, 0.2, 0.3, 0.3001, 0.6, 0.8, 0.9, 1.0])
    spreads = np.array([1, 5, 5.0001, 5.2, 5.2, 20, 20.01, 20.01])
    z = limits(shares, spreads, spend)
    steps = np.random.default_rng(0).standard_normal((400_000, 8)) * np.sqrt(np.diff(spreads, prepend=0))
    crossed = np.cumsum(steps, axis=1) > z * np.sqrt(spreads)
    for look in (4, 7):
        promised = spend(shares[look], 0.025)
        assert crossed[:, : look + 1].any(axis=1).mean() == pytest.approx(promised, abs=4 * np.sqrt(promised / 400_000))


def test_levels_of_one_look_of_many_looks_and_of_earlier_looks():
    assert levels([1.0], [3.0], careful, 0.025) == pytest.approx([0.025])
    t = np.arange(1, 366) / 365
    for spend in (careful, even):
        all_looks = levels(t, t, spend, 0.025)
        assert np.isfinite(all_looks).all() and (all_looks >= 0).all() and all_looks[-1] > 0
        assert levels(t[:100], t[:100], spend, 0.025) == pytest.approx(all_looks[:100], abs=0)


# --------------------------------------------------------------------------- the simulated world
def test_world_with_entry_days_and_drift():
    plain, dated = ab_test(n=1_000, random_state=0), ab_test(n=1_000, entry_days=5, random_state=0)
    assert "entered" not in plain.data.columns and set(dated.data["entered"].dt.day) == {4, 5, 6, 7, 8}
    ds = ab_test(n=400_000, entry_days=5, drift=1.0, lifts={"offer": {"converted": 0.2}}, random_state=0)
    f = ds.data.frame
    by_day = f[f["variant"] == "control"].groupby("entered")["converted"].mean()
    assert by_day.to_numpy() == pytest.approx(0.1 * np.array([0.5, 0.75, 1, 1.25, 1.5]), abs=0.006)
    t = ab(["converted", Ratio("fees", "transactions")]).fit(ds.data).estimate().table()
    truth = ds.truth.table.loc[t.index]
    assert ((t["estimate"] - truth["estimate"]).abs() < 4 * t["se"]).all()
    branches = ab_test(n=1_000, n_branches=20, entry_days=5, random_state=0).data.frame
    assert (branches.groupby("branch")["entered"].nunique() == 1).all()
    for kw in ({"drift": 0.5}, {"drift": 2.0, "entry_days": 5}, {"drift": 1.9, "entry_days": 5, "base_rate": 0.4}):
        with pytest.raises(ValueError, match="drift"):
            ab_test(n=100, **kw)


# --------------------------------------------------------------------------- looks
def test_one_look_at_the_end_is_the_ordinary_test():
    ds = ab_test(n=5_000, entry_days=28, lifts={"offer": {"converted": 0.2}}, random_state=1)
    for kw in ({}, {"adjust": "lin"}):
        test = ab([Metric("converted"), Ratio("fees", "transactions")], **kw)
        watch = test.monitor(ds.data, as_of=LAST, looks=[LAST], **PLAN)
        row, ref = watch.path().loc[pd.Timestamp(LAST)], test.fit(ds.data).estimate().table()
        assert list(row.index) == list(ref.index) and list(row["role"]) == list(ref["role"])
        row, ref = (t[t["role"] == "primary"] for t in (row, ref))
        for ours, theirs in (("estimate",) * 2, ("se",) * 2, ("p_value",) * 2):
            assert row[ours].to_numpy() == pytest.approx(ref[theirs].to_numpy(), rel=1e-12)
        for side in ("low", "high"):  # two metrics: Bonferroni
            gap = np.abs(row[f"ci_{side}"].to_numpy() - ref[f"ci_adjusted_{side}"].to_numpy())
            assert (gap < 0.01 * row["se"]).all()  # ours also allows for the test with equal spread
        assert row[["level_improved", "level_worse"]].to_numpy() == pytest.approx(0.025)


def test_a_look_uses_only_final_customers_and_stays_the_same():
    ds = ab_test(n=6_000, entry_days=28, lifts={"offer": {"converted": 0.3}}, random_state=2)
    f, day = ds.data.frame, pd.Timestamp("2027-01-20")
    whole = ab().monitor(ds.data, as_of=LAST, **PLAN)
    # what was known on that day: later customers are absent, and unfinished outcomes are missing
    known = f[f["entered"] <= day].copy()
    pending = known["entered"] > day - pd.Timedelta(days=7)
    known["converted"] = known["converted"].astype(float).mask(pending)
    then = ab().monitor(cf.CausalData(known), as_of=day, **PLAN)
    pd.testing.assert_frame_equal(then.path(), whole.path().loc[:day])
    assert (then.not_final, whole.not_final) == (pending.sum(), 0)
    assert (then.first_look, then.last_look) == (pd.Timestamp("2027-01-11"), pd.Timestamp(LAST))
    row = then.path().loc[(day, "converted", "offer")]
    part = ab().fit(ds.data.subset(f["entered"] <= day - pd.Timedelta(days=7))).estimate().row("converted", "offer")
    assert (row["estimate"], row["p_value"]) == (part["estimate"], part["p_value"])
    assert row["customers"] == (f["entered"] <= day - pd.Timedelta(days=7)).sum()


def test_findings_follow_the_levels_and_stay():
    kw = {"n": 40_000, "entry_days": 28, "random_state": 3}
    better = ab().monitor(ab_test(lifts={"offer": {"converted": 0.15}}, **kw).data, as_of=LAST, **PLAN).path()
    worse = ab().monitor(ab_test(lifts={"offer": {"converted": -0.15}}, **kw).data, as_of=LAST, **PLAN).path()
    for path, finding, level in ((better, "improved", "level_improved"), (worse, "got worse", "level_worse")):
        crossed = path["p_value"] <= path[level]
        first = int(np.argmax(crossed))
        assert crossed.any() and first < 27
        assert (path["finding"].iloc[:first] == "unclear").all() and (path["finding"].iloc[first:] == finding).all()
    # the interval excludes zero exactly when a level is reached
    outside = (better["ci_low"] > 0) | (better["ci_high"] < 0)
    assert (outside == (better["p_value"] <= better["level_improved"])).all()
    # harm is looked for earlier than good news, and the sides follow what is better
    assert (better["level_worse"] > better["level_improved"]).iloc[:14].all()
    data = ab_test(lifts={"offer": {"converted": 0.15}}, **kw).data
    lower = ab([Metric("converted", better="lower")]).monitor(data, as_of=LAST, **PLAN).path()
    assert lower["finding"].iloc[-1] == "got worse"
    assert ((lower["ci_low"] > 0) == (lower["p_value"] <= lower["level_worse"])).all()


def test_customers_after_the_end_are_not_used():
    ds = ab_test(n=4_000, entry_days=40, random_state=4)
    watch = ab().monitor(ds.data, as_of="2027-06-01", **PLAN)
    assert watch.not_used == (ds.data["entered"] > "2027-01-31").sum() > 0
    assert watch.path()["customers"].iloc[-1] == len(ds) - watch.not_used
    assert watch.path().index[-1][0] == pd.Timestamp(LAST)


def test_days_without_an_analysis():
    f = ab_test(n=2_000, entry_days=28, random_state=5).data.frame
    early = f["entered"] < "2027-01-10"
    f.loc[early, "converted"] = 0
    f = f[~(early & (f["variant"] == "offer") & (f["entered"] > "2027-01-04"))]
    f = f[~((f["entered"] == "2027-01-04") & (f["variant"] == "offer"))]
    watch = ab().monitor(cf.CausalData(f), as_of=LAST, **PLAN)
    assert list(watch.not_possible.index) == list(pd.date_range("2027-01-11", "2027-01-16"))
    assert watch.not_possible.str.contains("fewer than 2 customers").all()
    # nobody converted yet: no error, no level, and nothing spent
    f = ab_test(n=2_000, entry_days=28, random_state=5).data.frame
    f.loc[f["entered"] < "2027-01-10", "converted"] = 0
    path = ab().monitor(cf.CausalData(f), as_of=LAST, **PLAN).path()
    assert path["p_value"].iloc[:6].isna().all() and (path["level_improved"].iloc[:6] == 0).all()
    assert (path["finding"].iloc[:6] == "unclear").all() and (path["level_worse"].iloc[6:] > 0).all()
    # before the first final outcome
    empty = ab().monitor(cf.CausalData(f[f["entered"] < "2027-01-08"]), as_of="2027-01-07", **PLAN)
    assert empty.path().empty and empty.not_final == (f["entered"] < "2027-01-08").sum()


def test_too_little_data_on_the_first_days_is_no_error():
    f = ab_test(n=400, entry_days=28, random_state=0).data.frame
    f = f.assign(**{f"x{j}": np.random.default_rng(j).normal(size=len(f)) for j in range(12)})
    data = cf.CausalData(f, covariates=[f"x{j}" for j in range(12)])
    first = "2027-01-11"
    for adjust in ("lin", "cupac"):
        watch = ab(adjust=adjust, random_state=0).monitor(data, as_of=first, **PLAN)
        assert watch.path().empty or adjust == "cupac"
    assert "too few to adjust" in ab(adjust="lin").monitor(data, as_of=first, **PLAN).not_possible.iloc[0]
    none_yet = cf.CausalData(f.assign(transactions=0, fees=0.0))
    watch = ab([Ratio("fees", "transactions")]).monitor(none_yet, as_of=first, **PLAN)
    assert "is zero for all" in watch.not_possible.iloc[0]


@pytest.mark.parametrize("metric", ["converted", "fees"])
def test_interval_and_finding_agree_with_uneven_groups(metric):
    for seed in range(15):
        ds = ab_test(n=1_000, shares={"control": 0.9, "offer": 0.1}, entry_days=28, random_state=seed)
        path = ab([metric], planned_shares=ds.planned_shares).monitor(ds.data, as_of=LAST, **PLAN).path()
        assert ((path["ci_low"] > 0) == ((path["p_value"] <= path["level_improved"]) & (path["estimate"] > 0))).all()
        assert ((path["ci_high"] < 0) == ((path["p_value"] <= path["level_worse"]) & (path["estimate"] < 0))).all()


def test_several_metrics_and_variants_share_the_budget():
    shares = {"control": 0.4, "a": 0.3, "b": 0.3}
    ds = ab_test(n=6_000, shares=shares, entry_days=28, random_state=6)
    path = ab(["converted", "complained"], planned_shares=shares).monitor(ds.data, as_of=LAST, looks=[LAST], **PLAN)
    assert list(path.path().index.droplevel("look")) == [(m, v) for m in ("converted", "complained") for v in "ab"]
    assert path.path()["level_improved"].to_numpy() == pytest.approx(0.05 / 4)


def test_clusters_enter_on_one_day():
    ds = ab_test(n=6_000, n_branches=80, entry_days=28, random_state=7)
    test = ab(cluster="branch")
    row = test.monitor(ds.data, as_of=LAST, **PLAN).path().iloc[-1]
    ref = test.fit(ds.data).estimate().row("converted", "offer")
    assert (row["estimate"], row["se"]) == (ref["estimate"], ref["se"])
    f = ds.data.frame
    f["entered"] = pd.Timestamp("2027-01-04") + pd.to_timedelta(np.arange(len(f)) % 28, unit="D")
    with pytest.raises(ValueError, match="'branch' clusters entered over several days"):
        test.monitor(cf.CausalData(f), as_of=LAST, **PLAN)
    with pytest.raises(ValueError, match="'branch' clusters entered over several days"):  # the unit, by default
        ab().monitor(cf.CausalData(f, unit="branch"), as_of=LAST, **PLAN)
    # rows after the end are not used, so they do not matter
    f = ds.data.frame
    again = pd.concat([f, f.head(5).assign(entered=pd.Timestamp("2027-02-05"))], ignore_index=True)
    assert test.monitor(cf.CausalData(again), as_of=LAST, **PLAN).not_used == 5


def test_dates_as_text_with_hours_and_with_a_time_zone():
    ds = ab_test(n=2_000, entry_days=28, random_state=8)
    ref = ab().monitor(ds.data, as_of=LAST, **PLAN).path()
    f = ds.data.frame
    late = f["entered"] + pd.Timedelta(hours=23, minutes=30)
    for column in (
        f["entered"].dt.strftime("%Y-%m-%d"),
        f["entered"].dt.date,
        late,
        late.dt.tz_localize("Asia/Bangkok"),
    ):
        path = ab().monitor(cf.CausalData(f.assign(entered=column)), as_of=LAST, **PLAN).path()
        pd.testing.assert_frame_equal(path, ref)


def test_wrong_input_raises():
    ds = ab_test(n=1_000, entry_days=28, random_state=9)
    f = ds.data.frame

    def look(data=ds.data, test=None, **kw):
        return (test or ab()).monitor(data, **{**PLAN, "as_of": LAST, **kw})

    for match, kw in (
        ("planned_shares", {"test": ab(planned_shares=None)}),
        ("the control 'control'", {"test": ab(planned_shares={"a": 0.5, "offer": 0.5})}),
        ("smallest_effect, or none", {"test": ab([Metric("converted", smallest_effect=0.01), Metric("fees")])}),
        ("random_state", {"test": ab(adjust="cupac")}),
        ("random_state", {"test": ab(adjust="cupac", adjust_learner=RandomForestRegressor(5), random_state=0)}),
        ("year-month-day", {"as_of": "12/01/2027"}),
        ("year-month-day", {"data": cf.CausalData(f.assign(entered=f["entered"].dt.strftime("%d/%m/%Y")))}),
        ("outcome_days", {"outcome_days": -1}),
        ("outcome_days", {"outcome_days": 7.5}),
        ("end is before start", {"end": "2027-01-01"}),
        ("start is a date", {"start": 20270104}),
        ("looks are days from 2027-01-11", {"looks": ["2027-01-08"]}),
        ("before the start", {"start": "2027-01-10"}),
        ("numbers, not dates", {"entered": "transactions"}),
        ("3 rows have no date", {"data": cf.CausalData(f.assign(entered=f["entered"].mask(np.arange(len(f)) < 3)))}),
        ("missing values", {"data": cf.CausalData(f.assign(converted=f["converted"].mask(np.arange(len(f)) < 3)))}),
    ):
        with pytest.raises(ValueError, match=match):
            look(**kw)
    with pytest.raises(KeyError):
        look(entered="nothing")
    with pytest.raises(TypeError):
        look(data=f)


# --------------------------------------------------------------------------- guardrails, too small, decisions
SAFE = Metric("complained", better="lower", margin=0.02)


def test_guardrails_at_the_last_look_equal_the_ordinary_test():
    shares = {"control": 0.4, "a": 0.3, "b": 0.3}
    rails = [SAFE, Metric("fees", relative_margin=0.1), Ratio("fees", "transactions", relative_margin=0.05)]
    test = ab(guardrails=rails, planned_shares=shares)
    for seed in range(4):
        ds = ab_test(n=3_000, shares=shares, entry_days=28, lifts={"a": {"complained": 1.0}}, random_state=seed)
        ours = test.monitor(ds.data, as_of=LAST, looks=[LAST], **PLAN).guardrails.loc[pd.Timestamp(LAST)]
        ref = test.fit(ds.data).estimate().guardrails
        pd.testing.assert_frame_equal(ours[["margin", "distance", "finding"]], ref[["margin", "distance", "finding"]])
        assert ours[["ci_low", "ci_high"]].to_numpy() == pytest.approx(ref[["ci_low", "ci_high"]].to_numpy(), rel=1e-6)
        assert ours["level_holds"].to_numpy() == pytest.approx(0.05 / 2)


def test_guardrail_findings_follow_the_margin_with_daily_looks():
    ds = ab_test(n=40_000, entry_days=28, complaint_rate=0.05, lifts={"offer": {"complained": 1.0}}, random_state=0)
    tight, wide = (ab(guardrails=[Metric("complained", better="lower", margin=x)]) for x in (0.01, 0.10))
    for test, finding, level in ((tight, "breached", "level_breached"), (wide, "holds", "level_holds")):
        rail = test.monitor(ds.data, as_of=LAST, **PLAN).guardrails
        crossed = (rail["p_value"] <= rail[level]).to_numpy()
        assert list(rail["finding"]) == ["unclear"] * crossed.argmax() + [finding] * (28 - crossed.argmax())
        outside = (rail["ci_low"] > 0) if finding == "holds" else (rail["ci_high"] < 0)
        assert (outside.to_numpy() == crossed).all()


def decisions(lifts, primary=("converted",), n=40_000, seed=0, shares=None, **kw):
    ds = ab_test(n=n, shares=shares, entry_days=28, lifts=lifts, random_state=seed)
    return ab(primary, planned_shares=ds.planned_shares, **kw).monitor(ds.data, as_of=LAST, **PLAN)


def test_decisions():
    small = Metric("converted", smallest_effect=0.02)
    go = decisions({"offer": {"converted": 0.2}}, guardrails=[SAFE])
    for watch, verdict, words in (
        (go, "go", "converted improved; every guardrail holds"),
        (decisions({"offer": {"converted": -0.2}}), "no go", "converted got worse"),
        (decisions({"offer": {"converted": 0.2, "complained": 3.0}}, guardrails=[SAFE]), "no go", "is breached"),
        (decisions({}, [small]), "too small", "converted improves by less than its smallest_effect"),
    ):
        d = watch.decision().loc["offer"]
        assert (d["decision"], d["verdict"]) == ("stop", verdict) and words in d["reason"]
        assert d["look"] < pd.Timestamp(LAST)
        each = watch.decisions.xs("offer", level="variant")
        assert (each.loc[each.index < d["look"], "decision"] == "continue").all()
        assert (each.loc[each.index < d["look"], "verdict"] == "").all()
    # better, but not by enough
    ds = ab_test(n=200_000, entry_days=28, lifts={"offer": {"converted": 0.1}}, random_state=0)
    d = ab([small]).monitor(ds.data, as_of=LAST, looks=[LAST], **PLAN).decision().loc["offer"]
    assert d["verdict"] == "go" and "below the smallest_effect worth having" in d["reason"]
    # until then: continue; at the end: cannot say
    day = go.decision().loc["offer", "look"] - pd.Timedelta(days=1)
    ds = ab_test(n=40_000, entry_days=28, lifts={"offer": {"converted": 0.2}}, random_state=0)
    before = ab(guardrails=[SAFE]).monitor(ds.data, as_of=day, **PLAN).decision().loc["offer"]
    assert (before["decision"], before["verdict"], before["look"]) == ("continue", "", day)
    end = decisions({}).decision().loc["offer"]
    assert (end["decision"], end["verdict"], end["look"]) == ("stop", "cannot say", pd.Timestamp(LAST))
    none = ab().monitor(ds.data, as_of="2027-01-05", **PLAN)
    assert none.result is None and none.guardrails is None
    assert none.decision().loc["offer", "decision"] == "continue"
    assert "no outcome is final before 2027-01-11" in none.decision().loc["offer", "reason"]


def test_each_variant_has_its_own_decision():
    shares = {"control": 0.4, "a": 0.3, "b": 0.3}
    d = decisions({"a": {"converted": 0.3}, "b": {"converted": -0.3}}, shares=shares).decision()
    assert dict(d["verdict"]) == {"a": "go", "b": "no go"}


def test_wrong_group_sizes_and_groups_that_differed_stop_the_test():
    ds = ab_test(n=20_000, entry_days=28, actual_shares={"control": 0.55, "offer": 0.45}, random_state=0)
    d = ab().monitor(ds.data, as_of=LAST, **PLAN).decision().loc["offer"]
    assert d["verdict"] == "do not use" and "group sizes" in d["reason"]  # though the first look said "no go"
    f = ab_test(n=20_000, entry_days=28, random_state=0).data.frame
    f["pre_transactions"] += f["variant"] == "offer"
    data = cf.CausalData(f, covariates=["pre_transactions"])
    d = ab().monitor(data, as_of=LAST, **PLAN).decision().loc["offer"]
    assert d["verdict"] == "do not use" and "differed before" in d["reason"]


def test_a_split_that_changes_during_the_test_stops_it():
    """5% in the offer at first, 95% later: half on the whole, so that only the shares over time show it."""
    f = ab_test(n=20_000, entry_days=28, drift=1.0, random_state=0).data.frame
    late = f["entered"] >= "2027-01-18"
    offer = np.random.default_rng(0).random(len(f)) < np.where(late, 0.6, 0.4)
    data = cf.CausalData(f.assign(variant=np.where(offer, "offer", "control")))
    watch = ab().monitor(data, as_of=LAST, **PLAN)
    d = watch.decision().loc["offer"]
    assert d["verdict"] == "do not use"
    assert "the shares of the groups changed" in watch.decisions["reason"].iloc[-1]
    assert watch.result.verdict().loc["offer", "verdict"] == "do not use"
    steady = ab().monitor(ab_test(n=20_000, entry_days=28, random_state=0).data, as_of=LAST, **PLAN)
    assert steady.result.diagnostics["split_over_time"].status == "pass"


def test_result_shows_the_latest_look():
    ds = ab_test(n=20_000, entry_days=28, lifts={"offer": {"converted": 0.3}}, random_state=1)
    test = ab(guardrails=[SAFE], secondary=[Ratio("fees", "transactions")], segments=["region"])
    day = pd.Timestamp("2027-01-28")
    watch = test.monitor(ds.data, as_of=day, **PLAN)
    res, now, plain = (
        watch.result,
        watch.path().loc[day],
        test.fit(ds.data.subset(ds.data["entered"] <= day - pd.Timedelta(days=7))).estimate(),
    )
    for c in ("estimate", "ci_low", "ci_high", "finding"):
        assert list(res.estimate[c]) == list(now[c])
    assert set(res.estimate.loc[res.estimate["role"].isin(["secondary", "component"]), "finding"]) == {""}
    assert (res.estimate["ci_low"] < plain.estimate["ci_low"]).all()
    # the lift's interval is wider by as much as the difference's
    ratio = [
        (r["lift"] - r["lift_ci_low"]) / (r["estimate"] - r["ci_low"])
        for r in (res.estimate.iloc[0], plain.estimate.iloc[0])
    ]
    assert ratio[0] == pytest.approx(ratio[1])
    assert list(res.guardrails["ci_low"]) == list(watch.guardrails.loc[day, "ci_low"])
    assert set(res.segments["finding"]) == {""} and (res.segments["ci_low"] < plain.segments["ci_low"]).all()
    assert not any(c.name.startswith("segment_difference") for c in res.diagnostics)
    assert not any("one analysis" in a.name for a in res.assumptions)
    assert res.verdict().loc["offer", "verdict"] == watch.decision().loc["offer", "verdict"] == "go"
    res.to_json()
    assert "converted improved" in report(res).to_markdown()


def test_the_result_gives_the_decision():
    watch = decisions({}, [Metric("converted", smallest_effect=0.02)])
    assert watch.result.verdict().loc["offer", "verdict"] == "too small"
    ds = ab_test(n=20_000, entry_days=28, random_state=1)
    assert ab().monitor(ds.data, as_of="2027-01-20", **PLAN).result.verdict().loc["offer", "verdict"] == "continue"


def test_three_of_twenty_customers_in_a_small_group_is_no_alarm():
    """The chance is 0.7%, but a chi-square test says 0.003%."""
    f = pd.DataFrame({"variant": ["offer"] * 3 + ["control"] * 17, "entered": "2027-01-04", "converted": [0, 1] * 10})
    watch = ab(planned_shares={"control": 0.98, "offer": 0.02}).monitor(cf.CausalData(f), as_of="2027-01-11", **PLAN)
    check = watch.result.diagnostics["group_sizes"]
    assert check.status == "pass" and check.value["p_value"] == pytest.approx(2 * stats.binom(20, 0.02).sf(2))
    assert watch.decision().loc["offer", "verdict"] == ""


@pytest.mark.slow
def test_group_checks_do_not_alarm_on_few_or_uneven_entries():
    """Exact p-values: 28 looks at a 2% group, and one big entry day followed by three customers a day."""
    rng, alarms = np.random.default_rng(0), {"small": 0, "uneven": 0}
    for _ in range(150):
        for case, n_day, share in (("small", [20] * 28, 0.02), ("uneven", [2_000] + [3] * 27, 0.05)):
            day = np.repeat(np.arange(28), n_day)
            f = pd.DataFrame({"variant": np.where(rng.random(len(day)) < share, "offer", "control")})
            f["entered"] = pd.Timestamp("2027-01-04") + pd.to_timedelta(day, unit="D")
            f["converted"] = rng.integers(0, 2, len(f))
            test = ab(planned_shares={"control": 1 - share, "offer": share})
            looks = None if case == "small" else ["2027-01-12", "2027-01-20", "2027-01-28"]
            d = test.monitor(cf.CausalData(f), as_of=LAST, looks=looks, **PLAN).decision()
            alarms[case] += d.loc["offer", "verdict"] == "do not use"
    assert max(alarms.values()) <= 1, alarms


def test_too_small_needs_enough_events():
    """Rates of 0.1% and 0.4%, exactly the smallest effect worth having: one event per group must not show it."""
    test, given_up = ab([Metric("converted", smallest_effect=0.003)]), 0
    rng = np.random.default_rng(0)
    for _ in range(400):
        offer = np.arange(2_000) % 2 == 1
        f = pd.DataFrame({"variant": np.where(offer, "offer", "control"), "entered": "2027-01-04"})
        f["converted"] = (rng.random(2_000) < np.where(offer, 0.004, 0.001)).astype(int)
        watch = test.monitor(cf.CausalData(f), as_of=LAST, looks=[LAST], **PLAN)
        given_up += watch.decision().loc["offer", "verdict"] == "too small"
    assert given_up / 400 < 0.025 + 3 * np.sqrt(0.025 * 0.975 / 400)


def test_smallest_effect_is_for_primary_metrics():
    with pytest.raises(ValueError, match="positive number"):
        Metric("converted", smallest_effect=0.0)
    with pytest.raises(ValueError, match="for primary metrics"):
        ab(secondary=[Metric("fees", smallest_effect=1.0)]).fit(ab_test(n=500).data)


# --------------------------------------------------------------------------- known truth
@pytest.mark.slow
def test_false_findings_stay_at_five_percent():
    """Ten looks, no effect, rates that triple during the test. An ordinary 5% test at every look finds more."""
    looks = pd.date_range("2027-01-04", periods=10, freq="3D")
    plan = {"entered": "entered", "outcome_days": 0, "start": "2027-01-04", "end": "2027-01-31", "as_of": "2027-01-31"}
    found = ordinary = 0
    reps = 800
    for seed in range(reps):
        ds = ab_test(n=4_000, entry_days=28, drift=1.0, random_state=seed)
        path = ab().monitor(ds.data, looks=looks, **plan).path()
        found += path["finding"].iloc[-1] != "unclear"
        ordinary += (path["p_value"] < 0.05).any()
    assert found / reps < 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps)
    assert ordinary / reps > 0.12


@pytest.mark.slow
def test_harm_at_the_margin_and_the_smallest_effect_worth_having():
    """Ten looks at a variant whose harm is exactly the margin, and whose benefit exactly the smallest worth having."""
    looks = pd.date_range("2027-01-04", periods=10, freq="3D")
    plan = {"entered": "entered", "outcome_days": 0, "start": "2027-01-04", "end": "2027-01-31", "as_of": "2027-01-31"}
    test = ab(
        [Metric("converted", smallest_effect=0.02)], guardrails=[Metric("complained", better="lower", margin=0.02)]
    )
    held = too_small = go = 0
    reps = 800
    for seed in range(reps):
        lifts = {"offer": {"converted": 0.2, "complained": 0.4}}
        ds = ab_test(n=4_000, entry_days=28, complaint_rate=0.05, lifts=lifts, random_state=seed)
        watch = test.monitor(ds.data, looks=looks, **plan)
        held += "holds" in set(watch.guardrails["finding"])
        too_small += watch.path()["too_small"].iloc[-1]
        go += watch.decision().loc["offer", "verdict"] == "go"
    most = 0.025 + 3 * np.sqrt(0.025 * 0.975 / reps)
    assert held / reps < most and too_small / reps < most and go <= held
