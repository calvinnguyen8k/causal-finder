"""Findings, guardrails, segments and the verdict of ``ABTest`` (docs/design.md, 10.13.3 to 10.13.5)."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio
from causal_finder.simulate.worlds import ab_test
from causal_finder.validate import adjust

FEE = Ratio("fees", "transactions")
CONVERTED = (Metric("converted"),)
SAFE = Metric("complained", better="lower", margin=0.01)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def run(data, primary=CONVERTED, **kw):
    if isinstance(data, pd.DataFrame):
        data = cf.CausalData(data, covariates=kw.pop("covariates", ()))
    return ABTest("variant", "control", primary, **kw).fit(data).estimate()


def verdict(res, variant="offer"):
    return tuple(res.verdict().loc[variant])


# --------------------------------------------------------------------------- findings
def test_findings_use_holm_for_primary_and_bh_for_secondary():
    ds = ab_test(
        n=60_000,
        shares={"control": 0.4, "a": 0.3, "b": 0.3},
        lifts={"a": {"converted": 0.2, "complained": 0.8}, "b": {"fee": 0.1}},
        random_state=0,
    )
    down = Metric("complained", better="lower")
    res = run(ds.data, [Metric("converted"), down], secondary=[FEE, Metric("transactions")])
    t = res.table()
    for role, method in (("primary", "holm"), ("secondary", "bh")):
        rows = t[t["role"] == role]
        assert rows["p_adjusted"].to_numpy() == pytest.approx(adjust(rows["p_value"].to_numpy(), method))
    assert t.loc[t["role"] == "component", "p_adjusted"].isna().all()
    assert t.loc[("converted", "a"), "finding"] == "improved"
    assert t.loc[("complained", "a"), "finding"] == "got worse"  # higher, but lower is better
    assert t.loc[(FEE.name, "b"), "finding"] == "improved"
    # Bonferroni: the primary intervals at 1 - 5%/4
    wide = run(ds.data, [Metric("converted"), down], level=1 - 0.05 / 4).table()
    primary = t.index[t["role"] == "primary"]
    for side in ("low", "high"):
        assert t.loc[primary, f"ci_adjusted_{side}"].to_numpy(float) == pytest.approx(wide.loc[primary, f"ci_{side}"])


def test_a_holm_finding_beside_a_wider_interval_is_explained():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], 5_000)})
    noise = rng.normal(size=10_000)
    offer = (f["variant"] == "offer").to_numpy()
    noise -= np.where(offer, noise[offer].mean(), noise[~offer].mean())
    f["strong"], f["weak"] = noise + offer, noise + offer * 2.1 * np.sqrt(2 / 5_000)  # p = 0.036
    t = run(f, [Metric("strong"), Metric("weak")]).table()
    weak = t.loc[("weak", "offer")]
    assert weak["finding"] == "improved" and weak["ci_adjusted_low"] < 0
    assert "touches zero" in weak["note"] and t.loc[("strong", "offer"), "note"] == ""


# --------------------------------------------------------------------------- guardrails
def test_guardrail_distance_and_level():
    ds = ab_test(n=20_000, shares={"control": 0.4, "a": 0.3, "b": 0.3}, random_state=0)
    res = run(ds.data, guardrails=[SAFE, Metric("transactions", relative_margin=0.05)])
    t = res.table()
    # absolute: the ordinary interval of the difference, at 2.5% / 2 variants per side, turned to "safe is positive"
    own = run(ds.data, [Metric("complained")], level=0.975).table()
    for v in ("a", "b"):
        g, e = res.guardrails.loc[("complained", v)], own.loc[("complained", v)]
        assert g["level"] == pytest.approx(0.975)
        assert g["distance"] == pytest.approx(0.01 - e["estimate"])
        # the variant's spread is that of a rate at the margin; the control's own is larger
        f = ds.data.frame
        assert f.groupby("variant")["complained"].mean().diff().abs().max() < 0.01
        rate = f.loc[f["variant"] == "control", "complained"].mean() + 0.01
        var = f.loc[f["variant"] == "control", "complained"].var()
        sizes = [(f["variant"] == x).sum() for x in ("control", v)]
        se = np.sqrt(var / sizes[0] + rate * (1 - rate) / (sizes[1] - 1))
        assert (g["distance"] - g["ci_low"]) / se == pytest.approx(2.2414, rel=0.001)
        assert g["ci_high"] - g["distance"] == pytest.approx(g["distance"] - g["ci_low"])
        assert t.loc[("complained", v), "finding"] == g["finding"]
        # relative: the test of variant - 0.95 x control
        a, b = (f.loc[f["variant"] == x, "transactions"] for x in ("control", v))
        g = res.guardrails.loc[("transactions", v)]
        assert g["distance"] == pytest.approx(b.mean() - 0.95 * a.mean())
        se = np.sqrt(b.var() / len(b) + 0.95**2 * a.var() / len(a))
        assert (g["ci_high"] - g["ci_low"]) / 2 / se == pytest.approx(2.2414, rel=0.001)


@pytest.mark.parametrize("better, sign", [("higher", 1), ("lower", -1)])
def test_relative_margin_is_the_same_harm_when_the_control_is_negative(better, sign):
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], 20_000), "converted": rng.integers(0, 2, 40_000)})
    f["profit"] = rng.normal(-10, 1, 40_000) - sign * 0.8 * (f["variant"] == "offer")  # 8% worse
    for margin, finding in ((0.05, "breached"), (0.12, "holds")):
        res = run(f, guardrails=[Metric("profit", better=better, relative_margin=margin)])
        row = res.guardrails.loc[("profit", "offer")]
        assert row["finding"] == finding
        assert row["distance"] == pytest.approx(10 * margin - 0.8, abs=0.05)


@pytest.mark.parametrize("rate, sizes", [(0.03, (900, 100)), (0.05, (100, 900)), (0.01, (900, 100))])
def test_a_rare_event_with_the_same_rate_is_rarely_a_finding(rate, sizes):
    """Promised: 2.5% per direction. The groups' own spread alone fails the first two, equal spread the last."""
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], sizes)})
    test = ABTest("variant", "control", [Metric("event")])
    found = {"improved": 0.0, "got worse": 0.0, "unclear": 0.0}
    likely = [stats.binom.pmf(np.arange(n + 1), n, rate) for n in sizes]
    for i in np.flatnonzero(likely[0] > 1e-4):
        for j in np.flatnonzero(likely[1] > 1e-4):
            f["event"] = np.r_[np.arange(sizes[0]) < i, np.arange(sizes[1]) < j]
            finding = test.fit(cf.CausalData(f, covariates=[])).estimate().table()["finding"].item()
            found[finding] += likely[0][i] * likely[1][j]
    assert found["improved"] <= 0.026 and found["got worse"] <= 0.026


@pytest.mark.slow
def test_amounts_from_few_active_customers_are_rarely_a_finding():
    """No effect, 5% of the customers active, a 95/5 split: each group's own spread alone gives 14% and 20%."""
    rng, reps, n = np.random.default_rng(0), 1_500, 2_000
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], [1_900, 100])})
    test = ABTest("variant", "control", [Metric("fees")], secondary=[FEE])
    found = np.zeros(2)
    for _ in range(reps):
        f["transactions"] = rng.poisson(3, n) * (rng.random(n) < 0.05)
        f["fees"] = np.where(f["transactions"] > 0, rng.gamma(f["transactions"] + 1e-9), 0.0)
        if f["transactions"][1_900:].any():
            t = test.fit(cf.CausalData(f, covariates=[])).estimate().table()
            found += t.loc[["fees", FEE.name], "p_value"].to_numpy() < 0.05
    assert found[0] / reps < 0.03 and found[1] / reps < 0.08


def test_a_guardrail_without_events_holds_only_in_a_large_test():
    """Exactly: a variant at the margin shows no events with a chance of (1 - margin)^n, 2.5% at 3.7 / margin."""
    for n, finding in ((3_000, "unclear"), (8_000, "holds")):  # per group 1,500 and 4,000
        f = ab_test(n=n, random_state=0).data.frame.assign(closed=False)
        for better in ("lower", "higher"):
            res = run(f, guardrails=[Metric("closed", better, margin=0.001)])
            assert res.guardrails["finding"].to_list() == [finding]
        # only zeros can also be an amount, whose spread nobody knows
        for margin in (0.001, 5.0):
            res = run(f.assign(closed=0), guardrails=[Metric("closed", "lower", margin=margin)])
            assert res.guardrails["finding"].to_list() == ["unclear"]


def finding_rates(metric, control, offer, sizes):
    """The exact chance of each guardrail finding: every pair of counts, weighted by its probability."""
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], sizes)})
    f["converted"] = np.arange(len(f)) % 2
    test = ABTest("variant", "control", CONVERTED, guardrails=[metric])
    out = {"holds": 0.0, "breached": 0.0, "unclear": 0.0}
    likely = [stats.binom.pmf(np.arange(n + 1), n, p) for n, p in zip(sizes, (control, offer), strict=True)]
    counts = [np.flatnonzero(p > 1e-4) for p in likely]
    for i in counts[0]:
        for j in counts[1]:
            f["event"] = np.r_[np.arange(sizes[0]) < i, np.arange(sizes[1]) < j]
            finding = test.fit(cf.CausalData(f, covariates=[])).estimate().guardrails["finding"].item()
            out[finding] += likely[0][i] * likely[1][j]
    return out


@pytest.mark.parametrize(
    "metric, control, offer, sizes",
    [
        (Metric("event", "lower", margin=0.002), 0.001, 0.003, (2_000, 2_000)),
        (Metric("event", "lower", margin=0.05), 0.001, 0.051, (900, 100)),
        (Metric("event", "higher", margin=0.002), 0.003, 0.001, (2_000, 2_000)),
        (Metric("event", "higher", margin=0.025), 0.03, 0.005, (200, 1_800)),
        (Metric("event", "higher", relative_margin=0.5), 0.025, 0.0125, (200, 1_800)),
        (Metric("event", "lower", relative_margin=1.0), 0.02, 0.04, (100, 900)),
        (Metric("event", "higher", margin=0.05), 0.08, 0.03, (900, 100)),
    ],
)
def test_a_rare_event_exactly_at_the_margin_is_rarely_decided(metric, control, offer, sizes):
    """With each group's own spread, the first five hold and the last two are breached in 5.1% and 3.2%."""
    rates = finding_rates(metric, control, offer, sizes)
    assert rates["holds"] <= 0.025 and rates["breached"] <= 0.025


@pytest.mark.slow
def test_a_variant_at_the_margin_rarely_passes():
    """Promised: at most 2.5% per test. A plain "no significant harm" would pass it far more often."""
    margin, reps, n = 0.01, 2_000, 2_000
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], n), "converted": rng.integers(0, 2, 2 * n)})
    passed, no_harm_found = 0, 0
    test = ABTest("variant", "control", [Metric("converted")], guardrails=[Metric("left", "lower", margin)])
    for _ in range(reps):
        f["left"] = (rng.random(2 * n) < 0.05 + margin * (f["variant"] == "offer")).astype(float)
        res = test.fit(cf.CausalData(f)).estimate()
        passed += res.guardrails["finding"].iloc[0] == "holds"
        no_harm_found += res.row("left", "offer")["ci_low"] <= 0
    lo, hi = cf.validate.binomial_band(reps, level=0.025, confidence=0.999)
    assert lo <= passed / reps <= hi
    assert no_harm_found / reps > 0.5


# --------------------------------------------------------------------------- segments
def test_segments_find_an_effect_in_one_region_only():
    ds = ab_test(n=60_000, lifts={"offer": {"converted": 0.3}}, only_in="north", random_state=0)
    res = run(ds.data, segments=["region"], adjust="lin", planned_shares=ds.planned_shares)
    s = res.segments.droplevel(["segment", "metric", "variant"])
    truth = ds.truth.by_region["estimate"].xs(("converted", "offer"), level=("metric", "variant"))
    assert ((s["estimate"] - truth).abs() < 4 * s["se"]).all()
    assert s["finding"].to_dict() == {"north": "improved", "south": "unclear"}
    assert res.diagnostics["segment_difference[region, converted, offer]"].status.value == "warn"
    # each segment is the same analysis on that segment's customers
    north = ds.data.subset((ds.data.frame["region"] == "north").to_numpy())
    alone = run(north, adjust="lin").row("converted", "offer")
    assert s.loc["north", "se"] == pytest.approx(alone["se"])
    json.loads(res.to_json())  # stays serialisable


def test_segment_truth_adds_up():
    ds = ab_test(n=100, lifts={"offer": {"converted": 0.3, "transactions": 0.1, "fee": 0.1}}, only_in="south")
    parts, whole = ds.truth.by_region, ds.truth.table
    for m in ("converted", "transactions", "fees"):
        assert parts["estimate"].xs(m, level="metric").mean() == pytest.approx(whole.loc[(m, "offer"), "estimate"])
    assert (parts.loc["north", "estimate"] == 0).all()
    large = ab_test(n=1_000_000, lifts={"offer": {"converted": 0.3, "transactions": 0.1, "fee": 0.1}}, only_in="south")
    t = run(large.data, [Metric("converted"), FEE]).table()
    assert ((t["estimate"] - large.truth.table.loc[t.index, "estimate"]).abs() < 4 * t["se"]).all()
    assert (ab_test(n=100, complaint_rate=0.0).truth.table.loc["complained", "lift"] == 0).all()
    with pytest.raises(ValueError, match="only_in"):
        ab_test(n=100, only_in="west")


@pytest.mark.slow
def test_no_difference_between_segments_is_rarely_reported():
    """Same effect everywhere: Cochran's Q warns in about 5% of tests."""
    reps, warned = 1_000, 0
    test = ABTest("variant", "control", [Metric("transactions")], segments=["region"])
    for seed in range(reps):
        res = test.fit(ab_test(n=1_000, random_state=seed).data).estimate()
        warned += res.diagnostics["segment_difference[region, transactions, offer]"].status.value == "warn"
    lo, hi = cf.validate.binomial_band(reps, level=0.05, confidence=0.999)
    assert lo <= warned / reps <= hi


def test_a_segment_without_events_is_named_in_the_comparison():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"variant": np.tile(["control", "offer"], 3_000), "s": np.repeat(["x", "y", "z"], 2_000)})
    f["event"] = (rng.random(6_000) < 0.25) & (f["variant"] == "offer") & (f["s"] != "z")
    for values, status in ((("x", "y", "z"), "pass"), (("x", "z"), "not_run")):
        check = run(f[f["s"].isin(values)], [Metric("event")], segments=["s"])
        check = check.diagnostics["segment_difference[s, event, offer]"]
        assert check.status.value == status and "not known: z" in check.message


def test_a_clear_effect_in_a_tiny_group_is_found():
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(size=5_000), 1.9, 2.0, 2.1]
    f = pd.DataFrame({"variant": ["control"] * 5_000 + ["offer"] * 3, "y": y})
    row = run(f, [Metric("y")]).row("y", "offer")
    p = [stats.ttest_ind(y[5_000:], y[:5_000], equal_var=equal).pvalue for equal in (False, True)]
    assert row["p_value"] == pytest.approx(max(p), rel=0.01) and row["finding"] == "improved"


def test_segments_that_cannot_be_estimated_are_named():
    f = ab_test(n=4_000, random_state=0).data.frame
    f.loc[f.index[f["variant"] == "control"][:1], "region"] = "island"  # one customer, in the control group
    res = run(f, segments=["region"])
    assert "region = island" in res.diagnostics["segments"].message
    assert set(res.segments.index.get_level_values("value")) == {"north", "south"}


def test_difference_between_segments_is_not_tested_when_branches_span_them():
    ds = ab_test(n=8_000, n_branches=80, random_state=0)
    res = run(ds.data, segments=["region"], cluster="branch")
    assert res.diagnostics["segment_difference[region, converted, offer]"].status.value == "not_run"
    f = ds.data.frame.assign(size=ds.data.frame["branch"] % 2)  # a property of the branch
    res = run(f, segments=["size"], cluster="branch")
    assert res.diagnostics["segment_difference[size, converted, offer]"].status.value == "pass"


@pytest.mark.slow
@pytest.mark.parametrize("per_group, clusters", [(5, None), (10, None), (100, 5)])
def test_small_segments_keep_the_promised_error_rates(per_group, clusters):
    """No effect anywhere: false findings and false differences in at most about 5% of tests."""
    rng, reps, k = np.random.default_rng(0), 400, 4 if clusters else 20
    n = 2 * k * per_group
    f = pd.DataFrame({"variant": np.tile(["control", "offer"], n // 2), "part": np.arange(n) // 2 % k})
    f["branch"] = np.arange(n) % (2 * k * clusters) if clusters else np.arange(n)
    test = ABTest("variant", "control", [Metric("y")], segments=["part"], cluster="branch" if clusters else None)
    found = differs = 0
    for _ in range(reps):
        f["y"] = rng.normal(size=n) + 0.5 * rng.normal(size=n)[f["branch"]]
        res = test.fit(cf.CausalData(f, covariates=[])).estimate()
        found += (res.segments["finding"] != "unclear").any()
        differs += res.diagnostics["segment_difference[part, y, offer]"].status.value == "warn"
    hi = cf.validate.binomial_band(reps, level=0.05, confidence=0.999)[1]
    assert found / reps <= hi and differs / reps <= hi


def test_weak_segments_are_named():
    ds = ab_test(n=5_000, n_branches=50, random_state=0)
    f = ds.data.frame.assign(district=ds.data.frame["branch"] // 13)
    f["only"] = np.where(f["district"] == 3, 0.0, f["pre_transactions"])
    res = run(f, segments=["district"], cluster="branch", covariates=["only"], adjust="lin")
    assert res.diagnostics["clusters"].status.value == "pass"
    weak = res.diagnostics["segments"].value
    assert weak["not_estimated"] == []
    assert weak["not adjusted for only"] == ["district = 3"]
    few = next(where for problem, where in weak.items() if "clusters" in problem)
    assert few == [f"district = {d}" for d in range(4)]


# --------------------------------------------------------------------------- the verdict
def test_verdicts():
    n = 100_000
    better = ab_test(n=n, lifts={"offer": {"converted": 0.2}}, random_state=0)
    harmful = ab_test(n=n, lifts={"offer": {"converted": 0.2, "complained": 1.0}}, random_state=0)
    worse = ab_test(n=n, lifts={"offer": {"converted": -0.2}}, random_state=0)
    nothing = ab_test(n=n, random_state=0)

    v, why = verdict(run(better.data, guardrails=[SAFE]))
    assert v == "go" and "every guardrail holds" in why
    v, why = verdict(run(better.data))
    assert v == "go" and "no guardrails were declared" in why
    v, why = verdict(run(harmful.data, guardrails=[SAFE]))
    assert v == "no go" and "complained is breached" in why
    v, why = verdict(run(worse.data, guardrails=[SAFE]))
    assert v == "no go" and "converted got worse" in why
    v, why = verdict(run(nothing.data, guardrails=[SAFE]))
    assert v == "cannot say" and "no clear effect on converted" in why
    v, why = verdict(run(better.data, guardrails=[Metric("complained", "lower", margin=1e-4)]))
    assert v == "cannot say" and "converted improved" in why and "complained is unclear" in why


def test_one_worse_primary_metric_is_enough_for_no_go():
    ds = ab_test(n=100_000, lifts={"offer": {"converted": 0.2, "transactions": -0.1}}, random_state=0)
    v, why = verdict(run(ds.data, [Metric("converted"), Metric("transactions")]))
    assert v == "no go" and "transactions got worse" in why
    # as a secondary metric it is reported but does not decide
    res = run(ds.data, secondary=[Metric("transactions")])
    assert verdict(res)[0] == "go" and res.row("transactions", "offer")["finding"] == "got worse"


def test_a_broken_test_is_not_used():
    kw = {"lifts": {"offer": {"converted": 0.2}}, "random_state": 0}
    ds = ab_test(n=100_000, actual_shares={"control": 0.52, "offer": 0.48}, **kw)
    v, why = verdict(run(ds.data, planned_shares=ds.planned_shares))
    assert v == "do not use" and "group sizes" in why
    ds = ab_test(n=100_000, **kw)
    assert verdict(run(ds.data, planned_shares=ds.planned_shares))[0] == "go"
    f = ds.data.frame
    offer = f["variant"] == "offer"
    for shift, expected in ((0.05, "go"), (0.5, "do not use")):  # 0.05: no accident, but far too small to matter
        res = run(f.assign(pre_transactions=f["pre_transactions"] + shift * offer), covariates=["pre_transactions"])
        assert res.diagnostics["balance[offer]"].status.value == "warn"
        assert verdict(res)[0] == expected


# --------------------------------------------------------------------------- refusals
def test_guardrails_need_a_margin_and_only_guardrails_have_one():
    for kw in (
        {"margin": 0.0},
        {"margin": -1},
        {"relative_margin": 5},
        {"margin": 0.1, "relative_margin": 0.1},
        {"better": "up"},
    ):
        with pytest.raises(ValueError):
            Metric("converted", **kw)
        with pytest.raises(ValueError):
            Ratio("fees", "transactions", **kw)
    data = ab_test(n=200, random_state=0).data
    with pytest.raises(ValueError, match="needs a margin"):
        run(data, guardrails=[Metric("complained", better="lower")])
    with pytest.raises(ValueError, match="under guardrails"):
        run(data, secondary=[SAFE])


def test_segment_effects_do_not_change_between_calls():
    data = ab_test(n=600, random_state=0).data
    learner = LinearRegression()
    test = ABTest("variant", "control", CONVERTED, segments=["region"], adjust="cupac", adjust_learner=learner)
    test.fit(data)
    assert test.estimate().segments.equals(test.estimate().segments)
    with pytest.raises(ValueError, match="listed twice"):
        run(data, segments=["region", "region"])


def test_unsuitable_segments_are_refused():
    f = ab_test(n=200, random_state=0).data.frame
    f["id"], f["gap"] = range(200), f["region"].where(f["region"] == "north")
    for column, error in (("nope", KeyError), ("converted", ValueError), ("id", ValueError), ("gap", ValueError)):
        with pytest.raises(error, match=column):
            run(f, segments=[column])


@pytest.mark.parametrize("unit", [1.0, 3.0, 1e-9, 1e9])
def test_a_guardrail_without_spread_is_unclear_in_any_unit(unit):
    rng = np.random.default_rng(0)
    orders = rng.poisson(3, 400) + 1.0
    f = pd.DataFrame({"g": np.repeat(["c", "v"], 200), "y": rng.normal(size=400), "fee": 0.1 * unit, "orders": orders})
    f["paid"] = 0.7 * unit * orders
    guardrails = [Metric("fee", relative_margin=0.1), Ratio("paid", "orders", relative_margin=0.1)]
    r = ABTest("g", "c", [Metric("y")], guardrails=guardrails).fit(cf.CausalData(f)).estimate()
    assert set(r.guardrails["finding"]) == {"unclear"}
    assert (r.guardrails["ci_low"] == r.guardrails["ci_high"]).all()


def rare(control, offer, n=1_000, name="event"):
    """``control`` and ``offer`` customers with an event, out of ``n`` each."""
    event = np.r_[np.arange(n) < control, np.arange(n) < offer].astype(float)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], n), name: event})
    return f.assign(converted=np.random.default_rng(0).integers(0, 2, 2 * n))


def test_no_events_in_one_group():
    crashed = Metric("event", better="lower", margin=0.001)
    # clear harm is a breach, although the control had none
    res = run(rare(0, 500, n=10_000), guardrails=[crashed])
    assert res.guardrails["finding"].item() == "breached" and verdict(res)[0] == "no go"
    res = run(rare(0, 2_000, n=2_000), guardrails=[crashed])  # the most extreme harm: no spread in either group
    assert res.guardrails["finding"].item() == "breached" and verdict(res)[0] == "no go"
    assert run(rare(0, 1, n=1_000), guardrails=[crashed]).guardrails["finding"].item() == "unclear"
    # for amounts, no spread says nothing about the error
    amount = run(rare(0, 0, n=10_000).assign(event=0.3), guardrails=[Metric("event", "lower", margin=0.1)])
    assert amount.guardrails["finding"].item() == "unclear"
    # a handful of events against none is no finding (Fisher's exact test: p = 0.12), many are
    for a, b, finding in (
        (0, 4, "unclear"),
        (4, 0, "unclear"),
        (0, 40, "improved"),
        (40, 0, "got worse"),
        (0, 1_000, "improved"),
    ):
        assert run(rare(a, b), [Metric("event")]).table()["finding"].item() == finding


@pytest.mark.parametrize("adjust_by", ["lin", "cupac"])
def test_a_metric_the_covariates_explain_exactly_decides_nothing(adjust_by):
    f = rare(1, 1)
    f["same"] = f["event"]
    kw = {"covariates": ["same"], "adjust": adjust_by, "guardrails": [Metric("event", "lower", margin=0.001)]}
    if adjust_by == "cupac":
        kw["adjust_learner"] = LinearRegression()
    assert run(f, **kw).guardrails["finding"].item() == "unclear"
    del kw["guardrails"]
    assert run(f, [Metric("event")], **kw).table()["finding"].item() == "unclear"


def test_no_events_in_one_group_with_clusters():
    """Branches of 1,000 customers: no events there says far more than one yes/no per branch would."""
    rng = np.random.default_rng(0)
    branch = np.repeat(np.arange(40), 1_000)
    f = pd.DataFrame({"variant": np.where(branch % 2, "offer", "control"), "branch": branch})
    f["converted"] = rng.integers(0, 2, len(f))
    harmful = rng.random(len(f)) < 0.05 * (f["variant"] == "offer")
    few = rng.random(len(f)) < 0.0005 * (f["variant"] == "offer")
    for event, finding in ((harmful, "breached"), (few, "holds")):
        res = run(f.assign(event=event), guardrails=[Metric("event", "lower", margin=0.01)], cluster="branch")
        assert res.guardrails["finding"].item() == finding


def test_one_stray_event_does_not_hide_how_much_branches_differ():
    branch = np.repeat(np.arange(60), 500)
    f = pd.DataFrame({"variant": np.where(branch % 2, "offer", "control"), "branch": branch})
    f["converted"] = np.arange(len(f)) // 2 % 2
    f["event"] = (branch < 4) & (branch % 2 == 0) & (np.arange(len(f)) % 10 < 3)  # two control branches: 30%
    for stray in (0, 1, 5):
        f.loc[f.index[branch % 2 == 1][:: 15_000 // max(stray, 1)][:stray], "event"] = True
        res = run(f, guardrails=[Metric("event", "lower", margin=0.01)], cluster="branch")
        assert res.guardrails["finding"].item() == "unclear"


def test_a_denominator_the_covariates_explain_is_not_called_unchanged():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], 500), "before": rng.poisson(3, 1_000) + 1.0})
    f["orders"] = f["before"] * np.where(f["variant"] == "offer", 1.5, 1.0)
    f["fees"] = f["orders"] * rng.gamma(2, 1, 1_000)
    res = run(f, [Ratio("fees", "orders")], covariates=["before"], adjust="lin")
    check = res.diagnostics["denominator[fees / orders, offer]"]
    assert check.status.value == "warn" and "not known" in check.message


def test_a_segment_column_that_is_also_a_covariate_gives_no_warning():
    ds = ab_test(n=40_000, random_state=0)
    f = ds.data.frame.assign(new=lambda d: (d["region"] == "north").astype(int))
    res = run(f, segments=["region", "new"], covariates=["pre_transactions", "region"], adjust="lin")
    weak = res.diagnostics["segments"].value
    assert weak["not adjusted for region=south"] == ["new = 0", "new = 1"]  # true: there it is constant
    alone = run(f, segments=["region"], covariates=["pre_transactions", "region"], adjust="lin")
    assert not any(c.name == "segments" for c in alone.diagnostics)


def test_an_unknown_error_in_the_variant_is_reported():
    """The covariate explains the metric exactly there, but not in the control."""
    f = rare(300, 300).assign(same=lambda d: np.where(d["variant"] == "offer", d["event"], d["converted"]))
    res = run(f, [Metric("event")], covariates=["same"], adjust="lin")
    assert res.diagnostics["relative_error[event]"].status.value == "warn"


def test_an_unknown_error_of_a_ratio_stays_unknown():
    f = rare(1, 1, n=50, name="fees").assign(orders=1.0)
    f["orders"] += np.random.default_rng(1).integers(0, 3, len(f))
    f["alone"] = 0.0
    f.loc[[0, 50, 51, 52], "alone"] = 1.0  # customer 0: the only one in the control with fees
    t = run(f, [Ratio("fees", "orders")], covariates=["alone"], adjust="lin").table()
    row = t.loc[("fees / orders", "offer")]
    assert row["finding"] == "unclear" and np.isnan(row["p_value"])


def test_balance_needs_one_covariate_that_is_both_clear_and_large():
    rng = np.random.default_rng(3)
    branch = np.repeat(np.arange(40), 500)
    offer = branch % 2 == 1
    f = pd.DataFrame({"variant": np.where(offer, "offer", "control"), "branch": branch})
    f["converted"] = rng.integers(0, 2, len(f))
    level = rng.normal(size=40)
    level += np.where(np.arange(40) % 2 == 1, 0.3 - level[1::2].mean(), -level[::2].mean())
    noise = rng.normal(size=len(f))
    noise -= pd.Series(noise).groupby(branch).transform("mean").to_numpy()
    f["large"], f["clear"] = level[branch], noise + 0.03 * offer + 1e-3 * level[branch]
    res = run(f, cluster="branch", covariates=["large", "clear"])
    balance = res.diagnostics["balance[offer]"]
    assert balance.status.value == "warn" and balance.value["max_abs_smd"] > 0.1
    assert verdict(res)[0] != "do not use"
    res = run(f.assign(clear=f["clear"] + 0.5 * offer), cluster="branch", covariates=["large", "clear"])
    assert verdict(res)[0] == "do not use"


@pytest.mark.slow
def test_a_sound_uneven_test_is_not_thrown_away():
    """Randomised 95/5, with spending that 5% of the customers have as covariate; Welch's test alone: 8%."""
    rng, reps = np.random.default_rng(0), 1_000
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], [1_900, 100])})
    f["converted"] = rng.integers(0, 2, 2_000)
    thrown_away = 0
    for _ in range(reps):
        f["spend"] = rng.gamma(2, 50, 2_000) * (rng.random(2_000) < 0.05)
        thrown_away += verdict(run(f, covariates=["spend"]))[0] == "do not use"
    assert thrown_away / reps <= 0.005


def test_groups_that_never_overlap_are_not_used():
    f = ab_test(n=4_000, lifts={"offer": {"converted": 0.5}}, random_state=0).data.frame
    f["ios"] = (f["variant"] == "offer").astype(int)
    f["system"] = np.where(f["variant"] == "offer", "ios", "android")
    f["start"] = 1.7e9 + 1_200 * f["ios"]
    for c in ("ios", "system", "start"):
        res = run(f, covariates=[c])
        assert res.diagnostics["balance[offer]"].status.value == "warn"
        assert verdict(res)[0] == "do not use"
        json.loads(res.to_json())


def test_a_covariate_that_is_constant_up_to_rounding_does_not_hide_an_imbalance():
    f = ab_test(n=4_000, random_state=0).data.frame
    f["shifted"] = np.random.default_rng(0).normal(size=len(f)) + (f["variant"] == "offer")
    f["same"] = np.where(np.arange(len(f)) % 3, 0.3, 0.1 + 0.2)
    res = run(f, covariates=["shifted", "same"])
    assert verdict(res)[0] == "do not use"
    res = run(f, covariates=["same"])
    assert res.diagnostics["balance[offer]"].status.value == "pass"


def test_standardised_differences_of_constant_and_empty_groups():
    X = np.column_stack([np.repeat([0.1, 0.3], 3), np.full(6, 0.1), np.arange(6)])
    first = np.arange(6) < 3
    smd = cf.validate.standardized_mean_differences(X, ["split", "same", "x"], first, ~first)
    assert smd["split"] == -np.inf and smd["same"] == 0 and smd["x"] == pytest.approx(-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        empty = cf.validate.standardized_mean_differences(X, ["split", "same", "x"], np.zeros(6, bool), first)
    assert empty.isna().all()
    assert cf.validate.balance_check(empty).status.value == "not_run"  # not "balanced"


def test_infinite_covariates_are_refused():
    f = ab_test(n=200, random_state=0).data.frame.astype({"pre_transactions": float})
    f.loc[f.index[0], "pre_transactions"] = np.inf
    with pytest.raises(ValueError, match="pre_transactions"):
        run(f, covariates=["pre_transactions"])


@pytest.mark.parametrize("name", ["primary", "secondary", "guardrails", "segments"])
def test_generators_are_refused(name):
    """The second fit would find them empty, and a guardrail would silently be gone."""
    with pytest.raises(TypeError, match=name):
        run(rare(1, 1), **{name: (m for m in [SAFE])})


def test_a_nearly_constant_ratio_is_no_finding():
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], 1_000), "amount": rng.normal(1e5, 1e4, 2_000)})
    f["fee"] = (0.02 * f["amount"]).round(2)  # 2% for everyone, rounded to cents
    assert run(f, [Ratio("fee", "amount")]).row("fee / amount", "offer")["finding"] == "unclear"


@pytest.mark.parametrize("size", [0.0, 1e9, 1e12])
def test_an_exact_fit_is_no_finding_for_large_values(size):
    rng = np.random.default_rng(1)
    f = pd.DataFrame({"variant": np.repeat(["control", "offer"], 1_000), "before": size + rng.normal(0, 100, 2_000)})
    f["balance"] = f["before"] * 1.0
    res = run(f, [Metric("balance")], covariates=["before"], adjust="lin")
    assert res.row("balance", "offer")["finding"] == "unclear"


def test_the_verdict_says_when_it_rests_on_few_events():
    v, why = verdict(run(rare(2, 20), [Metric("event")]))
    assert v == "go" and "event rests on few events" in why


def test_the_verdict_says_when_a_ratio_moved_through_its_denominator():
    ds = ab_test(n=40_000, lifts={"offer": {"transactions": -0.3, "fee": 0.3}}, random_state=0)
    v, why = verdict(run(ds.data, [FEE]))
    assert v == "go" and "denominator" in why
    f = ds.data.frame.assign(active=1.0)
    v, why = verdict(run(f, [Ratio("fees", "active", better="lower")]))
    assert "denominator" not in why


def test_the_verdict_names_a_guardrail_that_is_hard_to_judge():
    ds = ab_test(n=40_000, lifts={"offer": {"converted": 0.3, "transactions": 0.3}}, random_state=0)
    v, why = verdict(run(ds.data, guardrails=[Ratio("fees", "transactions", relative_margin=0.1)]))
    assert v == "go" and "through its denominator" in why
    f = ds.data.frame.assign(refund=0.0)
    f.loc[f.index[:40], "refund"] = 5.0
    v, why = verdict(run(f, guardrails=[Metric("refund", "lower", margin=1.0)]))
    assert v == "go" and "refund rests on few" in why


def test_the_verdict_says_when_there_are_few_clusters():
    f = pd.DataFrame({"branch": np.repeat(np.arange(6), 1_000)})
    f["variant"] = np.where(f["branch"] % 2, "offer", "control")
    f["converted"] = np.random.default_rng(0).random(len(f)) < np.where(f["branch"] % 2, 0.5, 0.3)
    v, why = verdict(run(f, cluster="branch"))
    assert v == "go" and "few clusters" in why


def test_group_names_of_mixed_types():
    f = ab_test(n=4_000, shares={"control": 0.4, "a": 0.3, "b": 0.3}, random_state=0).data.frame
    f["variant"] = pd.Series([{"control": 0, "a": 1, "b": 2.5}[x] for x in f["variant"]], index=f.index, dtype=object)
    res = ABTest("variant", 0, CONVERTED).fit(cf.CausalData(f, covariates=["pre_transactions"])).estimate()
    assert len(res.verdict()) == 2
    json.loads(res.to_json())


def test_dates_as_group_names():
    f = ab_test(n=4_000, random_state=0).data.frame
    f["launch"] = np.where(f["variant"] == "offer", pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-01"))
    f["launch"] = pd.to_datetime(f["launch"])
    data = cf.CausalData(f, covariates=["pre_transactions"])
    res = ABTest("launch", pd.Timestamp("2026-01-01"), CONVERTED, guardrails=[SAFE]).fit(data).estimate()
    assert res.verdict().index[0] == pd.Timestamp("2026-01-02")
    json.loads(res.to_json())


def test_the_saved_record_holds_the_decision():
    ds = ab_test(n=4_000, random_state=0)
    res = run(ds.data, guardrails=[SAFE], segments=["region"])
    saved = json.loads(res.to_json())
    assert "cannot say" in str(saved["verdict"])
    assert "distance" in saved["guardrails"] and "rows" in saved["groups"]
    assert len(saved["segments"]["estimate"]) == 2
