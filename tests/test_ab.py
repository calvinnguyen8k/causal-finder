"""General A/B tests (docs/design.md, Section 10.13): means, ratios, adjustment, clusters and checks.

Known truth from ``simulate.worlds.ab_test``. References: with one variant the effect on a mean is
``CampaignEstimator``'s ITT; statsmodels for HC2, Lin and clustered errors; tea-tasting for ratios.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import causal_finder as cf
from causal_finder.experiments import ABTest, CampaignEstimator, Metric, Ratio
from causal_finder.simulate.worlds import ab_test

FEE = Ratio("fees", "transactions")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def run(data, primary=None, **kw):
    primary = [Metric("converted")] if primary is None else primary
    if isinstance(data, pd.DataFrame):
        data = cf.CausalData(data, covariates=kw.pop("covariates", ()))
    return ABTest("variant", kw.pop("control", "control"), primary, **kw).fit(data).estimate()


# --------------------------------------------------------------------------- the simulated world
def test_world_truth_matches_a_large_sample():
    lifts = {"a": {"converted": 0.2, "complained": -0.5, "transactions": 0.1, "fee": -0.05}, "b": {}}
    for branches in (None, 20_000):
        ds = ab_test(
            n=1_000_000, shares={"control": 0.4, "a": 0.4, "b": 0.2}, lifts=lifts, n_branches=branches, random_state=0
        )
        cluster = "branch" if branches else None
        t = run(ds.data, [Metric("converted"), Metric("complained"), FEE], cluster=cluster).table()
        truth = ds.truth.table.loc[t.index]
        assert ((t["estimate"] - truth["estimate"]).abs() < 4 * t["se"]).all()
        assert t["control_value"].to_numpy() == pytest.approx(truth["control_value"].to_numpy(), rel=0.03)
        assert ds.data.frame["variant"].value_counts(normalize=True)["a"] == pytest.approx(0.4, abs=0.01)
        assert ds.truth["fees", "b"] == 0


def test_world_rejects_impossible_settings():
    for kw in (
        {"lifts": {"control": {"converted": 0.1}}},
        {"lifts": {"offer": {"visits": 0.1}}},
        {"lifts": {"offer": {"converted": 0.5}}, "base_rate": 0.4},
        {"actual_shares": {"control": 1.0}},
    ):
        with pytest.raises(ValueError):
            ab_test(n=100, **kw)


# --------------------------------------------------------------------------- agreement with what exists
@pytest.mark.parametrize("adjust", [None, "lin", "cupac"])
def test_one_variant_equals_campaign_estimator(adjust):
    ds = ab_test(n=5_000, lifts={"offer": {"transactions": 0.1}}, random_state=1)
    f = ds.data.frame.assign(arm="all")
    data = cf.CausalData(f, outcome="transactions", covariates=["pre_transactions"])
    row = run(data, [Metric("transactions")], adjust=adjust, random_state=0).row("transactions", "offer")
    design = cf.FactorialCampaign(selection="arm", assigned="variant", holdout="control", campaign="offer")
    ref = CampaignEstimator(design, estimands=("itt",), adjust=adjust, random_state=0).fit(data).estimate()
    ref = ref.row("campaign effect (all), ITT")
    assert row["estimate"] == pytest.approx(ref["estimate"], abs=1e-12)
    assert row["se"] == pytest.approx(ref["se"], abs=1e-12)


def test_transaction_rows_equal_customer_rows():
    """One row per transaction with ``cluster="customer"`` gives the customer-level ratio, and almost its error."""
    rng = np.random.default_rng(2)
    n = 2_000
    variant = np.where(rng.random(n) < 0.5, "offer", "control")
    count = 1 + rng.poisson(2, n)
    customer = np.repeat(np.arange(n), count)
    orders = pd.DataFrame({"customer": customer, "variant": variant[customer], "one": 1.0})
    orders["fee"] = rng.gamma(2, 3, len(orders)) * np.exp(0.5 * rng.normal(size=n))[customer]
    per_customer = orders.groupby("customer").agg(variant=("variant", "first"), fee=("fee", "sum"), one=("one", "sum"))
    a = run(orders, [Metric("fee")], cluster="customer").row("fee", "offer")
    b = run(per_customer.reset_index(), [Ratio("fee", "one")]).row("fee / one", "offer")
    assert a["estimate"] == pytest.approx(b["estimate"], rel=1e-12)
    assert a["se"] == pytest.approx(b["se"], rel=1e-3)  # corrected for customers of unequal weight
    # naming the customer as the data's unit is enough
    c = run(cf.CausalData(orders, unit="customer"), [Metric("fee")]).row("fee", "offer")
    assert c.equals(a)


@pytest.mark.reference
def test_means_match_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    ds = ab_test(n=3_000, shares={"control": 0.5, "a": 0.3, "b": 0.2}, random_state=3)
    f = ds.data.frame
    d = np.column_stack([f["variant"] == g for g in ("a", "b")]).astype(float)
    x = (f["pre_transactions"] - f["pre_transactions"].mean()).to_numpy()[:, None]
    for adjust, X in ((None, d), ("lin", np.column_stack([d, x, d * x]))):
        ref = sm.OLS(f["fees"].to_numpy(), sm.add_constant(X)).fit(cov_type="HC2")
        res = run(ds.data, [Metric("fees")], adjust=adjust)
        for j, g in enumerate(("a", "b"), start=1):
            row = res.row("fees", g)
            assert row["estimate"] == pytest.approx(ref.params[j], rel=1e-8)
            assert row["se"] == pytest.approx(ref.bse[j], rel=1e-8)
            if adjust is None:  # the more careful of Welch's and Student's t test
                fees = [f.loc[f["variant"] == v, "fees"] for v in (g, "control")]
                p = [stats.ttest_ind(*fees, equal_var=equal).pvalue for equal in (False, True)]
                assert row["p_value"] == pytest.approx(max(p), rel=1e-3)


@pytest.mark.reference
def test_ratio_matches_tea_tasting():
    tt = pytest.importorskip("tea_tasting")
    f = ab_test(n=5_000, lifts={"offer": {"fee": 0.1}}, random_state=4).data.frame
    f["variant"] = (f["variant"] == "offer").astype(int)
    metric = tt.RatioOfMeans("fees", "transactions", use_t=True, equal_var=False)
    ref = tt.Experiment(m=metric).analyze(f[["variant", "fees", "transactions"]])["m"]
    row = run(f, [FEE], control=0).row(FEE.name, 1)
    assert row["estimate"] == pytest.approx(ref.effect_size, rel=1e-8)
    assert row["ci_low"] == pytest.approx(ref.effect_size_ci_lower, rel=1e-8)
    assert row["ci_high"] == pytest.approx(ref.effect_size_ci_upper, rel=1e-8)
    assert row["lift"] == pytest.approx(ref.rel_effect_size, rel=1e-8)


@pytest.mark.parametrize("adjust", [None, "lin"])
def test_ratio_and_lift_errors_match_a_bootstrap(adjust):
    f = ab_test(n=4_000, lifts={"offer": {"fee": 0.2, "transactions": 0.2}}, random_state=5).data.frame
    test = ABTest("variant", "control", [FEE], adjust=adjust)

    def fit(frame):
        return test.fit(cf.CausalData(frame, covariates=["pre_transactions"])).estimate().row(FEE.name, "offer")

    row = fit(f)
    rng = np.random.default_rng(0)
    draws = pd.DataFrame([fit(f.iloc[rng.integers(0, len(f), len(f))].reset_index(drop=True)) for _ in range(400)])
    lift_se = (row["lift_ci_high"] - row["lift_ci_low"]) / (2 * 1.959964)
    assert row["se"] == pytest.approx(draws["estimate"].std(), rel=0.12)
    assert lift_se == pytest.approx(draws["lift"].std(), rel=0.12)


# --------------------------------------------------------------------------- the table
def test_table_lists_metrics_variants_and_ratio_parts():
    ds = ab_test(n=4_000, shares={"control": 0.5, "a": 0.25, "b": 0.25}, random_state=6)
    res = run(ds.data, [Metric("converted")], secondary=[FEE, Metric("fees")], planned_shares=ds.planned_shares)
    t = res.table()
    assert t["role"].to_dict() == {
        (m, v): role
        for m, role in (
            ("converted", "primary"),
            ("fees / transactions", "secondary"),
            ("fees", "secondary"),  # listed by the user, so not repeated as a component
            ("transactions", "component"),
        )
        for v in ("a", "b")
    }
    r = res.row("fees / transactions", "a")
    parts = {m: res.row(m, "a") for m in ("fees", "transactions")}
    assert r["variant_value"] == pytest.approx(parts["fees"]["variant_value"] / parts["transactions"]["variant_value"])
    assert r["lift"] == pytest.approx(r["variant_value"] / r["control_value"] - 1)
    assert res.groups["rows"].sum() == 4_000
    assert res.groups.index[0] == "control"
    json.loads(res.to_json())
    assert "random assignment" in res.summary()


def test_cupac_never_sees_the_group():
    ds = ab_test(n=2_000, random_state=7)
    f = ds.data.frame
    test = ABTest("variant", "control", [Metric("fees")], adjust="cupac", random_state=0)
    one = test.fit(ds.data)._adjusters(ds.data)
    f["variant"] = np.random.default_rng(0).permutation(f["variant"])
    shuffled = cf.CausalData(f, covariates=["pre_transactions"])
    two = test.fit(shuffled)._adjusters(shuffled)
    assert np.array_equal(one[0], two[0])


# --------------------------------------------------------------------------- checks
def status(res, name):
    return res.diagnostics[name].status.value


def test_checks_pass_on_a_sound_test_and_warn_on_a_broken_one():
    ok = ab_test(n=20_000, random_state=8)
    res = run(ok.data, [Metric("converted"), FEE], planned_shares=ok.planned_shares, adjust="lin")
    assert not res.diagnostics.warnings()
    assert status(run(ok.data), "group_sizes") == "not_run"

    bad = ab_test(
        n=20_000, lifts={"offer": {"transactions": 0.2}}, actual_shares={"control": 0.53, "offer": 0.47}, random_state=8
    )
    res = run(bad.data, [FEE], planned_shares=bad.planned_shares)
    assert status(res, "group_sizes") == "warn"
    assert status(res, "denominator[fees / transactions, offer]") == "warn"

    # a "covariate" measured after the start of the test
    f = bad.data.frame.assign(late=bad.data.frame["transactions"])
    res = run(f, covariates=["late"])
    assert status(res, "balance[offer]") == "warn"
    assert res.diagnostics["balance[offer]"].value["p_value"] < 0.001


def test_rare_metrics_and_few_clusters_warn():
    rare = ab_test(n=2_000, complaint_rate=0.01, random_state=9)
    assert status(run(rare.data, [Metric("complained")]), "relative_error[complained]") == "warn"
    few = ab_test(n=5_000, n_branches=20, random_state=9)
    res = run(few.data, cluster="branch", planned_shares=few.planned_shares)
    assert status(res, "clusters") == "warn"
    assert res.groups["clusters"].to_list() == [10, 10]
    # group sizes are compared in clusters, the randomised unit
    assert res.diagnostics["group_sizes"].value["p_value"] == 1
    # many clusters in total do not make up for a small group
    lopsided = ab_test(n=5_000, shares={"control": 0.94, "offer": 0.06}, n_branches=50, random_state=9)
    assert status(run(lopsided.data, cluster="branch"), "clusters") == "warn"


def test_balance_is_judged_by_chance_not_by_size():
    f = ab_test(n=100_000, random_state=13).data.frame
    x = np.random.default_rng(0).normal(size=len(f))
    small = run(f.assign(x=x + 0.05 * (f["variant"] == "offer")), covariates=["x"])  # small but not chance
    assert status(small, "balance[offer]") == "warn"
    warned = 0
    for seed in range(100):  # sound small tests, where a difference above 0.1 is common
        warned += status(run(ab_test(n=300, random_state=seed).data), "balance[offer]") == "warn"
    assert warned <= 1


def test_many_noise_covariates_warn():
    f = ab_test(n=200, random_state=10).data.frame
    noise = [f"x{j}" for j in range(40)]
    f[noise] = np.random.default_rng(0).normal(size=(200, 40))
    res = run(f, [Metric("fees")], covariates=noise, adjust="lin")
    assert status(res, "variance_reduction[fees]") == "warn"


# --------------------------------------------------------------------------- awkward covariates and metrics
@pytest.mark.parametrize("adjust", ["lin", "cupac"])
def test_adjustment_does_not_depend_on_units(adjust):
    """Balances in a currency with large numbers must not change a rate's effect."""
    f = ab_test(n=3_000, lifts={"offer": {"converted": 0.3}}, random_state=14).data.frame
    f["balance"] = f["pre_transactions"] + 3.0
    metrics = [Metric("converted"), Metric("fees")]
    small = run(f, metrics, covariates=["balance"], adjust=adjust, random_state=0).table()
    f["balance"] *= 1e9
    large = run(f, metrics, covariates=["balance"], adjust=adjust, random_state=0).table()
    f["fees"] *= 1e9
    amount = run(f, metrics, covariates=["balance"], adjust=adjust, random_state=0).table()
    for t, scale in ((large, 1), (amount, 1e9)):
        assert t.loc["fees", ["estimate", "se"]].to_numpy() / scale == pytest.approx(
            small.loc["fees", ["estimate", "se"]].to_numpy(), rel=1e-6
        )
        assert t.loc["converted", "estimate"].iloc[0] == pytest.approx(small.loc["converted", "estimate"].iloc[0])


def test_covariates_a_group_cannot_use_are_left_out():
    f = ab_test(n=2_000, random_state=15).data.frame
    offer = f["variant"] == "offer"
    f["only_control"] = np.where(offer, 0, np.arange(len(f)) % 3 == 0).astype(int)
    f["copy"] = 2 * f["pre_transactions"] + 1
    plain = run(f, [Metric("fees")], covariates=["pre_transactions"], adjust="lin")
    res = run(f, [Metric("fees")], covariates=["pre_transactions", "only_control", "copy"], adjust="lin")
    assert res.row("fees", "offer")["estimate"] == pytest.approx(plain.row("fees", "offer")["estimate"])
    dropped = res.diagnostics["adjustment"].value
    assert status(res, "adjustment") == "warn"
    assert len(dropped) == 2 and "only_control" in dropped
    with pytest.raises(ValueError, match="too few to adjust"):
        run(f.iloc[:12].assign(**{f"x{j}": np.random.default_rng(j).normal(size=12) for j in range(8)}),
            covariates=[f"x{j}" for j in range(8)], adjust="lin")  # fmt: skip


def test_one_customer_with_a_rare_value_keeps_the_error_finite():
    f = ab_test(n=2_000, random_state=16).data.frame
    f["flag"] = 0
    for g in ("control", "offer"):  # one customer in each group, who gets a coefficient to themselves
        f.loc[f.index[f["variant"] == g][0], "flag"] = 1
    row = run(f, [Metric("fees")], covariates=["flag"], adjust="lin").row("fees", "offer")
    assert row["se"] == pytest.approx(run(f, [Metric("fees")]).row("fees", "offer")["se"], rel=0.05)


def test_lift_keeps_its_sign_when_the_control_is_negative():
    f = ab_test(n=2_000, random_state=17).data.frame
    f["profit"] = f["transactions"] - 10.0 + 2 * (f["variant"] == "offer")
    row = run(f, [Metric("profit")]).row("profit", "offer")
    assert row["estimate"] > 0 and row["lift_ci_low"] > 0
    assert row["lift"] == pytest.approx(row["estimate"] / -row["control_value"])


# --------------------------------------------------------------------------- refusals
def test_missing_metric_values_are_refused_with_counts():
    f = ab_test(n=1_000, random_state=11).data.frame
    f["fees"] = f["fees"].where(f["transactions"] > 0)
    n = f["fees"].isna().groupby(f["variant"]).sum()
    with pytest.raises(ValueError, match=f"control: {n['control']}, offer: {n['offer']}"):
        run(f, [FEE])


def test_bad_configurations_are_refused():
    f = ab_test(n=1_000, n_branches=50, random_state=12).data.frame
    f["who"] = np.arange(len(f)) % 100
    cases = [
        (ValueError, "primary", {"primary": []}),
        (TypeError, "Metric", {"primary": ["converted"]}),
        (ValueError, "twice", {"secondary": [Metric("converted")]}),
        (KeyError, "nothing", {"primary": [Metric("nothing")]}),
        (ValueError, "not a value", {"control": "none"}),
        (ValueError, "each of the groups", {"planned_shares": {"control": 1.0}}),
        (ValueError, "add up to 1", {"planned_shares": {"control": 0.5, "offer": 0.6}}),
        (ValueError, "several groups", {"cluster": "who"}),
        (ValueError, "adjust", {"adjust": "cuped"}),
        (ValueError, "both a metric and a covariate", {"covariates": ["converted"]}),
    ]
    for error, match, kw in cases:
        with pytest.raises(error, match=match):
            run(f, **kw)
    with pytest.raises(ValueError, match="negative"):
        run(f.assign(fees=-1.0), [Ratio("transactions", "fees")])
    with pytest.raises(ValueError, match="zero for all"):
        run(f.assign(fees=f["fees"].where(f["variant"] == "offer", 0.0)), [Ratio("transactions", "fees")])
    with pytest.raises(ValueError, match="fewer than 2"):
        run(f[(f["variant"] == "control") | (f["branch"] == f["branch"][f["variant"] == "offer"].iloc[0])],
            cluster="branch")  # fmt: skip


# --------------------------------------------------------------------------- coverage
@pytest.mark.slow
@pytest.mark.parametrize("adjust, branches", [(None, None), ("lin", None), ("cupac", None), (None, 100), ("lin", 100)])
def test_intervals_cover(adjust, branches):
    """95% intervals of means, ratios and lifts, with effects on every metric. Marks are set in part 4."""
    from sklearn.linear_model import LinearRegression

    lifts = {"offer": {"converted": 0.1, "transactions": 0.1, "fee": 0.05}}
    reps, hits, bias = 400, [], []
    for seed in range(reps):
        ds = ab_test(n=4_000, lifts=lifts, n_branches=branches, random_state=seed)
        res = run(
            ds.data,
            [Metric("converted"), FEE],
            adjust=adjust,
            adjust_learner=LinearRegression(),
            cluster="branch" if branches else None,
            random_state=0,
        )
        t = res.table()
        truth = ds.truth.table.loc[t.index]
        hits.append(
            pd.concat(
                {
                    "difference": t["ci_low"].le(truth["estimate"]) & t["ci_high"].ge(truth["estimate"]),
                    "lift": t["lift_ci_low"].le(truth["lift"]) & t["lift_ci_high"].ge(truth["lift"]),
                }
            )
        )
        bias.append((t["estimate"] - truth["estimate"]) / t["se"])
    cover = pd.concat(hits, axis=1).mean(axis=1)
    lo, hi = cf.validate.binomial_band(reps, confidence=0.999)
    assert cover.between(lo, hi).all(), cover
    assert (pd.concat(bias, axis=1).mean(axis=1).abs() < 4 / np.sqrt(reps)).all()


@pytest.mark.slow
@pytest.mark.parametrize("branches, n_cov", [(60, 0), (60, 5), (40, 10)])
def test_branch_level_covariates_do_not_narrow_intervals(branches, n_cov):
    """Useless covariates that vary only between branches: each one costs a cluster.

    With 3,000 tests per case, coverage was 95.0%, 94.8% and 94.1%.
    """
    reps, hits = 400, 0
    names = [f"x{j}" for j in range(n_cov)]
    for seed in range(reps):
        f = ab_test(n=20 * branches, n_branches=branches, random_state=seed).data.frame
        x = np.random.default_rng([seed, 1]).normal(size=(branches, n_cov))
        f[names] = x[f["branch"]]
        t = run(f, [Metric("transactions")], covariates=names, cluster="branch", adjust="lin" if names else None)
        row = t.row("transactions", "offer")
        hits += row["ci_low"] <= 0 <= row["ci_high"]
    assert hits / reps >= cf.validate.binomial_band(reps, confidence=0.999)[0]
