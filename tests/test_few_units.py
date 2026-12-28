"""Intervals and checks of the campaign and instrument methods with few customers or few clusters in a group."""

import pickle
import warnings
from functools import partial
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.dummy import DummyClassifier

import causal_finder as cf
from causal_finder.core.campaign import FactorialCampaign
from causal_finder.estimation import AIPW, IPW, TwoStageLS, Wald
from causal_finder.estimation.iv import _side_scale, anderson_rubin, cluster_factors
from causal_finder.experiments import ABTest, CampaignEstimator, CampaignPlan, Metric, Ratio, power, report

DESIGN = FactorialCampaign("arm", "z", contacted="d", holdout=0, campaign=1, planned_holdout_share=0.5)


def customers(g, holdouts, campaign=400):
    """Contact adds 0.5; 90% of the campaign group and 10% of the holdouts are contacted."""
    z = np.tile(np.r_[np.zeros(holdouts, int), np.ones(campaign, int)], 2)
    n = len(z)
    d = np.where(z == 1, g.random(n) < 0.9, g.random(n) < 0.1).astype(int)
    f = pd.DataFrame({"arm": np.repeat(["a", "b"], n // 2), "z": z, "d": d, "y": g.normal(size=n) + 0.5 * d})
    return f.assign(x=g.normal(size=n))


def branches(g, per_group, size=20):
    """Whole branches are holdouts or not, and customers of a branch are alike."""
    G = 4 * per_group
    f = pd.DataFrame({"branch": np.repeat(np.arange(G), size)})
    f["arm"], f["z"] = np.where(f["branch"] < G // 2, "a", "b"), f["branch"] % 2
    shared, n = 0.5 * g.normal(size=G)[f["branch"]], len(f)
    f["d"] = np.where(f["z"] == 1, g.random(n) < 0.9, g.random(n) < 0.1).astype(int)
    return f.assign(y=shared + g.normal(size=n) + 0.5 * f["d"], x=shared + g.normal(size=n))


def fit(f, **options):
    data = cf.CausalData(f, outcome="y", covariates=["x"])
    return CampaignEstimator(DESIGN, **options).fit(data).estimate()


TRUTH = {
    "campaign effect (a), ITT": 0.4,
    "campaign effect (a), CACE": 0.5,
    "model effect (b - a), ITT": 0.0,
    "model effect (b - a), CACE": 0.0,
    "selection difference (b - a), holdouts": 0.0,
    "campaign groups (b - a)": 0.0,
}


def coverage(make, reps, **options):
    hits, unbalanced = dict.fromkeys(TRUTH, 0), 0
    for s in range(reps):
        res = fit(make(np.random.default_rng(s)), **options)
        for q, truth in TRUTH.items():
            hits[q] += res.row(q)["ci_low"] <= truth <= res.row(q)["ci_high"]
        unbalanced += res.diagnostics["holdout_balance[a]"].value["p_value"] < 0.05
    return pd.Series(hits) / reps, unbalanced / reps


@pytest.mark.parametrize("holdouts", [1, 2, 5])
def test_intervals_with_few_holdouts(holdouts):
    reps = 60
    cover, unbalanced = coverage(lambda g: customers(g, holdouts), reps)
    if holdouts == 1:  # one customer per arm says nothing about how much holdouts differ
        cover = cover.drop("selection difference (b - a), holdouts")
    assert cover.min() >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # was 0.08 (CACE, 1 holdout) and 0.71 (ITT, 2)
    assert unbalanced <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps)


@pytest.mark.parametrize("per_group", [5, 12])
def test_every_row_and_check_respects_clusters(per_group):
    cover, unbalanced = coverage(lambda g: branches(g, per_group), 150, cluster="branch")
    assert cover.min() >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / 150)  # the descriptive rows had 0.63
    assert unbalanced <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 150)  # was 0.37


def test_cace_error_is_the_delta_method_of_the_ratio():
    f = customers(np.random.default_rng(0), 6, 30)
    f = f[f["arm"] == "a"]
    row = fit(f, estimands=("itt", "cace"), weak_f=0.0).row("campaign effect (a), CACE")
    h, c = f[f["z"] == 0], f[f["z"] == 1]
    ratio = (c["y"].mean() - h["y"].mean()) / (c["d"].mean() - h["d"].mean())
    rest = [(g["y"] - ratio * g["d"]).var(ddof=1) / len(g) for g in (h, c)]
    assert row["estimate"] == pytest.approx(ratio, rel=1e-12)
    assert row["se"] == pytest.approx(np.sqrt(sum(rest)) / (c["d"].mean() - h["d"].mean()), rel=1e-10)
    assert row["ci_high"] - row["estimate"] == pytest.approx(stats.t.ppf(0.975, 5) * row["se"], rel=1e-10)


def test_only_the_arms_a_row_compares_widen_it():
    g = np.random.default_rng(1)
    f = customers(g, 200)
    small = f[(f["arm"] == "a") | (f["z"] == 1) | (f.groupby(["arm", "z"]).cumcount() < 4)]
    t = fit(small).table()
    widths = (t["ci_high"] - t["estimate"]) / t["se"]
    assert widths["campaign effect (a), ITT"] == pytest.approx(stats.t.ppf(0.975, 199))
    for q in ("campaign effect (b), ITT", "model effect (b - a), ITT"):
        assert widths[q] == pytest.approx(stats.t.ppf(0.975, 3))


def test_the_sample_ratio_respects_clusters():
    f = branches(np.random.default_rng(2), 10)
    size = np.where(np.arange(40) % 4 < 2, 20, 2)  # some branches are smaller
    size[[0, 4, 8]] = 2  # and by chance more of the holdouts'
    f = f[f.groupby("branch").cumcount() < size[f["branch"]]]
    plain, clustered = fit(f), fit(f, cluster="branch")
    assert plain.diagnostics["sample_ratio[a]"].status == "warn"
    assert clustered.diagnostics["sample_ratio[a]"].status == "pass"
    f.loc[f.index[f["branch"] == 1][0], "z"] = 0  # one customer on the wrong side does not undo the clusters
    assert fit(f, cluster="branch").diagnostics["sample_ratio[a]"].status == "pass"
    lost = branches(np.random.default_rng(2), 100)  # most customers of the holdout branches are missing
    lost = lost[(lost["z"] == 1) | (lost.groupby("branch").cumcount() < 8)]
    assert fit(lost, cluster="branch").diagnostics["sample_ratio[a]"].status == "warn"
    # 20 large branches of 200 hold exactly the planned fifth of the customers
    size = np.r_[np.full(20, 225), np.full(180, 100)]
    f = pd.DataFrame({"branch": np.repeat(np.arange(200), size), "arm": "a"})
    f["z"] = (f["branch"] >= 20).astype(int)
    f["y"] = np.random.default_rng(3).normal(size=len(f))
    data = cf.CausalData(f, outcome="y")

    def ratio(share):
        design = FactorialCampaign("arm", "z", holdout=0, campaign=1, planned_holdout_share=share)
        res = CampaignEstimator(design, estimands=("itt",), cluster="branch").fit(data).estimate()
        return res.diagnostics["sample_ratio[a]"].status

    assert ratio(0.2) == "pass"
    assert ratio(0.1) == "warn"  # the right number of branches, but that they are all large is no chance
    assert ratio(0.5) == "warn"


def test_few_clusters_are_named():
    g = np.random.default_rng(3)
    f = branches(g, 6)
    f["y"] += 3.0 * f["z"]
    res = fit(f, cluster="branch")
    assert res.diagnostics["clusters"].status == "warn"
    assert res.diagnostics["clusters"].value == pytest.approx({"fewest": 6, "most": 6, "effective": 6})
    v = res.verdict()
    assert (
        v.loc["campaign effect (a)", "verdict"] == "adds" and "few clusters" in v.loc["campaign effect (a)", "reason"]
    )
    assert fit(branches(g, 20), cluster="branch").diagnostics["clusters"].status == "pass"
    one = f[(f["z"] == 1) | (f["branch"].isin([0, 24]))]
    with pytest.raises(ValueError, match="one 'branch' cluster"):
        fit(one, cluster="branch")


def clustered_instrument(g, G, m, size=20):
    """An instrument that partly varies between clusters, whose effect is 1."""
    c, n = np.repeat(np.arange(G), size), G * size
    z = 0.3 * g.normal(size=(n, m)) + g.normal(size=(G, m))[c]
    u = g.normal(size=n) + g.normal(size=G)[c]
    d = 0.3 * z.sum(axis=1) + 0.5 * u + g.normal(size=n)
    return d + u, d, z, c


@pytest.mark.parametrize("G, m", [(10, 1), (20, 3), (60, 3)])
def test_anderson_rubin_with_few_clusters(G, m):
    g, reps, hits = np.random.default_rng(4), 300, 0
    for _ in range(reps):
        y, d, z, c = clustered_instrument(g, G, m)
        hits += anderson_rubin(y, d, z, np.ones((len(y), 1)), groups=c).contains(1.0)
    assert hits / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # was 0.75 with 20 clusters and 3 instruments


def test_anderson_rubin_t_squared():
    """One instrument, clusters of one customer: the set is where |t| of the scores stays below its limit."""
    y, d, z, _ = clustered_instrument(np.random.default_rng(5), 30, 1, size=1)
    y, d = y + 2 * z[:, 0], d + 2 * z[:, 0]  # a strong instrument, so that the set has two ends
    ar = anderson_rubin(y, d, z, np.ones((30, 1)), groups=np.arange(30))
    zc = z[:, 0] - z.mean()
    for b0 in (ar.lo, ar.hi):
        u = y - b0 * d
        assert abs(stats.ttest_1samp(zc * (u - u.mean()), 0).statistic) == pytest.approx(
            stats.t.ppf(0.975, 29), rel=1e-6
        )


@pytest.mark.parametrize("scale", [1e-12, 1e9])
@pytest.mark.parametrize("cov_type", ["HC1", "HC2"])
def test_anderson_rubin_in_any_units(scale, cov_type):
    y, d, z, _ = clustered_instrument(np.random.default_rng(6), 40, 1)
    one, other = (anderson_rubin(y, k * d, z, np.ones((len(y), 1)), cov_type=cov_type) for k in (1.0, scale))
    assert other.shape == "bounded" and np.allclose([other.lo * scale, other.hi * scale], [one.lo, one.hi], rtol=1e-6)


def test_two_stage_least_squares_counts_clusters():
    y, d, z, c = clustered_instrument(np.random.default_rng(7), 12, 1)
    f = pd.DataFrame({"y": y, "d": d, "z": z[:, 0], "c": c})
    data = cf.CausalData(f, treatment="d", outcome="y")
    res = TwoStageLS("z", covariates=(), cluster="c", interval="wald").fit(data).estimate()
    lo, hi = res.uncertainty.ci(0.9)
    weight = pd.Series(z[:, 0] - z.mean()).pow(2).groupby(c).sum()
    clusters = weight.sum() ** 2 / (weight**2).sum()
    assert 2 < clusters < 12 and res.diagnostics["clusters"].value == pytest.approx(clusters)
    assert (hi - lo) / 2 == pytest.approx(stats.t.ppf(0.95, clusters - 1) * res.uncertainty.se)
    assert res.diagnostics["clusters"].status == "warn"
    plain = TwoStageLS("z", covariates=(), interval="wald").fit(data).estimate()
    assert "clusters" not in plain.diagnostics


# ------------------------------------------------------------------ cases a review found
@pytest.mark.parametrize("holdouts, covariates", [(3, 3), (8, 6)])
def test_only_the_adjusted_itt_ignores_a_group_without_residuals(holdouts, covariates):
    g = np.random.default_rng(8)
    f = customers(g, holdouts)
    f[[f"x{j}" for j in range(covariates)]] = g.normal(size=(len(f), covariates))
    data = cf.CausalData(f, outcome="y", covariates=[f"x{j}" for j in range(covariates)])
    t = CampaignEstimator(DESIGN, adjust="lin", weak_f=0.0).fit(data).estimate().table()
    reach = (t["ci_high"] - t["estimate"]) / t["se"]
    assert reach["campaign effect (a), CACE"] == pytest.approx(stats.t.ppf(0.975, holdouts - 1))
    itt = 400 - 1 - covariates if holdouts <= covariates + 1 else holdouts - 1 - covariates
    assert reach["campaign effect (a), ITT"] == pytest.approx(stats.t.ppf(0.975, itt))
    h = [f.loc[(f["arm"] == a) & (f["z"] == 0), "y"] for a in ("b", "a")]
    welch = stats.ttest_ind(*h, equal_var=False).confidence_interval()
    row = t.loc["selection difference (b - a), holdouts"]
    assert [row["ci_low"], row["ci_high"]] == pytest.approx([welch.low, welch.high])


def contacts_in_one_branch(g):
    """All contacted holdouts are in one branch per arm, which has nothing to do with ``x`` or ``y``."""
    f = branches(g, 25)
    return f.assign(d=np.where(f["z"] == 1, 1, f["branch"].isin([0, 50]))).astype({"d": float})


def test_a_single_cluster_shows_no_spread():
    f = contacts_in_one_branch(np.random.default_rng(9))
    res = fit(f, cluster="branch", naive=True)
    assert res.diagnostics["who_contaminated[a]"].status == "not_run"
    f = f.assign(d=np.where(f["z"] == 1, 1, ~f["branch"].isin([0, 50])))  # now one clean branch
    row = fit(f, cluster="branch", naive=True).row("per-protocol (a)")
    assert np.isfinite(row["estimate"]) and np.isnan(row["ci_low"])
    # contact recorded in one holdout branch only, and then for one customer only
    f = branches(np.random.default_rng(10), 10, size=60)
    f["d"] = np.where(f["z"] == 1, 1.0, np.arange(len(f)) % 2)
    f.loc[(f["arm"] == "a") & (f["z"] == 0) & (f["branch"] > 0), "d"] = np.nan
    assert fit(f, cluster="branch").diagnostics["who_contaminated[a]"].status == "not_run"
    f.loc[(f["branch"] == 0) & (f.index > 0), "d"] = np.nan
    assert fit(f, cluster="branch").diagnostics["contamination_gap[b - a]"].status == "not_run"


@pytest.mark.parametrize("cluster", [None, "id"])
def test_a_rare_covariate_does_not_condemn_a_sound_test(cluster):
    f = pd.DataFrame({"arm": np.repeat(["a", "b"], 5_200), "z": np.tile(np.arange(5_200) >= 200, 2).astype(int)})
    f["d"], f["y"] = f["z"], np.random.default_rng(11).normal(size=len(f))
    f["x"] = (np.tile(np.arange(5_200), 2) >= 5_200 - 36).astype(float)  # 0.7%: with 200 holdouts, none is common
    f["id"] = np.arange(len(f))
    res = fit(f, cluster=cluster, estimands=("itt",))
    assert res.diagnostics["holdout_balance[a]"].value["p_value"] > 0.05


def test_a_missing_score_does_not_hide_who_was_contaminated():
    f = customers(np.random.default_rng(12), 300).drop(columns="x")
    f["score"] = 3.0 * f["d"]
    f.loc[0, "score"] = np.nan
    design = FactorialCampaign("arm", "z", contacted="d", holdout=0, campaign=1, score="score")
    res = CampaignEstimator(design).fit(cf.CausalData(f, outcome="y")).estimate()
    assert res.diagnostics["who_contaminated[a]"].status == "warn"  # from the 299 scores that are known
    res = CampaignEstimator(design).fit(cf.CausalData(f.assign(score=1.0), outcome="y")).estimate()
    assert res.diagnostics["who_contaminated[a]"].status == "pass"
    f = f.assign(x=3.0 * f["d"] + f["y"], score=np.where(f.index == 0, np.nan, f["y"]))
    res = CampaignEstimator(design).fit(cf.CausalData(f, outcome="y", covariates=["x"])).estimate()
    assert res.diagnostics["who_contaminated[a]"].status == "warn"  # x differs, whatever is missing in the score


def one_sided_branches(g, few, many=60, size=20):
    f = pd.DataFrame({"b": np.repeat(np.arange(few + many), size)})
    f["z"], n = (f["b"] >= few).astype(int), len(f)
    f["d"] = np.where(f["z"] == 1, g.random(n) < 0.9, g.random(n) < 0.1).astype(int)
    f["y"] = 0.5 * g.normal(size=few + many)[f["b"]] + g.normal(size=n) + 0.5 * f["d"]
    return cf.CausalData(f, treatment="d", outcome="y")


@pytest.mark.parametrize("few", [2, 5])
def test_few_clusters_at_one_value_of_the_instrument(few):
    reps, wald, ar = 150, 0, 0
    for s in range(reps):
        est = Wald("z", cluster="b", interval="wald").fit(one_sided_branches(np.random.default_rng(s), few))
        res = est.estimate()
        lo, hi = res.uncertainty.ci()
        wald, ar = wald + (lo <= 0.5 <= hi), ar + est.anderson_rubin().contains(0.5)
    assert min(wald, ar) / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # Wald was 0.66 with 2, and 0.88 with 5
    assert res.diagnostics["clusters"].status == "warn" and few <= res.diagnostics["clusters"].value < 1.3 * few


def test_a_strong_instrument_with_three_clusters_has_a_finite_set():
    f = one_sided_branches(np.random.default_rng(13), 3).frame
    f = f.assign(d=f["z"], y=100.0 * f["z"] + np.random.default_rng(14).normal(size=len(f)))
    data = cf.CausalData(f, treatment="d", outcome="y")
    ar = Wald("z", cluster="b").fit(data).anderson_rubin()
    assert ar.shape == "bounded" and 98 < ar.lo < 100 < ar.hi < 102


@pytest.mark.parametrize("interval", ["wald", "anderson-rubin"])
def test_clustered_results_can_be_pickled(interval):
    res = Wald("z", cluster="b", interval=interval).fit(one_sided_branches(np.random.default_rng(15), 10)).estimate()
    assert pickle.loads(pickle.dumps(res)).uncertainty.ci() == res.uncertainty.ci()


def test_planned_power_is_that_of_the_estimators_own_interval():
    plan = CampaignPlan(
        {"a": 405}, outcome="continuous", baseline=0.0, sd=1.0, holdout_share=5 / 405, effect=2.8 / np.sqrt(4.94)
    )
    formula = power(plan)
    assert formula.diagnostics["small_cells"].status == "warn" and formula.table()["power"].iloc[0] > 0.79
    simulated = power(plan, method="simulate", n_sims=300, random_state=0).table()["power"].iloc[0]
    assert 0.4 < simulated < 0.68  # 0.54 of 600 tests; the normal quantile gave 0.77


def branch_level(g, per_group, covariates):
    """Covariates that differ between branches only, and no effect."""
    f = branches(g, per_group).drop(columns="x")
    f["y"] -= 0.5 * f["d"]
    for j in range(covariates):
        f[f"x{j}"] = g.normal(size=4 * per_group)[f["branch"]]
    return cf.CausalData(f, outcome="y", covariates=[f"x{j}" for j in range(covariates)])


def test_branch_level_covariates_are_counted_against_the_branches():
    est = CampaignEstimator(DESIGN, adjust="lin", cluster="branch")
    reps, hits = 100, 0
    for s in range(reps):
        res = est.fit(branch_level(np.random.default_rng(s), 6, 4)).estimate()
        t = res.table().loc[[f"campaign effect (a), {e}" for e in ("ITT", "CACE", "rollout")]]
        hits += (t["ci_low"] <= 0) & (0 <= t["ci_high"])
    assert hits.min() / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # the ITT's was 0.48
    assert res.dof["campaign effect (a), ITT"] == pytest.approx(1)
    with pytest.raises(ValueError, match="too few to adjust for 5 covariates"):
        est.fit(branch_level(np.random.default_rng(0), 6, 5))


def test_a_rare_level_of_a_categorical_instrument():
    reps, hits = 100, 0
    for s in range(reps):
        g = np.random.default_rng(s)
        f = pd.DataFrame({"b": np.repeat(np.arange(62), 20)})
        f["z"] = np.select([f["b"] < 2, f["b"] < 32], ["c", "a"], "b")
        f["d"] = (g.random(len(f)) < np.where(f["z"] == "c", 0.9, 0.1)).astype(int)
        f["y"] = 0.5 * g.normal(size=62)[f["b"]] + g.normal(size=len(f)) + 0.5 * f["d"]
        data = cf.CausalData(f, treatment="d", outcome="y")
        res = TwoStageLS("z", covariates=(), cluster="b", interval="wald").fit(data).estimate()
        lo, hi = res.uncertainty.ci()
        hits += lo <= 0.5 <= hi
    assert hits / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # was 0.72
    assert res.diagnostics["clusters"].status == "warn" and 2 <= res.diagnostics["clusters"].value < 2.5


def test_covariates_of_clusters_cost_nothing_if_the_instrument_varies_within_them():
    g = np.random.default_rng(16)
    c = np.repeat(np.arange(30), 40)
    f = pd.DataFrame({"store": [f"s{k}" for k in c], "z": g.integers(0, 2, len(c)), "w": g.normal(size=30)[c]})
    f["d"] = (g.random(len(c)) < 0.1 + 0.8 * f["z"]).astype(int)
    f["y"] = g.normal(size=30)[c] + g.normal(size=len(c)) + 0.5 * f["d"]
    data = cf.CausalData(f, treatment="d", outcome="y")
    dummies = TwoStageLS("z", ["store"], cluster="store").fit(data).estimate()
    lo, hi = dummies.uncertainty.ci()
    assert lo < 0.5 < hi and hi - lo < 0.5 and dummies.diagnostics["first_stage"].value["F"] > 500
    assert dummies.diagnostics["clusters"].value == pytest.approx(30, rel=0.05)
    f["arm"] = "a"
    data = cf.CausalData(f, outcome="y", covariates=["store"])
    row = CampaignEstimator(DESIGN, adjust="lin", cluster="store").fit(data).estimate()
    assert row.dof["campaign effect (a), ITT"] == pytest.approx(29, rel=0.05)  # not every store has as many holdouts
    # an instrument that varies between clusters is charged for w
    f["z"] = (c % 2).astype(int)
    f["d"] = (g.random(len(c)) < 0.1 + 0.8 * f["z"]).astype(int)
    data = cf.CausalData(f, treatment="d", outcome="y")
    without, charged = (TwoStageLS("z", w, cluster="store").fit(data).estimate() for w in ([], ["w"]))
    assert without.diagnostics["clusters"].value == pytest.approx(30, abs=0.1)
    assert charged.diagnostics["clusters"].value < 29


def test_one_rare_instrument_does_not_hide_a_strong_one():
    g = np.random.default_rng(18)
    c = np.repeat(np.arange(50), 20)
    f = pd.DataFrame({"c": c, "z": g.integers(0, 2, len(c)), "rare": (c == 0).astype(int)})
    f["d"] = (g.random(len(c)) < 0.1 + 0.8 * f["z"]).astype(int)
    f["y"] = g.normal(size=len(c)) + 0.5 * f["d"]
    data = cf.CausalData(f, treatment="d", outcome="y")
    lo, hi = TwoStageLS(["z", "rare"], (), cluster="c").fit(data).estimate().uncertainty.ci()
    assert lo < 0.5 < hi and hi - lo < 1
    f["d"] = np.where(c == 0, 1, 0)  # now one cluster alone is treated
    data = cf.CausalData(f, treatment="d", outcome="y")
    res = TwoStageLS("rare", (), cluster="c", interval="wald").fit(data).estimate()
    assert res.diagnostics["clusters"].status == "warn"
    lo, hi = res.uncertainty.ci()
    assert hi - lo > 1e6


def test_redundant_covariates_of_clusters_count_once():
    data = branch_level(np.random.default_rng(19), 6, 2)
    f = data.frame.assign(copy=2 * data.frame["x0"] - 1, total=data.frame["x0"] + data.frame["x1"])
    est = CampaignEstimator(DESIGN, adjust="lin", cluster="branch")
    res = est.fit(cf.CausalData(f, outcome="y", covariates=["x0", "x1", "copy", "total"])).estimate()
    assert res.dof["campaign effect (a), ITT"] == pytest.approx(3)
    assert est.fit(data).estimate().dof["campaign effect (a), ITT"] == pytest.approx(3)


@pytest.mark.parametrize("per_group", [3, 5])
def test_detectable_effect_is_detected_as_often_as_said(per_group):
    """The MDE at the true standard error, 80% power."""
    data = branches(np.random.default_rng(0), per_group)
    res = fit(data, cluster="branch", estimands=("itt",))
    row = "campaign effect (a), ITT"
    reach = res.mde().loc[row, "mde"] / res.mde().loc[row, "se"]
    assert reach == pytest.approx(stats.t.ppf(0.975, per_group - 1) + stats.t.ppf(0.8, per_group - 1), rel=1e-4)
    reps, found = 200, 0
    for s in range(reps):
        f = branches(np.random.default_rng(s), per_group)
        f["y"] += reach * np.sqrt((0.25 + 1.16 / 20) * 2 / per_group) * f["z"] - 0.5 * f["d"]
        found += fit(f, cluster="branch", estimands=("itt",)).row(row)["ci_low"] > 0
    assert found / reps >= 0.8 - 3 * np.sqrt(0.8 * 0.2 / reps)  # with the normal's 2.80: 0.28 and 0.57


def test_do_not_use_needs_one_covariate_that_is_both_far_off_and_no_accident():
    g = np.random.default_rng(17)
    b = np.repeat(np.arange(40), 2_000)
    f = pd.DataFrame({"arm": np.where(b < 20, "a", "b"), "z": b % 2, "branch": b, "y": g.normal(size=len(b))})
    f["d"] = f["z"]
    f["region"] = (np.arange(40) % 7 == 1)[b] * 1.0  # a chance difference between few branches
    f["age"] = g.normal(size=len(b)) + 0.07 * f["z"]  # certain, and negligible
    data = cf.CausalData(f, outcome="y", covariates=["region", "age"])
    res = CampaignEstimator(DESIGN, cluster="branch", estimands=("itt",)).fit(data).estimate()
    balance = res.diagnostics["holdout_balance[a]"]
    assert balance.status == "warn" and balance.value["p_value"] < 0.001 and balance.value["clear_smd"] < 0.1
    assert (res.verdict()["verdict"] != "do not use").all()
    data = cf.CausalData(f.assign(age=f["age"] + 0.2 * f["z"]), outcome="y", covariates=["region", "age"])
    res = CampaignEstimator(DESIGN, cluster="branch", estimands=("itt",)).fit(data).estimate()
    assert (res.verdict()["verdict"] == "do not use").all()


def test_covariates_that_vary_almost_only_between_branches():
    est = CampaignEstimator(DESIGN, adjust="lin", cluster="branch", estimands=("itt",))
    reps, hits = 100, 0
    for s in range(reps):
        g = np.random.default_rng(s)
        data = branch_level(g, 6, 4)
        f = data.frame.copy()
        f[list(data.covariates)] += 0.1 * g.normal(size=(len(f), 4))
        res = est.fit(cf.CausalData(f, outcome="y", covariates=data.covariates)).estimate()
        row = res.row("campaign effect (a), ITT")
        hits += row["ci_low"] <= 0 <= row["ci_high"]
    assert hits / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # was 0.61
    assert 1 < res.dof["campaign effect (a), ITT"] < 1.5


def test_redundant_columns_among_few_holdouts():
    f = customers(np.random.default_rng(20), 5)
    f = f.assign(x1=2 * f["x"] + 1, x2=-f["x"])
    data = cf.CausalData(f, outcome="y", covariates=["x", "x1", "x2"])
    res = CampaignEstimator(DESIGN, adjust="lin").fit(data).estimate()
    assert res.dof["campaign effect (a), ITT"] == 3  # 5 holdouts, a constant and one slope; was 396


def test_first_stage_with_perfect_compliance_stays_infinite():
    f = pd.DataFrame({"c": np.repeat(np.arange(40), 10)})
    f["z"], f["w"] = f["c"] % 2, np.random.default_rng(21).normal(size=40)[f["c"]]
    f["d"], f["y"] = f["z"], np.random.default_rng(22).normal(size=len(f))
    res = TwoStageLS("z", ["w"], cluster="c").fit(cf.CausalData(f, treatment="d", outcome="y")).estimate()
    assert res.diagnostics["first_stage"].value["F"] == np.inf


def test_a_tiny_arm_does_not_decide_the_pooled_power():
    arms = {"big": 4_000, "small": 20}
    plan = CampaignPlan(arms, {"big": 0.5, "small": 0.1}, outcome="continuous", baseline=0.0, sd=1.0, effect=0.15)
    simulated = power(plan, method="simulate", n_sims=40, random_state=0).table()["power"]
    assert simulated["campaign effect (pooled), ITT"] > 0.9


def test_customers_assigned_one_by_one_in_pairs_are_no_sample_ratio_mismatch():
    for s in range(20):
        g = np.random.default_rng(s)
        f = customers(g, 400)
        f["household"] = g.permutation(len(f)) // 2  # each arm and group is spread over the households
        assert fit(f, cluster="household", estimands=("itt",)).diagnostics["sample_ratio[a]"].status == "pass"


def test_rows_without_a_cluster_are_an_error():
    f = branches(np.random.default_rng(23), 10)
    f["branch"] = f["branch"].astype(str).where(f.index % 3 > 0)
    with pytest.raises(ValueError, match="rows have no 'branch'"):
        fit(f, cluster="branch")
    with pytest.raises(ValueError, match="rows have no 'branch'"):
        TwoStageLS("z", cluster="branch").fit(cf.CausalData(f, treatment="d", outcome="y"))


@pytest.mark.parametrize("binary", [True, False])
def test_anderson_rubin_with_many_covariates_in_small_clusters(binary):
    reps, hits = 200, 0
    codes = np.repeat(np.arange(30), 3)
    for s in range(reps):
        g = np.random.default_rng(s)
        z = g.integers(0, 2, 90).astype(float) if binary else g.normal(size=90)
        u = g.normal(size=90)
        d = 0.8 * z + u + g.normal(size=90)
        y = d + u + 0.5 * g.normal(size=30)[codes] + g.normal(size=90)
        W = np.column_stack([np.ones(90), g.normal(size=(90, 40))])
        hits += anderson_rubin(y, d, z, W, groups=codes).contains(1.0)
    assert hits / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # was 0.85


def test_covariates_need_rows_in_the_clusters():
    g = np.random.default_rng(24)
    f = pd.DataFrame({"arm": "a", "branch": np.repeat(np.arange(12), 2), "z": np.tile([0, 1], 12)})
    f["d"], f["y"] = f["z"], g.normal(size=24)
    names = [f"x{j}" for j in range(12)]
    f[names] = g.normal(size=(24, 12))
    data = cf.CausalData(f, outcome="y", covariates=names)
    with pytest.raises(ValueError, match="too few to adjust"):
        CampaignEstimator(DESIGN, adjust="lin", cluster="branch").fit(data)


def one_big(g, sides, rest=19, big=400):
    """Whole branches on each side: one of ``big`` customers and ``rest`` of 20. Contact adds 0.5."""
    size = np.tile(np.r_[big, np.full(rest, 20)], sides)
    c = np.repeat(np.arange(len(size)), size)
    f = pd.DataFrame({"branch": c, "side": c // (rest + 1)}).assign(z=lambda f: f["side"] % 2)
    f["arm"] = np.where(f["side"] < 2, "a", "b")
    f["d"] = np.where(f["z"] == 1, g.random(len(c)) < 0.9, g.random(len(c)) < 0.1).astype(int)
    f["y"] = 0.5 * f["d"] + 0.5 * g.normal(size=len(size))[c] + g.normal(size=len(c))
    return f


def test_one_very_large_cluster_in_the_campaign():
    reps, hits, unusable = 100, 0, 0
    for s in range(reps):
        f = one_big(np.random.default_rng(s), 4)
        f["x"] = np.random.default_rng(1000 + s).normal(size=f["branch"].max() + 1)[f["branch"]]
        res = fit(f, cluster="branch")
        rows = ["campaign effect (a), ITT", "campaign effect (a), CACE", "model effect (b - a), ITT"]
        t = res.table().loc[[*rows, "selection difference (b - a), holdouts", "campaign groups (b - a)"]]
        truth = [0.4, 0.5, 0.0, 0.0, 0.0]
        hits += (t["ci_low"] <= truth) & (truth <= t["ci_high"])
        unusable += (res.verdict()["verdict"] == "do not use").any()
    assert unusable <= 2  # was 27% of rows with a branch of 1,000
    assert hits.min() / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # the ITT's was 0.76
    assert res.diagnostics["clusters"].status == "warn"
    assert res.diagnostics["clusters"].value["effective"] < 4


@pytest.mark.parametrize("binary", [True, False])
def test_one_very_large_cluster_and_an_instrument(binary):
    reps, hits = 200, np.zeros(2)
    for s in range(reps):
        g = np.random.default_rng(s)
        f = one_big(g, 2)
        if not binary:
            f["z"] = g.normal(size=40)[f["branch"]]
            f["d"] = f["z"] + g.normal(size=len(f))
            f["y"] = 0.5 * f["d"] + 0.5 * g.normal(size=40)[f["branch"]] + g.normal(size=len(f))
        est = TwoStageLS("z", cluster="branch").fit(cf.CausalData(f, treatment="d", outcome="y"))
        res = est.estimate()
        lo, hi = res.ci(0.95)
        hits += lo <= 0.5 <= hi, est.anderson_rubin().contains(0.5)
    assert hits.min() / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # were 0.83 and 0.76 if binary
    assert res.diagnostics["clusters"].status == "warn"


@pytest.mark.parametrize("adjust", [None, "lin"])
def test_one_very_large_cluster_in_an_ab_test(adjust):
    reps, hits = 200, 0
    for s in range(reps):
        g = np.random.default_rng(s)
        f = one_big(g, 2)
        f = f.assign(
            group=np.where(f["z"] == 1, "new", "old"), orders=1 + g.poisson(2, len(f)), x=g.normal(size=len(f))
        )
        f["y"] += 3 - 0.5 * f["d"]
        f["fees"] = f["y"] * f["orders"]
        metrics = [Metric("y"), Ratio("fees", "orders")]
        data = cf.CausalData(f, covariates=["x"] if adjust else [])
        res = ABTest("group", "old", metrics, cluster="branch", adjust=adjust).fit(data).estimate()
        t = res.table()
        hits += ((t["ci_low"] <= 0) & (0 <= t["ci_high"])).to_numpy()
    assert hits.min() / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # was 0.73
    assert res.diagnostics["clusters"].status == "warn"


def test_equal_clusters_keep_the_usual_error():
    f = branches(np.random.default_rng(25), 30)
    codes = pd.factorize(f["branch"])[0]
    factor, dof = cluster_factors(codes)
    assert dof == pytest.approx(119) and factor == pytest.approx(np.full(len(f), 120 / 119))


def test_planner_warns_about_small_groups_for_yes_no_outcomes():
    plan = CampaignPlan({"a": 48}, outcome="binary", baseline=0.5, effect=0.0, holdout_share=0.5)
    assert power(plan).diagnostics["small_cells"].status == "warn"
    large = CampaignPlan({"a": 480}, outcome="binary", baseline=0.5, effect=0.0, holdout_share=0.5)
    assert power(large).diagnostics["small_cells"].status == "pass"


def test_covariates_of_clusters_are_charged_once():
    g = np.random.default_rng(26)
    f = branches(g, 3)  # 6 branches on each side
    for j in range(3):
        f[f"w{j}"] = g.normal(size=12)[f["branch"]]
    data = cf.CausalData(f, treatment="d", outcome="y")
    est = TwoStageLS("z", ["w0", "w1", "w2"], cluster="branch", interval="wald").fit(data)
    lo, hi = est.estimate().ci(0.95)
    # at most 12 clusters less 2 means and 3 slopes, which the sides share
    assert 2 < est.dof_ <= 7
    # equal sizes: about the usual clustered error with the same count
    assert (hi - lo) / 2 == pytest.approx(stats.t.ppf(0.975, est.dof_) * np.sqrt(est.fit_["cov"][0, 0]), rel=0.15)


@pytest.mark.parametrize("arms, share, kept", [(100, 0.1, 2), (200, 0.2, 10)])
def test_customers_missing_from_whole_holdout_branches(arms, share, kept):
    f = pd.DataFrame({"arm": "a", "branch": np.repeat(np.arange(arms), 20)})
    f["z"] = (f["branch"] >= share * arms).astype(int)
    f["y"] = np.random.default_rng(27).normal(size=len(f))
    design = FactorialCampaign("arm", "z", holdout=0, campaign=1, planned_holdout_share=share)

    def status(f):
        est = CampaignEstimator(design, estimands=("itt",), cluster="branch")
        return est.fit(cf.CausalData(f, outcome="y")).estimate().diagnostics["sample_ratio[a]"].status

    assert status(f) == "pass"
    assert status(f[(f["z"] == 1) | (f.groupby("branch").cumcount() < kept)]) == "warn"


def test_interval_ends_are_in_order_for_either_contrast():
    g = np.random.default_rng(28)
    c = np.repeat(np.arange(8), 10)
    f = pd.DataFrame({"c": c, "z": g.normal(size=8)[c]})
    f["d"] = 0.05 * f["z"] + g.normal(size=8)[c] + g.normal(size=80)
    f["y"] = f["d"] + g.normal(size=8)[c] + g.normal(size=80)
    est = TwoStageLS("z", (), cluster="c", interval="anderson-rubin")
    est.fit(cf.CausalData(f, treatment="d", outcome="y"))
    assert est.anderson_rubin().shape in ("unbounded", "union")
    for contrast in ((1, 0), (0, 1)):
        assert est.estimate(cf.ATE("d", "y", contrast)).ci(0.95) == (-np.inf, np.inf)


def test_several_strong_instruments_keep_a_finite_interval():
    g = np.random.default_rng(29)
    c = np.repeat(np.arange(18), 30)
    f = pd.DataFrame({"c": c, "z1": g.normal(size=len(c)), "z2": g.normal(size=len(c))})
    f["d"] = f["z1"] + f["z2"] + g.normal(size=len(c))
    f["y"] = f["d"] + 0.5 * f["z1"] + g.normal(size=len(c))  # z1 breaks the exclusion restriction
    est = TwoStageLS(["z1", "z2"], (), cluster="c").fit(cf.CausalData(f, treatment="d", outcome="y"))
    assert est.anderson_rubin().shape == "empty" and np.isfinite(est.estimate().ci(0.95)).all()


def test_guardrail_without_events_counts_unequal_clusters():
    f = one_big(np.random.default_rng(30), 2, 24, 1_000).assign(complained=0)
    f["group"] = np.where(f["z"] == 1, "new", "old")
    guard = Metric("complained", "lower", margin=0.4)
    est = ABTest("group", "old", [Metric("y")], guardrails=[guard], cluster="branch").fit(cf.CausalData(f))
    assert est.estimate().guardrails["finding"].iloc[0] == "unclear"
    # a group is worth about 2 branches, so its rate has an error of about sqrt(0.4 * 0.6 / 1.2)
    assert np.sqrt(est._spread_at(0.4, est.columns_.index("complained"), 1, 0)) > 0.4  # was 0.1


@pytest.mark.parametrize("few", [[600], [1_000, 10], [400, 400]])
def test_wald_interval_with_one_or_two_clusters_on_a_side(few):
    size = np.r_[few, np.full(50, 20)]
    c = np.repeat(np.arange(len(size)), size)
    reps, hits = 200, 0
    for s in range(reps):
        g = np.random.default_rng(s)
        f = pd.DataFrame({"c": c, "z": (c < len(few)).astype(int)})
        f["d"] = (g.random(len(c)) < 0.1 + 0.8 * f["z"]).astype(int)
        f["y"] = 0.5 * f["d"] + g.normal(size=len(size))[c] + g.normal(size=len(c))
        res = TwoStageLS("z", (), cluster="c", interval="wald").fit(cf.CausalData(f, treatment="d", outcome="y"))
        lo, hi = res.estimate().ci(0.95)
        hits += lo <= 0.5 <= hi
        assert len(few) > 1 or (lo, hi) == (-np.inf, np.inf)
    assert hits / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # were 0.31 and 0.85 for the first two


@pytest.mark.parametrize("few, many, covariates", [(5, 100, 4), (10, 10, 9), (3, 60, 2)])
def test_shared_slopes_on_covariates_of_clusters(few, many, covariates):
    """The sides share the slopes, so a side may have fewer clusters than covariates."""
    c = np.repeat(np.arange(few + many), 10)
    reps, hits, widths = 200, np.zeros(2), []
    for s in range(reps):
        g = np.random.default_rng(s)
        f = pd.DataFrame(g.normal(size=(few + many, covariates))[c], columns=[f"w{j}" for j in range(covariates)])
        names = list(f)
        f["c"], f["z"] = c, (c < few).astype(int)
        f["d"] = (g.random(len(c)) < 0.1 + 0.8 * f["z"]).astype(int)
        f["y"] = 0.5 * f["d"] + f[names].sum(axis=1) + 0.5 * g.normal(size=few + many)[c] + g.normal(size=len(c))
        est = TwoStageLS("z", names, cluster="c", interval="wald").fit(cf.CausalData(f, treatment="d", outcome="y"))
        lo, hi = est.estimate().ci(0.95)
        hits += lo <= 0.5 <= hi, est.anderson_rubin().contains(0.5)
        widths.append(hi - lo)
    assert hits.min() / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)
    assert np.median(widths) < 5  # was infinite


def test_as_many_coefficients_as_clusters_is_no_matter_of_rounding():
    size = np.r_[np.full(3, 200), np.full(60, 10)]
    c = np.repeat(np.arange(63), size)
    for s in range(20):
        W = np.where(np.arange(63) < 3, np.random.default_rng(s).normal(size=(2, 63)), 0).T[c]  # vary on one side only
        assert _side_scale((c < 3).astype(float), c, True, W)[1:] == (0.0, 0.0)


def test_one_very_large_cluster_with_customers_split_inside_clusters():
    """What the customers of a branch share cancels between the groups."""
    size = np.tile(np.r_[1_000, np.full(24, 20)], 2)
    c = np.repeat(np.arange(50), size)
    reps = 100
    found, wald = [], []
    for s in range(reps):
        g = np.random.default_rng(s)
        f = pd.DataFrame({"branch": c, "arm": np.where(c < 25, "a", "b"), "z": g.integers(0, 2, len(c))})
        f["d"], f["x"] = f["z"], g.normal(size=len(c))
        f["y"] = 5 * g.normal(size=50)[c] + g.normal(size=len(c))
        res = fit(f, cluster="branch", naive=True)
        t = res.table()
        found.append([t.loc["campaign effect (a), ITT", k] for k in ("estimate", "se")])
        assert res.diagnostics["holdout_balance[a]"].value["clear_smd"] == 0
        half = cf.CausalData(f[f["arm"] == "a"].reset_index(drop=True), treatment="d", outcome="y")
        est = TwoStageLS("z", (), cluster="branch").fit(half)
        wald.append(est.reach_)
    found = np.array(found)
    assert 0.8 < np.sqrt((found[:, 1] ** 2).mean()) / found[:, 0].std() < 1.5  # was 1.9
    assert np.mean(wald) < 1.3  # was 1.6


@pytest.mark.parametrize("cov_type, m", [("HC0", 0), ("HC1", 1), ("HC1", 2)])
def test_one_dominant_cluster_and_any_instrument(cov_type, m):
    """``m`` instruments with many values, or (0) a yes/no one, constant within branches."""
    size = np.r_[1_000, np.full(39, 20)] if m else np.tile(np.r_[1_000, np.full(24, 20)], 2)
    c, G = np.repeat(np.arange(len(size)), size), len(size)
    reps, hits = 200, 0
    for s in range(reps):
        g = np.random.default_rng(s)
        z = g.normal(size=(G, m)) if m else (np.arange(G) >= 25)[:, None].astype(float)
        f = pd.DataFrame(z[c], columns=[f"z{j}" for j in range(z.shape[1])]).assign(c=c)
        e = 0.5 * g.normal(size=G)[c] + g.normal(size=len(c))
        f["d"], f["y"] = z.sum(axis=1)[c] + 0.5 * e + g.normal(size=len(c)), e
        est = TwoStageLS([k for k in f if k[0] == "z"], (), cov_type, "c").fit(
            cf.CausalData(f, treatment="d", outcome="y")
        )
        lo, hi = est.estimate().ci(0.95) if m < 2 else (-1, 1)
        hits += (lo <= 0 <= hi) and (m == 0 or est.anderson_rubin().contains(0.0))
    assert hits / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)  # were 0.58, 0.79 and 0.88


def test_a_dominant_cluster_does_not_make_a_useless_instrument_strong():
    size = np.tile(np.r_[1_000, np.full(24, 20)], 2)
    c, reps, strong = np.repeat(np.arange(50), size), 100, 0
    for s in range(reps):
        g = np.random.default_rng(s)
        f = pd.DataFrame({"c": c, "z": (c < 25).astype(int), "d": g.normal(size=50)[c] + g.normal(size=len(c))})
        f["y"] = g.normal(size=len(c))
        res = TwoStageLS("z", (), cluster="c").fit(cf.CausalData(f, treatment="d", outcome="y")).estimate()
        strong += res.diagnostics["first_stage"].status == "pass"
    assert strong <= 5  # was 31%


def test_an_irrelevant_covariate_changes_little_with_two_clusters_on_a_side():
    g = np.random.default_rng(31)
    c = np.repeat(np.arange(42), np.r_[200, 200, np.full(40, 20)])
    W = np.ones((len(c), 1))
    z = (c >= 2).astype(float)
    d = z + 0.1 * g.normal(size=len(c))
    y = d + 0.05 * g.normal(size=42)[c] + 0.1 * g.normal(size=len(c))
    ends = [
        anderson_rubin(y, d, z, w, groups=c).as_interval() for w in (W, np.column_stack([W, g.normal(size=len(c))]))
    ]
    assert np.isfinite(ends).all() and np.ptp(ends[1]) == pytest.approx(np.ptp(ends[0]), rel=0.2)


def test_ab_test_charges_covariates_within_clusters_to_the_rows():
    size = np.tile(np.r_[1_000, np.full(11, 20)], 2)
    c, g = np.repeat(np.arange(24), size), np.random.default_rng(32)
    names = [f"x{j}" for j in range(9)]
    f = pd.DataFrame(g.normal(size=(len(c), 9)), columns=names).assign(c=c, group=np.where(c < 12, "old", "new"))
    f["y"] = 0.3 * g.normal(size=24)[c] + g.normal(size=len(c))
    data = cf.CausalData(f, covariates=names)
    width = []
    for adjust in (None, "lin"):
        row = ABTest("group", "old", [Metric("y")], cluster="c", adjust=adjust).fit(data).estimate().table().iloc[0]
        width.append(row["ci_high"] - row["ci_low"])
    assert width[1] < 1.5 * width[0]  # was 1,900 times


def test_customers_in_two_waves_assigned_row_by_row():
    """Pairs have half of a random assignment's variance between them by chance."""
    names = [f"x{j}" for j in range(4)]
    for s in range(40):
        g = np.random.default_rng(s)
        c = np.repeat(np.arange(12), 2)
        f = pd.DataFrame(g.normal(size=(12, 4))[c], columns=names).assign(c=c, arm="a", y=g.normal(size=24))
        f["z"] = f["d"] = g.permutation(24) % 2
        est = CampaignEstimator(DESIGN, adjust="lin", cluster="c", estimands=("itt",))
        res = est.fit(cf.CausalData(f, outcome="y", covariates=names)).estimate()  # half of these raised an error
        assert 1 <= res.dof["campaign effect (a), ITT"] <= 11


def test_contact_in_one_branch_says_nothing_about_who_was_contacted():
    for s in range(10):
        g = np.random.default_rng(s)
        c = np.repeat(np.arange(20), 400)
        f = pd.DataFrame({"branch": c, "arm": "a", "z": g.integers(0, 2, len(c)), "x": g.normal(size=20)[c]})
        f["d"] = np.where(f["z"] == 1, 1, (c == g.integers(20)) & (g.random(len(c)) < 0.3)).astype(int)
        f["y"] = g.normal(size=len(c))
        assert fit(f, cluster="branch").diagnostics["who_contaminated[a]"].status == "not_run"


@pytest.mark.parametrize("cov_type", ["HC2", "HC1"])
def test_arm_with_one_customer_per_group_has_no_error(cov_type):
    """Nothing tells its spread, so neither its effects nor its comparison with another arm can have an interval."""
    rng = np.random.default_rng(0)
    arm = np.array(["a"] * 2 + ["b"] * 400)
    group = np.array(["campaign", "holdout"] * 201)
    contacted = np.where(group == "campaign", 1, np.arange(402) % 10 == 3).astype(int)
    f = pd.DataFrame({"arm": arm, "group": group, "contacted": contacted, "y": contacted + rng.normal(size=402)})
    design = FactorialCampaign("arm", "group", "contacted", reference_arm="a")
    data = cf.CausalData(f, outcome="y")
    for estimands in (("itt",), ("itt", "cace", "rollout")):
        res = CampaignEstimator(design, cov_type=cov_type, estimands=estimands).fit(data).estimate()
        verdict = res.verdict()["verdict"]
        assert verdict["campaign effect (b)"] == "adds"
        assert (verdict[["campaign effect (a)", "model effect (b - a)"]] == "cannot say: too few customers").all()
        text = report(res).to_markdown()
        assert "too few to know how uncertain the estimate is" in text and "between n/a" not in text
    unsure = f.assign(contacted=f["contacted"].where(f.index != 1))  # arm a's holdout may have been contacted
    r = CampaignEstimator(design, cov_type=cov_type, estimands=("itt", "rollout")).fit(
        cf.CausalData(unsure, outcome="y")
    )
    assert r.estimate().verdict().loc["campaign effect (a)", "reason"].startswith("as far as the contact records tell")
    t = res.estimate
    alone = t.loc[["campaign effect (a), ITT", "campaign effect (a), rollout"]]
    between = t.loc[[f"model effect (b - a), {e}" for e in ("ITT", "CACE", "rollout")]]
    assert pd.concat([alone, between])[["se", "ci_low", "ci_high"]].isna().all().all()
    unknown = res.rollout.loc[["campaign effect (a), rollout", "model effect (b - a), rollout"]]
    assert unknown[["se", "ci_low", "ci_high", "ci_low_at_1", "ci_high_at_1"]].isna().all().all()
    assert np.isfinite(t.loc["campaign effect (b), ITT", ["se", "ci_low", "ci_high"]].astype(float)).all()


@pytest.mark.parametrize(
    ("make", "population"),
    [
        *product([IPW, partial(AIPW, outcome_model="linear")], ["overlap", "control", "treated"]),
        *product([partial(IPW, normalize=False)], ["control", "treated"]),
    ],
)
def test_arm_without_any_weight(make, population):
    """A propensity model that is certain of the treatment can leave an arm without any weight."""
    x = np.random.default_rng(0).normal(size=40)
    t = np.arange(40) % 4 != 0
    frame = pd.DataFrame({"x": x, "t": (t if population != "treated" else ~t).astype(int), "y": 10 + x})
    est = make(propensity_model=DummyClassifier(strategy="most_frequent"), n_folds=2)
    query = cf.ATE("t", "y", (1, 0), population=population)
    for covariates in (["x"], []):
        with warnings.catch_warnings(), pytest.raises(ValueError, match="has weight 0"):
            warnings.simplefilter("ignore")
            est.fit(cf.CausalData(frame, "t", "y", covariates)).estimate(query)


GAP = "model effect (b - a)"
RARE = FactorialCampaign("arm", "z", contacted="d", holdout=0, campaign=1)


def rare(seed, holdouts, campaign, rates=(0.01, 0.01)):
    g = np.random.default_rng(seed)
    z = np.tile(np.r_[np.zeros(holdouts, int), np.ones(campaign, int)], 2)
    y = (g.random(len(z)) < np.take(rates, z)).astype(int)
    f = pd.DataFrame({"arm": np.repeat(["a", "b"], len(z) // 2), "z": z, "y": y, "d": np.where(z == 1, 1, 0)})
    f.loc[(f["z"] == 0) & (f.index % 10 == 0), "d"] = 1
    return f


def test_rare_conversions_do_not_make_a_campaign_look_good():
    """No effect. The holdouts' own spread called 13% of such campaigns good, and Welch's interval covered in 87%."""
    adds, covers = 0, 0
    for s in range(150):
        res = (
            CampaignEstimator(RARE, estimands=("itt",)).fit(cf.CausalData(rare(s, 200, 2_000), outcome="y")).estimate()
        )
        t = res.estimate.loc[["campaign effect (a), ITT", "campaign effect (b), ITT"]]
        adds += (t["ci_low"] > 0).sum()
        covers += ((t["ci_low"] <= 0) & (t["ci_high"] >= 0)).sum()
    assert adds <= 0.02 * 300 and covers >= 0.95 * 300


@pytest.mark.parametrize("adjust", [None, "lin"])
def test_errors_with_few_events_use_the_spread_of_both_groups(adjust):
    f = rare(3, 200, 2_000, rates=(0.005, 0.02)).assign(x=np.random.default_rng(0).normal(size=4_400))
    data = cf.CausalData(f, outcome="y", covariates=["x"])
    res = CampaignEstimator(RARE, adjust=adjust, estimands=("itt", "cace", "rollout")).fit(data).estimate()
    a, b = (f.loc[(f["arm"] == "a") & (f["z"] == g), "y"] for g in (1, 0))
    check = res.diagnostics["few_events[a]"]
    assert check.status.value == "warn" and check.value["holdout"] == b.sum() < 30 <= a.sum() == check.value["campaign"]
    student = stats.ttest_ind(a, b)
    itt = res.row("campaign effect (a), ITT")
    assert itt["estimate"] / itt["se"] == pytest.approx(student.statistic, rel=0.05 if adjust else 1e-9)
    # the interval follows from the error, and the rollout effect needs it too
    half = stats.t.ppf(0.975, res.dof["campaign effect (a), ITT"]) * itt["se"]
    assert itt["ci_high"] - itt["estimate"] == pytest.approx(half)
    name = "campaign effect (a), rollout"
    detail = res.rollout.loc[name]
    assert detail["se"] == pytest.approx(res.row(name)["se"])
    half = stats.t.ppf(0.975, res.dof[name]) * detail["se"]
    assert detail["ci_high_at_1"] - detail["estimate"] == pytest.approx(half)
    # the arm with enough events keeps its own error, and the arms' difference has both
    alone, both = (res.row(f"{q}, ITT")["se"] for q in ("campaign effect (b)", "model effect (b - a)"))
    assert both == pytest.approx(np.hypot(alone, itt["se"]))


def counted(*cells):
    """Rows of (arm, z, customers, converted, contacted)."""
    parts = []
    for arm, z, n, converted, contacted in cells:
        y, d = (np.arange(n) < converted).astype(int), (np.arange(n)[::-1] < contacted).astype(int)
        parts.append(pd.DataFrame({"arm": arm, "z": z, "y": y, "d": d}))
    return pd.concat(parts, ignore_index=True)


def few(frame, **options):
    data = cf.CausalData(frame, outcome="y", types={"y": "binary"})
    return CampaignEstimator(RARE, estimands=("itt", "cace", "rollout"), **options).fit(data).estimate()


def test_few_events_in_one_arm_reach_every_comparison():
    """Few events and few deliveries in one arm: the arms' difference cannot be known better than that arm."""
    res = few(
        counted(("a", 0, 200, 1, 0), ("a", 1, 2_000, 40, 500), ("b", 0, 2_000, 100, 0), ("b", 1, 2_000, 120, 2_000))
    )
    for q in ("ITT", "CACE", "rollout"):
        one, other, gap = (res.row(f"{w}, {q}")["se"] for w in ("campaign effect (a)", "campaign effect (b)", GAP))
        assert gap == pytest.approx(np.hypot(one, other))


def test_few_events_with_a_weak_first_stage():
    arm_b = ("b", 0, 2_000, 100, 0), ("b", 1, 2_000, 120, 2_000)
    none = few(counted(("a", 0, 200, 0, 100), ("a", 1, 2_000, 0, 1_160), *arm_b)).row("campaign effect (a), CACE")
    assert np.isnan([none["se"], none["ci_low"], none["ci_high"]]).all()
    frame = counted(("a", 0, 200, 1, 90), ("a", 1, 2_000, 20, 1_100), *arm_b)
    res = few(frame)
    assert res.diagnostics["first_stage[a]"].status.value == "warn"
    # the Anderson-Rubin set is the effects whose test, with the wider error of the outcome, does not reject
    row, itt = (res.row(f"campaign effect (a), {q}") for q in ("CACE", "ITT"))
    a = frame[frame["arm"] == "a"]
    for limit in (row["ci_low"], row["ci_high"]):
        z, u = a["z"] == 1, a["y"] - limit * a["d"]
        own, more = (v[z].var() / z.sum() + v[~z].var() / (~z).sum() for v in (u, a["y"]))
        error = np.sqrt(own + itt["se"] ** 2 - more)
        assert abs(u[z].mean() - u[~z].mean()) / error == pytest.approx(stats.t.ppf(0.975, 199), rel=1e-3)


def test_repeated_rows_are_not_more_events():
    cells = ("a", 0, 200, 1, 0), ("a", 1, 2_000, 20, 2_000), ("b", 0, 2_000, 100, 0), ("b", 1, 2_000, 120, 2_000)
    once = counted(*cells).assign(who=lambda f: np.arange(len(f)))
    results = [few(pd.concat([once] * k, ignore_index=True), cluster="who") for k in (1, 35)]
    first, second = (r.row("campaign effect (a), ITT") for r in results)
    assert first["se"] == pytest.approx(second["se"])
    assert [r.diagnostics["few_events[a]"].value["holdout"] for r in results] == [1, 1]


def test_equal_groups_need_no_wider_errors():
    res = few(counted(*((arm, z, 137, [1, 13][z], 137 * z) for arm in "ab" for z in (0, 1))))
    check = res.diagnostics["few_events[a]"]
    assert check.status.value == "pass" and check.value["wider"] == pytest.approx(1)


def test_nobody_converted():
    f = rare(0, 200, 2_000, rates=(0.0, 0.0))
    data = cf.CausalData(f, outcome="y", types={"y": "binary"})
    res = CampaignEstimator(RARE).fit(data).estimate()
    assert res.diagnostics["few_events[a]"].status.value == "warn"
    assert (
        res.estimate.loc[["campaign effect (a), ITT", "model effect (b - a), ITT"], ["se", "ci_low"]].isna().all().all()
    )
    assert (res.verdict()["verdict"] == "cannot say: too few customers").all()


def test_enough_events_change_nothing():
    f = rare(0, 1_000, 5_000, rates=(0.05, 0.06))
    res = CampaignEstimator(RARE).fit(cf.CausalData(f, outcome="y")).estimate()
    assert not any(c.name.startswith("few_events") for c in res.diagnostics)
    a, b = (f.loc[(f["arm"] == "a") & (f["z"] == g), "y"] for g in (1, 0))
    assert res.row("campaign effect (a), ITT")["se"] == pytest.approx(np.sqrt(a.var() / len(a) + b.var() / len(b)))


def test_few_events_that_a_covariate_explains():
    """No effect. 2% of customers convert at 40%, and the few of them among the holdouts can look all alike."""
    wrong = 0
    for s in range(150):
        g = np.random.default_rng(s)
        x = (g.random(4_400) < 0.02).astype(float)
        f = rare(s, 200, 2_000).assign(x=x, y=(g.random(4_400) < np.where(x == 1, 0.4, 0.002)).astype(int))
        data = cf.CausalData(f, outcome="y", covariates=["x"])
        res = CampaignEstimator(RARE, adjust="lin", estimands=("itt",)).fit(data).estimate()
        t = res.estimate.loc[["campaign effect (a), ITT", "campaign effect (b), ITT"]]
        wrong += ((t["ci_low"] > 0) | (t["ci_high"] < 0)).sum()
    assert wrong <= 0.05 * 300


def test_bounds_with_few_conversions_use_the_spread_of_their_own_outcome():
    """Nobody converted, but 40 holdouts were contacted: had they converted because of it, that is a known spread."""
    res = few(counted(*((arm, z, [200, 2_000][z], 0, [40, 2_000][z]) for arm in "ab" for z in (0, 1))))
    detail = res.rollout.loc["campaign effect (a), rollout"]
    error = np.sqrt(0.2 * 0.8 / 199)
    assert detail["no_assumption_low"] == pytest.approx(-0.2 - stats.t.ppf(0.975, 199) * error, rel=1e-3)
    assert np.isnan(detail["no_assumption_high"])  # had they converted anyway, nothing varies


def test_groups_that_differ_completely():
    res = few(counted(*((arm, z, [1_000, 5_000][z], 5_000 * z, 5_000 * z) for arm in "ab" for z in (0, 1))))
    assert res.row("campaign effect (a), ITT")["ci_low"] == pytest.approx(1)
    assert res.verdict().loc["campaign effect (a)", "verdict"] == "adds"


def test_few_events_and_many_covariates():
    """The slopes shrink the holdouts' residuals, which the errors already allow for: not a second time."""
    sizes, errors, estimates = [], [], []
    for s in range(40):
        g = np.random.default_rng(s)
        f = rare(s, 40, 2_000, rates=(0.2, 0.2)).assign(**{f"x{j}": g.normal(size=4_080) for j in range(15)})
        data = cf.CausalData(f, outcome="y", covariates=[f"x{j}" for j in range(15)])
        res = CampaignEstimator(RARE, adjust="lin", estimands=("itt",)).fit(data).estimate()
        t = res.estimate.loc[["campaign effect (a), ITT", "campaign effect (b), ITT"]]
        sizes += [res.diagnostics[f"few_events[{a}]"].value["wider"] for a in "ab"]
        errors, estimates = errors + [*t["se"]], estimates + [*t["estimate"]]
    assert np.median(sizes) < 1.05
    assert np.mean(errors) == pytest.approx(np.std(estimates), rel=0.25)


@pytest.mark.parametrize("cov_type", ["HC0", "HC1", "HC2"])
def test_one_holdout_does_not_make_a_campaign_look_good(cov_type):
    cells = ((arm, z, [1, 2_000][z], 34 * z, 2_000 * z) for arm in "ab" for z in (0, 1))
    res = few(counted(*cells), cov_type=cov_type)
    row = res.row("campaign effect (a), ITT")
    assert row["se"] == pytest.approx(np.sqrt(0.017 * 0.983 * (1 + 1 / 2_000)), rel=0.01) and row["ci_low"] < 0


def test_groups_in_which_nobody_converted():
    """A lift of -100% and a difference of 0 between groups without conversions are not exactly known."""
    for holdouts in (2_000, 200):
        cells = ((arm, z, [holdouts, 200][z], [40, 0][z], [0, 200][z]) for arm in "ab" for z in (0, 1))
        res = few(counted(*cells))
        lift, groups = res.row("relative lift (a), ITT"), res.row("campaign groups (b - a)")
        assert lift["estimate"] == pytest.approx(-1) and groups["estimate"] == 0
        assert np.isnan([r[c] for r in (lift, groups) for c in ("se", "ci_low", "ci_high")]).all()
        assert res.row("campaign effect (a), ITT")["se"] > 0
        text = cf.experiments.report(res).to_markdown()
        assert "Relative lift -100.0% (without an interval)." in text
        assert "(estimate 0 points)" in text and "0.0000" not in text  # not the rounding error of equal rates


def test_rare_conversions_of_customers_in_both_groups():
    """No effect; the rows of a customer (waves, say) are split between holdout and campaign at random."""
    adds = 0
    for s in range(100):
        g = np.random.default_rng(s)
        f = pd.DataFrame({"arm": np.repeat(["a", "b"], 2_200), "who": np.arange(4_400) // 5, "d": 0})
        f["z"], f["y"] = (g.random(4_400) < 10 / 11).astype(int), (g.random(4_400) < 0.01).astype(int)
        res = CampaignEstimator(RARE, cluster="who", estimands=("itt",)).fit(cf.CausalData(f, outcome="y")).estimate()
        adds += (res.estimate.loc[["campaign effect (a), ITT", "campaign effect (b), ITT"], "ci_low"] > 0).sum()
    assert adds <= 0.025 * 200


def test_few_holdouts_convert_whatever_the_campaign_does():
    """The rule must not switch off when more than half of the campaign group converts."""
    for converted in (980, 1_200):
        res = few(counted(*((arm, z, [100, 2_000][z], [2, converted][z], 2_000 * z) for arm in "ab" for z in (0, 1))))
        assert res.diagnostics["few_events[a]"].value["holdout"] == 2
        assert res.row("campaign effect (a), ITT")["se"] == pytest.approx(0.049, abs=0.002)
