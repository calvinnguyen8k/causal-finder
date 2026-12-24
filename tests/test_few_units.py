"""Intervals and checks of the campaign and instrument methods with few customers or few clusters in a group."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import causal_finder as cf
from causal_finder.core.campaign import FactorialCampaign
from causal_finder.estimation import TwoStageLS
from causal_finder.estimation.iv import anderson_rubin
from causal_finder.experiments import CampaignEstimator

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


def test_whole_clusters_are_counted_in_the_sample_ratio():
    g = np.random.default_rng(2)
    f = branches(g, 10)
    f = f[(f["z"] == 1) | (f.groupby("branch").cumcount() < 12)]  # holdout branches are smaller, by chance
    plain, clustered = fit(f), fit(f, cluster="branch")
    assert plain.diagnostics["sample_ratio[a]"].status == "warn"
    check = clustered.diagnostics["sample_ratio[a]"]
    assert check.status == "pass" and check.value["holdout_share"] == 0.5 and "clusters" in check.message
    # customers who are in both groups, in different waves, are not the units that were assigned
    waves = f.assign(branch=np.arange(len(f)) % 50)
    assert "customers" in fit(waves, cluster="branch").diagnostics["sample_ratio[a]"].message


def test_few_clusters_are_named():
    g = np.random.default_rng(3)
    f = branches(g, 6)
    f["y"] += 3.0 * f["z"]
    res = fit(f, cluster="branch")
    assert res.diagnostics["clusters"].status == "warn" and res.diagnostics["clusters"].value == {
        "fewest": 6,
        "most": 6,
    }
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
    assert (hi - lo) / 2 == pytest.approx(stats.t.ppf(0.95, 11) * res.uncertainty.se)
    assert res.diagnostics["clusters"].status == "warn"
    plain = TwoStageLS("z", covariates=(), interval="wald").fit(data).estimate()
    assert "clusters" not in plain.diagnostics
