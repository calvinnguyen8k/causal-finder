"""Cases found when agents and simulators were checked before release 0.5.0."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import causal_finder as cf
from causal_finder.agents import (
    AnyTreatedNeighbour,
    Bernoulli,
    ClusterRandomization,
    CompleteRandomization,
    ExposureRegression,
    FractionTreatedNeighbours,
    HajekExposure,
    NetworkDynamics,
    barabasi_albert,
    erdos_renyi,
    grid,
    stochastic_block,
    watts_strogatz,
)
from causal_finder.simulate import (
    SCM,
    Additive,
    Categorical,
    Custom,
    Gaussian,
    Linear,
    TemporalSCM,
    Threshold,
    simulate,
)
from causal_finder.simulate import Bernoulli as Coin

pytestmark = pytest.mark.filterwarnings("ignore::causal_finder.core.exceptions.AssumptionWarning")


def network_data(adj, t, y):
    return cf.CausalData(pd.DataFrame({"t": t, "y": y}), treatment="t", outcome="y", network=adj)


def shares(adj, t):
    deg = np.asarray(adj.sum(axis=1)).ravel()
    return np.asarray(adj @ t).ravel() / np.maximum(deg, 1)


# ---------------------------------------------------------------------- effects the data do not identify
@pytest.mark.parametrize("treated", [0, 1])
def test_regression_gives_no_effect_when_everyone_is_treated_alike(treated):
    adj = erdos_renyi(120, mean_degree=4, random_state=0)
    t = np.full(120, treated)
    y = np.random.default_rng(0).normal(size=120)
    reg = ExposureRegression().fit(network_data(adj, t, y))
    res = reg.estimate()
    assert res.estimate.isna().all() and res.uncertainty.se.isna().all()
    assert res.diagnostics["identification"].status.value == "fail"
    assert np.isnan(reg.coefficients().loc["treated", "coef"])


def test_closed_clusters_identify_only_everyone_against_nobody():
    adj, blocks = stochastic_block([4] * 40, 1.0, 0.0, random_state=0)
    design = ClusterRandomization(clusters=blocks, p=0.5)
    t = np.asarray(design.draw(0).treatment)
    y = 1 + 2 * t + shares(adj, t) + 0.1 * np.random.default_rng(0).normal(size=160)
    reg = ExposureRegression(design).fit(network_data(adj, t, y))
    half = reg.estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0))
    assert half.estimate.isna().all() and "direct" in half.diagnostics["identification"].message
    full = reg.estimate(cf.NetworkEffects("t", "y", saturation=1.0, baseline=0.0))
    assert full.estimate[["direct", "spillover"]].isna().all()
    assert full.estimate["total"] == pytest.approx(3.0, abs=4 * full.uncertainty.se["total"])
    assert 0 < full.uncertainty.se["total"] < 0.1


@pytest.mark.parametrize("sizes", [[4] * 40, [3, 4, 5, 6] * 10])
def test_weighting_gives_no_effect_for_exposures_the_design_cannot_produce(sizes):
    adj, blocks = stochastic_block(sizes, 1.0, 0.0, random_state=0)
    design = ClusterRandomization(clusters=blocks, p=0.5)
    t = np.asarray(design.draw(0).treatment)
    y = 1 + 2 * t + shares(adj, t) + 0.1 * np.random.default_rng(0).normal(size=len(t))
    est = HajekExposure(design, n_draws=1000).fit(network_data(adj, t, y))
    half = est.estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0))
    assert half.estimate.isna().all()  # total was 3.0 with error 0.01, for a true 2.5
    assert "total" in half.diagnostics["network_overlap"].message
    full = est.estimate(cf.NetworkEffects("t", "y", saturation=1.0, baseline=0.0))
    assert full.estimate["total"] == pytest.approx(3.0, abs=4 * full.uncertainty.se["total"])


def test_one_cluster_that_alone_identifies_an_effect_gives_no_standard_error():
    adj, blocks = stochastic_block([4] * 40, 1.0, 0.0, random_state=0)
    t = (np.arange(160) // 4 % 2).astype(int)
    t[:4] = [0, 1, 0, 1]  # the only cluster where own treatment and the neighbours' share differ
    y = 1 + 2 * t + shares(adj, t) + 0.1 * np.random.default_rng(0).normal(size=160)

    class Mixed(Bernoulli):
        def blocks(self):
            return blocks

    res = ExposureRegression(Mixed(n=160, p=0.5)).fit(network_data(adj, t, y)).estimate()
    assert np.isfinite(res.estimate["direct"]) and np.isnan(res.uncertainty.se["direct"])
    assert "one cluster alone carries direct" in res.diagnostics["variance"].message


def test_one_treated_cluster_is_named_as_the_reason_for_no_standard_error():
    adj, blocks = stochastic_block([5] * 30, 1.0, 0.0, random_state=0)
    t = (blocks == 0).astype(int)
    data = network_data(adj, t, t + np.random.default_rng(0).normal(size=150))
    design = ClusterRandomization(clusters=blocks, p=0.5)
    q = cf.NetworkEffects("t", "y", saturation=1.0, baseline=0.0)
    for est in (HajekExposure(design, n_draws=300), ExposureRegression(design)):
        res = est.fit(data).estimate(q)
        assert np.isfinite(res.estimate["total"]) and np.isnan(res.uncertainty.se["total"])
        check = res.diagnostics["variance"]
        assert check.status.value == "warn" and "total" in check.message.split("carries")[1]


@pytest.mark.parametrize("network", ["star", "complete"])
def test_no_standard_error_when_every_unit_depends_on_every_other(network):
    n = 60
    adj = np.zeros((n, n)) if network == "star" else 1 - np.eye(n)
    if network == "star":
        adj[0, 1:] = adj[1:, 0] = 1
    design = Bernoulli(n=n, p=0.5)
    rng = np.random.default_rng(0)
    t = np.asarray(design.draw(0).treatment)
    data = network_data(sparse.csr_matrix(adj), t, t + rng.normal(size=n))
    res = HajekExposure(design, exposure=FractionTreatedNeighbours(bins=1)).fit(data).estimate()
    assert np.isfinite(res.estimate["direct"]) and np.isnan(res.uncertainty.se["direct"])  # was about 1e-16
    assert "no standard error" in res.diagnostics["variance"].message


def test_no_tiny_errors_by_chance_in_dense_networks():
    # the dependency-graph variance is often negative or near 0 here
    adj, design = erdos_renyi(100, mean_degree=8, random_state=0), Bernoulli(n=100, p=0.5)
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.25)
    for est in (HajekExposure(design), ExposureRegression(design)):
        ses = []
        for r in range(100):
            t = np.asarray(design.draw(r).treatment)
            y = t + shares(adj, t) + np.random.default_rng(r).normal(size=100)
            ses.append(est.fit(network_data(adj, t, y)).estimate(q).uncertainty.se)
        ses = pd.DataFrame(ses)
        assert (ses.min() > 0.3 * ses.median()).all()  # was down to 3% of the median


def test_untreated_units_that_all_look_alike_say_nothing_about_spillover():
    n, design = 60, Bernoulli(n=60, p=0.5)
    adj = sparse.csr_matrix(1 - np.eye(n))
    t = np.asarray(design.draw(0).treatment)
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.25)
    data = network_data(adj, t, t + shares(adj, t) + np.random.default_rng(0).normal(size=n))
    res = HajekExposure(design).fit(data).estimate(q)
    assert np.isnan(res.estimate["spillover"]) and np.isnan(res.uncertainty.se["spillover"])  # was 0 with error 0
    assert res.diagnostics["network_overlap"].status.value == "fail"
    alone = network_data(sparse.csr_matrix((n, n)), t, t + np.random.default_rng(0).normal(size=n))
    res = HajekExposure(design).fit(alone).estimate(q)
    assert res.estimate["spillover"] == 0 and res.diagnostics["network_overlap"].status.value == "pass"


def test_a_rare_exposure_that_is_present_is_not_called_missing():
    ring = watts_strogatz(1000, 4, 0.0, 0)
    design = Bernoulli(n=1000, p=0.5)
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0)
    est = HajekExposure(design)
    for r in range(20):
        t = np.asarray(design.draw(r).treatment)
        res = est.fit(network_data(ring, t, t + np.random.default_rng(r).normal(size=1000))).estimate(q)
        assert res.diagnostics["network_overlap"].status.value == "pass"  # the sample size check warns instead


def test_a_baseline_nobody_has_is_not_estimated():
    ring = watts_strogatz(1000, 12, 0.0, 0)
    design = Bernoulli(n=1000, p=0.5)
    t = np.asarray(design.draw(0).treatment)
    y = t + 3.0 * (shares(ring, t) > 0) + np.random.default_rng(0).normal(size=1000)
    est = HajekExposure(design, exposure=AnyTreatedNeighbour()).fit(network_data(ring, t, y))
    res = est.estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.05))
    assert res.estimate["direct"] == pytest.approx(1.0, abs=4 * res.uncertainty.se["direct"])
    assert res.estimate[["spillover", "total", "overall"]].isna().all()  # total was 0.9 for a true 2.6
    check = res.diagnostics["network_overlap"]
    assert check.status.value == "fail" and "total" in check.message
    res = est.estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.4))  # nearly everyone has one there too
    assert res.estimate["total"] == pytest.approx(1.0, abs=4 * res.uncertainty.se["total"])
    assert np.isnan(res.estimate["spillover"])


def test_no_standard_error_for_a_mean_of_one_unit():
    n = 100
    t = np.zeros(n, dtype=int)
    t[0] = 1
    y = np.random.default_rng(0).normal(size=n)
    data = network_data(sparse.csr_matrix((n, n)), t, y)
    for est in (HajekExposure(CompleteRandomization(n=n, n_treated=1)), ExposureRegression()):
        res = est.fit(data).estimate()
        assert np.isfinite(res.estimate["direct"]) and np.isnan(res.uncertainty.se["direct"])  # was about 0.1


@pytest.mark.parametrize("network", ["40 units", "scale free", "dense"])
def test_intervals_cover_in_small_and_dense_networks(network):
    adj = {
        "40 units": lambda: erdos_renyi(40, mean_degree=4, random_state=0),
        "scale free": lambda: barabasi_albert(300, 2, 0),
        "dense": lambda: erdos_renyi(300, mean_degree=10, random_state=0),
    }[network]()
    n = adj.shape[0]
    design = Bernoulli(n=n, p=0.5)
    base = np.random.default_rng(5).normal(size=n)
    has = np.mean(np.asarray(adj.sum(axis=1)).ravel() > 0)
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.25)
    truth = np.array([1, 0.25 * has, 1 + 0.25 * has, 0.25 * (1 + has)])
    for est in (HajekExposure(design), ExposureRegression(design)):
        hits = []
        for r in range(150):
            t = np.asarray(design.draw(r).treatment)
            res = est.fit(network_data(adj, t, base + t + shares(adj, t))).estimate(q)
            half = 1.96 * res.uncertainty.se.to_numpy()
            hits.append(np.where(np.isfinite(half), np.abs(res.estimate.to_numpy() - truth) <= half, True))
        # before the correction as low as 74%; the binomial sd of 150 tests at 95% is 1.8 points
        assert (np.mean(hits, axis=0) > 0.89).all(), (type(est).__name__, np.mean(hits, axis=0))


def test_the_correction_for_shared_neighbours_never_narrows():
    design = Bernoulli(n=40, p=0.1)
    adj = erdos_renyi(40, mean_degree=4, random_state=0)
    est, largest = HajekExposure(design), 0.0
    for r in range(30):
        t = np.asarray(design.draw(r).treatment)
        est.fit(network_data(adj, t, t + np.random.default_rng(r).normal(size=40)))
        infos = {(1, s): est._mean(1, s)[2] for s in (0.5, 0.25)}
        if all("weights" in i for i in infos.values()):
            largest = max(largest, est._residual_share({(1, 0.5): 1.0, (1, 0.25): -1.0}, infos, est.dep_))
    assert largest > 1  # the case exists: the same units with opposite signs
    psi = np.full(40, 0.1)
    assert est._unit_se(psi, largest, 1.0) >= est._unit_se(psi, 1.0, 1.0)


# ---------------------------------------------------------------------- other cases in agents
def test_probabilities_are_not_reused_for_another_design_or_network():
    n = 200
    rng = np.random.default_rng(0)
    path = sparse.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tocsr()
    t = rng.integers(0, 2, n)
    y = rng.normal(size=n)
    est = HajekExposure(Bernoulli(n=n, p=0.5))
    est.fit(network_data(path, t, y))
    est.design = Bernoulli(n=n, p=0.3)
    again = est.fit(network_data(path, t, y)).estimate()
    fresh = HajekExposure(Bernoulli(n=n, p=0.3)).fit(network_data(path, t, y)).estimate()
    pd.testing.assert_series_equal(again.estimate, fresh.estimate)


@pytest.mark.parametrize("clustered", [False, True])
def test_an_outcome_far_from_zero_keeps_its_digits(clustered):
    adj, blocks = stochastic_block([10] * 30, 0.4, 0.05, random_state=0)
    design = ClusterRandomization(clusters=blocks, p=0.5) if clustered else Bernoulli(n=300, p=0.5)
    t = np.asarray(design.draw(0).treatment)
    y = np.round(t + np.random.default_rng(0).normal(size=300), 2)
    q = cf.NetworkEffects("t", "y", saturation=1.0, baseline=0.0)
    for est in (HajekExposure(design, n_draws=300), ExposureRegression(design)):
        near = est.fit(network_data(adj, t, y)).estimate(q)
        far = est.fit(network_data(adj, t, y + 1e10)).estimate(q)
        assert far.estimate.to_numpy() == pytest.approx(near.estimate.to_numpy(), abs=1e-4, nan_ok=True)
        se = near.uncertainty.se.to_numpy()
        assert far.uncertainty.se.to_numpy() == pytest.approx(se, rel=1e-3, nan_ok=True)


def test_a_share_on_an_edge_goes_to_the_level_above():
    level = FractionTreatedNeighbours(bins=5).level(np.array([1, 2, 3, 4, 5]), np.full(5, 5))
    assert level.tolist() == [1, 2, 3, 4, 4]  # 3 of 5 was put below the edge 0.6


def test_dynamics_reject_a_treatment_that_is_not_0_or_1():
    dyn = NetworkDynamics(grid(4), lambda c: {"a": c.state["a"] + c.treatment}, {"a": 0.0}, steps=1)
    with pytest.raises(ValueError, match="0/1"):
        dyn.run([0.7, 0, 1, 0])
    with pytest.raises(ValueError, match="0/1"):
        dyn.data([0.7, 0, 1, 0], outcome="a")


def test_two_noise_names_with_the_same_draws_are_an_error():
    def update(ctx):
        return {"a": ctx.noise("e1") - ctx.noise("F2")}

    with pytest.raises(ValueError, match="rename"):
        NetworkDynamics(grid(4), update, {"a": 0.0}, steps=1).run([0, 1, 0, 1])


# ---------------------------------------------------------------------- simulators
def test_models_that_share_a_mechanism_keep_their_own_levels():
    spend = Linear({"segment": {"b": 10.0}}, noise=Gaussian(0.0))
    first = SCM({"segment": Categorical(["a", "b"]), "spend": spend})
    before = first.do(segment="b").sample(3, 0)["spend"]
    second = first.replace("segment", Categorical(["b", "a"]))
    for model in (first, second):  # building the second one used to change the first
        assert model.do(segment="b").sample(3, 0)["spend"].tolist() == before.tolist() == [10.0] * 3
    TemporalSCM({"segment": Categorical(["b", "a"]), "spend": spend})
    assert first.do(segment="b").sample(3, 0)["spend"].tolist() == [10.0] * 3


def test_truth_with_a_random_policy_matches_the_data():
    n = 5_000
    scm = SCM(
        {
            "z": Linear(),
            "x": Linear({"z": 1.0}),
            "t": Threshold({"x": 2.0}),
            "y": Additive(lambda pa: pa["t"] * pa["x"], ["t", "x"], noise=Gaussian(0.1)),
        }
    ).policy("x", lambda pa, rng: rng.normal(size=len(pa["z"])), parents=["z"])
    ds = simulate(scm, n, random_state=0, treatment="t", outcome="y")
    f = ds.full
    po = ds.truth.potential_outcomes("t", "y")
    assert np.where(f["t"] == 1, po[1], po[0]) == pytest.approx(f["y"].to_numpy())  # differed by up to 6
    att = f.loc[f["t"] == 1, "x"].mean()
    assert ds.truth.ate(cf.ATE("t", "y", population="treated")) == pytest.approx(att)
    big = ds.truth.ate(cf.ATE("t", "y", population="treated", scope="superpopulation"))
    assert big == pytest.approx(att, abs=0.05)  # was 0


def test_a_policy_draws_the_same_values_whatever_else_is_set():
    def coin(pa, rng):
        return rng.normal(size=100)

    scm = SCM({"a": Linear(), "b": Linear(), "y": Linear({"a": 1.0, "b": 1.0})}).policy("a", coin).policy("b", coin)
    noise = scm.sample_noise(100, 0)
    both, one = scm.evaluate(noise, 3), scm.do(a=0.0).evaluate(noise, 3)
    assert np.array_equal(both["b"], one["b"]) and not np.array_equal(both["a"], both["b"])


def test_one_number_for_a_categorical_parent_is_an_error():
    with pytest.raises(ValueError, match="one coefficient per level"):
        SCM({"t": Categorical([10, 20, 30]), "y": Linear({"t": 1.0})})  # used 0, 1, 2 for 10, 20, 30
    SCM({"t": Categorical([0, 1, 2]), "y": Linear({"t": 1.0})})


def test_a_binary_variable_is_set_to_0_or_1():
    scm = SCM({"t": Coin(0.5), "y": Linear({"t": 1.0})})
    with pytest.raises(ValueError, match="binary"):
        scm.do(t=0.5)
    assert scm.do(t=np.array([0, 1, True])).sample(3, 0)["t"].tolist() == [0, 1, 1]
    labels = Custom(lambda pa, u: np.where(u > 0, "yes", "no"), [], Gaussian(), kind="binary", levels=("no", "yes"))
    named = SCM({"t": labels, "y": Additive(lambda pa: 3.0 * (pa["t"] == "yes"), ["t"])})
    ds = simulate(named, 50, random_state=0, treatment="t", outcome="y")
    assert ds.truth.ate(cf.ATE("t", "y", contrast=("yes", "no"))) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="no and yes"):
        named.do(t="maybe")
    noise = scm.sample_noise(3, 0)
    held = scm.cut("t", "y", 0.5).evaluate(noise)["y"] - scm.cut("t", "y", 0).evaluate(noise)["y"]
    assert held == pytest.approx([0.5] * 3)  # y sees t held at its mean; t itself is not set


def test_grid_width_is_positive():
    with pytest.raises(ValueError, match="width"):
        grid(5, width=0)
