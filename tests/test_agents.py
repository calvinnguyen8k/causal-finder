"""Designs, exposure mappings and network-effect estimators against known truth.

Worlds are NetworkSCMs with fixed units and noise; a design is re-drawn and
the effects are re-estimated, so coverage is over the design (design-based),
against the true Hudgens-Halloran effects of that population.

causalsim's agent audit found (1) treatments drifting toward neighbours'
values until the control group vanished, (2) direct and spillover effects
mixed in one comparison, (3) "random" and "small-world" networks built as
directed graphs, and (4) a grid that only worked for square numbers. Each has
a regression test here (marked "audit").
"""

import warnings

import networkx as nx
import numpy as np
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
    NeighbourCount,
    TwoStageSaturation,
    barabasi_albert,
    erdos_renyi,
    grid,
    stochastic_block,
    watts_strogatz,
)
from causal_finder.simulate import Bernoulli as Coin
from causal_finder.simulate import Custom, Gaussian, Linear, NeighbourMean, NetworkSCM, simulate
from causal_finder.simulate.networks import check_undirected

EFFECTS = ["direct", "spillover", "total", "overall"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def network_world(adj, direct=1.0, spill=2.0, nonlinear=False, seed=1):
    if nonlinear:
        y = Custom(
            lambda pa, u: pa["t"] * (1 + pa["x"]) + spill * np.sqrt(pa["share"]) + pa["x"] + u,
            parents=("t", "share", "x"),
            noise=Gaussian(1.0),
        )
    else:
        y = Linear({"t": direct, "share": spill, "x": 1.0}, noise=Gaussian(1.0))
    scm = NetworkSCM(
        {"x": Linear({}, noise=Gaussian(1.0)), "t": Coin(0.5), "share": NeighbourMean("t", adj), "y": y}, adj
    )
    return simulate(scm, adj.shape[0], random_state=seed, treatment="t", outcome="y", covariates=["x"])


def truth_vector(ds, q):
    t = ds.truth.answer(q)
    return np.array([t[k] for k in EFFECTS])


def run(ds, design, q, estimator, seed):
    a = design.draw(seed)
    return estimator.fit(ds.with_assignment("t", np.asarray(a.treatment)).data).estimate(q)


@pytest.fixture(scope="module")
def ws():
    return watts_strogatz(1500, 4, 0.1, random_state=0)


@pytest.fixture(scope="module")
def sbm():
    return stochastic_block([40] * 30, p_in=0.2, p_out=0.002, random_state=0)


# ---------------------------------------------------------------------- networks
@pytest.mark.parametrize(
    "make",
    [
        lambda: erdos_renyi(300, mean_degree=5, random_state=0),
        lambda: watts_strogatz(300, 6, 0.3, random_state=0),
        lambda: barabasi_albert(300, 2, random_state=0),
        lambda: grid(300),
        lambda: stochastic_block([50, 50, 50], 0.2, 0.01, random_state=0)[0],
    ],
    ids=["erdos_renyi", "watts_strogatz", "barabasi_albert", "grid", "stochastic_block"],
)
def test_audit_networks_are_undirected_without_loops(make):
    a = make()
    check_undirected(a)
    assert (a != a.T).nnz == 0 and not a.diagonal().any()


def test_networks_match_networkx_where_deterministic():
    a = watts_strogatz(40, 4, 0.0)
    b = nx.to_scipy_sparse_array(nx.watts_strogatz_graph(40, 4, 0.0), nodelist=range(40))
    assert (a != b).nnz == 0
    g = grid(25)
    h = nx.convert_node_labels_to_integers(nx.grid_2d_graph(5, 5), ordering="sorted")
    assert (g != nx.to_scipy_sparse_array(h, nodelist=range(25))).nnz == 0
    assert barabasi_albert(400, 3, random_state=0).nnz // 2 == 3 * (400 - 3)  # as networkx: m edges per new node
    deg = np.asarray(erdos_renyi(4000, mean_degree=6, random_state=2).sum(axis=1)).ravel()
    assert deg.mean() == pytest.approx(6, abs=0.15)
    assert deg.var() == pytest.approx(6 * (1 - 6 / 3999), rel=0.1)  # binomial degrees
    assert np.asarray(watts_strogatz(500, 6, 0.5, random_state=1).sum()) == 500 * 6  # rewiring keeps edge count


def test_audit_grid_takes_any_number_of_nodes():
    for n in (1, 2, 7, 10, 50, 101):
        a = grid(n)
        assert a.shape == (n, n)
        check_undirected(a)
    assert grid(10).sum() // 2 == 13  # rows of 4, 4 and 2


def test_stochastic_block_communities():
    a, c = stochastic_block([30, 20], 1.0, 0.0, random_state=0)
    assert np.bincount(c).tolist() == [30, 20]
    assert a.sum() == 30 * 29 + 20 * 19  # complete within, nothing across


# ---------------------------------------------------------------------- designs
def test_audit_assignment_is_frozen():
    for design in (
        Bernoulli(n=50, p=0.3),
        CompleteRandomization(n=50, n_treated=10),
        ClusterRandomization(clusters=np.repeat(np.arange(10), 5), p=0.5),
        TwoStageSaturation(clusters=np.repeat(np.arange(10), 5), saturations=(0.0, 0.6)),
    ):
        a = design.draw(0)
        with pytest.raises(ValueError):
            a.treatment[0] = 1 - a.treatment[0]
        assert set(np.unique(a.treatment)) <= {0, 1}


def test_designs_draw_what_they_say():
    clusters = np.repeat(np.arange(20), 10)
    c = ClusterRandomization(clusters=clusters, p=0.5).draw(1).treatment
    assert all(len(set(c[clusters == g])) == 1 for g in range(20))
    a = CompleteRandomization(n=100, n_treated=37).draw(2).treatment
    assert a.sum() == 37
    two = TwoStageSaturation(clusters=clusters, saturations=(0.0, 0.5, 1.0), weights=(0.5, 0.25, 0.25))
    d = two.draw(3)
    assert sorted(np.round(d.cluster_saturation, 2).tolist()).count(0.0) == 10  # complete: exactly half at 0
    assert np.all(d.treatment[np.isin(clusters, np.flatnonzero(d.cluster_saturation == 0))] == 0)
    assert np.all(d.treatment[np.isin(clusters, np.flatnonzero(d.cluster_saturation == 1))] == 1)
    with pytest.raises(ValueError):
        Bernoulli(n=10, p=1.0)
    with pytest.raises(ValueError):
        TwoStageSaturation(clusters=clusters, saturations=(0.0, 1.2))


@pytest.mark.parametrize("design", [Bernoulli(n=200, p=0.3), CompleteRandomization(n=200, n_treated=60)])
def test_exact_exposure_probabilities_match_monte_carlo(design):
    adj = watts_strogatz(200, 4, 0.2, random_state=3)
    exact = design.exposure_probabilities(adj)
    mc = type(design).__mro__[1]._mc_exposure(design, adj, 20_000, 0, 1000)
    assert exact.method == "exact" and mc.method == "monte-carlo"
    D = min(exact.prob.shape[2], mc.prob.shape[2])
    assert np.abs(exact.prob[:, :, :D] - mc.prob[:, :, :D]).max() < 0.02
    assert np.allclose(exact.prob.sum(axis=(1, 2)), 1.0)


def test_monte_carlo_probabilities_have_support_and_sum_to_one():
    adj, comm = stochastic_block([20] * 10, 0.3, 0.01, random_state=0)
    tab = TwoStageSaturation(clusters=comm, saturations=(0.0, 0.5)).exposure_probabilities(adj, n_draws=4000)
    assert np.allclose(tab.prob.sum(axis=(1, 2)), 1.0, atol=0.02)  # the +1 smoothing adds a little mass
    assert tab.support.any(axis=(1, 2)).all()


# ---------------------------------------------------------------------- exposure mappings
def test_exposure_mappings_levels():
    k, d = np.array([0, 1, 2, 3, 0]), np.array([3, 3, 3, 3, 0])
    assert NeighbourCount().level(k, d).tolist() == [0, 1, 2, 3, 0]
    assert FractionTreatedNeighbours(bins=3).level(k, d).tolist() == [0, 1, 2, 2, 0]
    assert AnyTreatedNeighbour().level(k, d).tolist() == [0, 1, 1, 1, 0]
    m = FractionTreatedNeighbours(edges=[0, 0.5, 1])
    assert m.level(k, d).tolist() == [0, 0, 1, 1, 0]
    target = NeighbourCount().target(np.array([2, 0]), 0.5, 2)
    assert np.allclose(target, [[0.25, 0.5, 0.25], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        FractionTreatedNeighbours(edges=[0.1, 1])


# ---------------------------------------------------------------------- estimators against truth
CASES = {"direct only": (1.0, 0.0), "spillover only": (0.0, 2.0), "both": (1.0, 2.0)}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("estimator", ["hajek", "regression"])
def test_audit_direct_and_spillover_are_separated_bernoulli(ws, case, estimator):
    direct, spill = CASES[case]
    ds = network_world(ws, direct, spill)
    design = Bernoulli(n=ws.shape[0], p=0.5)
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0, n_draws=100)
    est = HajekExposure(design) if estimator == "hajek" else ExposureRegression(design)
    res = run(ds, design, q, est, 7)
    truth = truth_vector(ds, q)
    assert truth[0] == pytest.approx(direct) and truth[1] == pytest.approx(spill * 0.5, abs=0.02)
    z = np.abs(res.estimate.to_numpy() - truth) / res.uncertainty.se.to_numpy()
    assert np.all(z < 4), (res.table(), truth)
    if spill == 0:
        lo, hi = res.interval("spillover", 0.999)
        assert lo < 0 < hi
    if direct == 0:
        lo, hi = res.interval("direct", 0.999)
        assert lo < 0 < hi


@pytest.mark.parametrize("estimator", ["hajek", "regression"])
def test_two_stage_design_recovers_effects(sbm, estimator):
    adj, comm = sbm
    ds = network_world(adj, 1.0, 2.0)
    design = TwoStageSaturation(clusters=comm, saturations=(0.0, 0.5))
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0, n_draws=50)
    est = HajekExposure(design, n_draws=4000) if estimator == "hajek" else ExposureRegression(design)
    res = run(ds, design, q, est, 3)
    truth = truth_vector(ds, q)
    z = np.abs(res.estimate.to_numpy() - truth) / res.uncertainty.se.to_numpy()
    assert np.all(z < 4), (res.table(), truth)
    assert res.uncertainty.kind == "cluster jackknife"
    assert res.diagnostics["variance"].status.value == "pass"
    assert "spillover" in res.summary()


def test_cluster_design_total_effect(sbm):
    adj, comm = sbm
    ds = network_world(adj, 1.0, 2.0)
    design = ClusterRandomization(clusters=comm, p=0.5)
    q = cf.NetworkEffects("t", "y", saturation=1.0, baseline=0.0, n_draws=2)
    res = run(ds, design, q, HajekExposure(design, n_draws=4000), 5)
    truth = truth_vector(ds, q)
    assert truth[2] == pytest.approx(3.0, abs=0.02)  # all treated vs none: 1 + 2
    assert abs(res.estimate["total"] - truth[2]) < 4 * res.uncertainty.se["total"]
    # under whole-cluster assignment a unit is never treated while its neighbours are not
    assert res.diagnostics["network_overlap"].status.value in ("warn", "fail")


def test_rare_baseline_exposure_is_flagged(ws):
    ds = network_world(ws, 1.0, 2.0)
    design = Bernoulli(n=ws.shape[0], p=0.5)
    res = run(ds, design, cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0), HajekExposure(design), 1)
    assert res.diagnostics["effective_sample_size"].status.value == "warn"


def test_bernoulli_cannot_reach_no_treated_neighbours_on_a_dense_network():
    adj = erdos_renyi(800, mean_degree=25, random_state=0)
    ds = network_world(adj, 1.0, 2.0)
    design = Bernoulli(n=800, p=0.5)
    res = run(ds, design, cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0), HajekExposure(design), 1)
    assert res.diagnostics["effective_sample_size"].status.value == "warn" or (
        res.diagnostics["network_overlap"].status.value == "fail"
    )


def test_estimator_input_checks(sbm):
    adj, comm = sbm
    ds = network_world(adj)
    with pytest.raises(ValueError, match="design is for"):
        HajekExposure(Bernoulli(n=10, p=0.5)).fit(ds.data)
    design = ClusterRandomization(clusters=comm, p=0.5)
    with pytest.raises(ValueError, match="same treatment"):
        HajekExposure(design).fit(ds.data)  # the data's treatment was drawn unit by unit
    no_net = cf.CausalData(ds.data.frame, treatment="t", outcome="y")
    with pytest.raises(ValueError, match="network"):
        ExposureRegression().fit(no_net)
    directed = sparse.csr_matrix(np.triu(np.ones((4, 4)), 1))
    frame = ds.data.frame.iloc[:4].reset_index(drop=True)
    with pytest.raises(ValueError, match="undirected"):
        ExposureRegression().fit(cf.CausalData(frame, treatment="t", outcome="y", network=directed))
    res = ExposureRegression(design=Bernoulli(n=adj.shape[0], p=0.5)).fit(ds.data)
    with pytest.raises(TypeError):
        res.estimate(cf.ATE("t", "y"))
    assert res.coefficients().loc["treated", "coef"] == pytest.approx(1.0, abs=0.3)
    assert res.estimate().query.saturation == 0.5  # default: the design's treated share against none


def test_nonlinear_spillover_biases_the_regression_not_hajek(ws):
    ds = network_world(ws, spill=2.0, nonlinear=True)
    design = Bernoulli(n=ws.shape[0], p=0.5)
    q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.2, n_draws=100)
    truth = truth_vector(ds, q)
    h = np.mean([run(ds, design, q, HajekExposure(design), s).estimate["spillover"] for s in range(20)])
    r = np.mean([run(ds, design, q, ExposureRegression(design), s).estimate["spillover"] for s in range(20)])
    assert abs(h - truth[1]) < 0.04
    assert abs(r - truth[1]) > 0.08  # linear in the share is the wrong model here


# ---------------------------------------------------------------------- coverage (slow)
SETUPS = {
    # against baseline 0 only 1 in 16 controls has no treated neighbour (degree 4), which the ESS check flags
    "bernoulli": lambda ws, sbm: (ws, None, Bernoulli(n=ws.shape[0], p=0.5), 0.5, 0.25),
    "two-stage": lambda ws, sbm: (
        sbm[0],
        sbm[1],
        TwoStageSaturation(clusters=sbm[1], saturations=(0.0, 0.5)),
        0.5,
        0.0,
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("setup", list(SETUPS))
@pytest.mark.parametrize("case", ["direct only", "spillover only", "both", "zero spillover"])
def test_network_effect_intervals_cover(ws, sbm, setup, case):
    adj, _, design, s, b = SETUPS[setup](ws, sbm)
    direct, spill = {"zero spillover": (1.0, 0.0)}.get(case, CASES.get(case, (1.0, 0.0)))
    ds = network_world(adj, direct, spill, seed=11)
    q = cf.NetworkEffects("t", "y", saturation=s, baseline=b, n_draws=100)
    truth = truth_vector(ds, q)
    for est in (HajekExposure(design, n_draws=4000), ExposureRegression(design)):
        hits = []
        for r in range(200):
            res = run(ds, design, q, est, 1000 + r)
            lo, hi = res.table(0.9)["lo"].to_numpy(), res.table(0.9)["hi"].to_numpy()
            hits.append((lo <= truth) & (truth <= hi))
        cov = np.mean(hits, axis=0)
        # 200 draws: the binomial sd is 2.1 points; across worlds the ratio of reported to actual sd varied 0.9-1.1
        assert np.all((cov >= 0.82) & (cov <= 0.97)), (type(est).__name__, dict(zip(EFFECTS, cov, strict=True)))
