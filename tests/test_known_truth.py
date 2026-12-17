"""Known-truth checks for simulation and identification (Phase 1 "done" criteria)."""

import numpy as np
import pytest
from scipy import special

import causal_finder as cf
from causal_finder.simulate import (
    SCM,
    Linear,
    Threshold,
    linear_gaussian_scm,
    linear_total_effect,
    random_dag,
    simulate,
)


def _do_mc(scm, t, y, n, rng):
    """Monte Carlo do-sampling with independent draws per arm, and its standard error."""
    y1 = scm.do({t: 1.0}).evaluate(scm.sample_noise(n, rng))[y]
    y0 = scm.do({t: 0.0}).evaluate(scm.sample_noise(n, rng))[y]
    return y1.mean() - y0.mean(), np.sqrt(y1.var() / n + y0.var() / n)


@pytest.mark.parametrize("seed", range(6))
def test_do_sampling_matches_analytic_total_effect(seed):
    rng = np.random.default_rng(seed)
    dag = random_dag(6, 2.5, random_state=seed)
    scm = linear_gaussian_scm(dag, random_state=seed)
    pairs = [(a, b) for a in dag.nodes for b in dag.descendants(a)]
    t, y = pairs[rng.integers(len(pairs))] if pairs else (dag.nodes[0], dag.nodes[-1])
    truth = linear_total_effect(scm, t, y)
    est, se = _do_mc(scm, t, y, 40_000, rng)
    assert abs(est - truth) < 4 * se
    # the Truth object agrees exactly (common noise, linear model)
    ds = simulate(scm, 2_000, random_state=seed)
    assert ds.truth.answer(cf.ATE(t, y, (1.0, 0.0))) == pytest.approx(truth, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_adjusting_for_the_identified_set_recovers_the_effect(seed):
    """identify() + OLS on observational data from the SCM gives the analytic effect."""
    rng = np.random.default_rng(100 + seed)
    dag = random_dag(7, 3.0, random_state=100 + seed)
    hidden = [n for n in dag.nodes if rng.random() < 0.25]
    scm = SCM(linear_gaussian_scm(dag, random_state=seed).mechanisms, hidden=hidden)
    obs = [n for n in dag.nodes if n not in hidden]
    pairs = [(a, b) for a in obs for b in dag.descendants(a) if b in obs]
    if not pairs:
        pytest.skip("no observed causal pair in this graph")
    t, y = pairs[rng.integers(len(pairs))]
    try:
        ident = cf.identify(dag, t, y, hidden=hidden)
    except cf.NotIdentified:
        pytest.skip("not identified by adjustment or front-door in this graph")
    if ident.strategy != "backdoor":
        pytest.skip("front-door; estimated in Phase 3")
    df = scm.sample(30_000, rng, hidden=False)
    cols = [t, *sorted(ident.adjustment)]
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, df[y].to_numpy(), rcond=None)
    resid = df[y].to_numpy() - X @ beta
    cov = np.linalg.inv(X.T @ X) * resid.var()
    assert abs(beta[1] - linear_total_effect(scm, t, y)) < 4 * np.sqrt(cov[1, 1])


def _partial_corr(df, x, y, z):
    cols = [x, y, *z]
    prec = np.linalg.inv(np.corrcoef(df[cols].to_numpy(), rowvar=False))
    return -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])


@pytest.mark.parametrize("seed", range(4))
def test_d_separation_matches_conditional_independence(seed):
    rng = np.random.default_rng(seed)
    dag = random_dag(6, 2.0, random_state=seed)
    scm = linear_gaussian_scm(dag, coef_range=(0.6, 1.2), random_sign=False, random_state=seed)
    n = 50_000
    df = scm.sample(n, rng)
    bound = 5 / np.sqrt(n)
    connected_found, connected_total = 0, 0
    for _ in range(40):
        x, y, *rest = rng.permutation(dag.nodes).tolist()
        z = [v for v in rest if rng.random() < 0.3]
        r = abs(_partial_corr(df, x, y, z))
        if dag.d_separated(x, y, z):
            assert r < bound, f"{x} _||_ {y} | {z} in the graph but partial correlation is {r:.3f}"
        else:
            connected_total += 1
            connected_found += r > bound
    # with positive coefficients, near-cancellation is rare
    assert connected_found >= 0.9 * connected_total


def test_cate_truth_linear_interaction(rng):
    scm = SCM(
        {
            "x": Linear(),
            "t": Threshold({"x": 0.5}),
            "y": cf.simulate.Additive(lambda pa: pa["t"] * (1 + 2 * pa["x"]) + pa["x"], ["t", "x"]),
        }
    )
    ds = simulate(scm, 500, random_state=1)
    cate = ds.truth.cate(cf.CATE("t", "y", by="x"), n_mc=50)
    x = ds.full["x"].to_numpy()
    assert np.allclose(cate.to_numpy(), 1 + 2 * x)


def test_cate_truth_binary_outcome(rng):
    scm = SCM({"x": Linear(), "t": cf.simulate.Bernoulli(0.5), "y": Threshold({"t": 1.0, "x": 0.5}, intercept=-1.0)})
    ds = simulate(scm, 300, random_state=2)
    cate = ds.truth.cate(cf.CATE("t", "y", by="x"), n_mc=4000)
    x = ds.full["x"].to_numpy()
    exact = special.expit(-1 + 1 + 0.5 * x) - special.expit(-1 + 0.5 * x)
    assert np.max(np.abs(cate.to_numpy() - exact)) < 0.05


def test_cate_truth_needs_ancestral_closure():
    scm = SCM(
        {"u": Linear(), "x": Linear({"u": 1.0}), "t": cf.simulate.Bernoulli(0.5), "y": Linear({"t": 1.0, "u": 1.0})}
    )
    ds = simulate(scm, 50, random_state=0)
    with pytest.raises(ValueError, match="ancestors"):
        ds.truth.cate(cf.CATE("t", "y", by="x"))


def test_hidden_confounding_biases_naive_but_not_truth(rng):
    scm = SCM({"u": Linear(), "t": Threshold({"u": 2.0}), "y": Linear({"t": 1.0, "u": 2.0})}, hidden=["u"])
    ds = simulate(scm, 50_000, random_state=3, treatment="t", outcome="y")
    assert "u" not in ds.data.columns
    f = ds.data.frame
    naive = f[f.t == 1].y.mean() - f[f.t == 0].y.mean()
    assert ds.truth.answer(cf.ATE("t", "y")) == pytest.approx(1.0)
    assert naive > 2.0
    assert ds.truth.admg.has_edge("t", "y", "<->")


def test_att_and_superpopulation():
    scm = SCM(
        {
            "x": Linear(),
            "t": Threshold({"x": 1.5}),
            "y": cf.simulate.Additive(lambda pa: pa["t"] * (1 + pa["x"]), ["t", "x"]),
        }
    )
    ds = simulate(scm, 20_000, random_state=4)
    att = ds.truth.answer(cf.ATT("t", "y"))
    ate = ds.truth.answer(cf.ATE("t", "y"))
    assert att > ate + 0.5  # treated units have higher x and so larger effects
    sup = ds.truth.answer(cf.ATE("t", "y", scope="superpopulation"))
    assert sup == pytest.approx(1.0, abs=0.01)
    assert ate == pytest.approx(1.0, abs=4 / np.sqrt(20_000))


def test_split_truth_is_restricted_to_rows():
    ds = cf.simulate.worlds.churn(n=4_000, random_state=5)
    tr, te = ds.split(0.25, random_state=0)
    assert len(tr) + len(te) == len(ds)
    q = cf.ITE("offer", "churned_6m", ("fee_waiver", "none"))
    full = ds.truth.answer(q)
    assert te.truth.answer(q).equals(full.loc[te.data.index])
    assert not set(tr.data.index) & set(te.data.index)
