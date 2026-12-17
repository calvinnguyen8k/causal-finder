"""Agent dynamics: the treatment-freeze invariant, exact effects with contagion, and estimators under contagion.

causalsim's agent audit: the default update rule moved every state toward
the neighbours' values, the treatment included, so treatments drifted until
the control group vanished. Here the treatment cannot be written (property
test) and effects are computed by flipping one agent at a time on common
random numbers.
"""

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import causal_finder as cf
from causal_finder.agents import (
    Bernoulli,
    ExposureRegression,
    HajekExposure,
    NetworkDynamics,
    TreatmentWriteError,
    contagion_world,
    erdos_renyi,
    watts_strogatz,
)

EFFECTS = ["direct", "spillover", "total", "overall"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ---------------------------------------------------------------------- freeze invariant
RULES = ["honest", "return_treatment", "write_treatment", "write_state", "drift_everything"]


def _rule(kind, coef):
    def update(ctx):
        y = ctx.state["y"]
        if kind == "return_treatment":
            return {"y": y, "treated": ctx.neighbour_mean(ctx.treatment)}
        if kind == "write_treatment":
            ctx.treatment[0, 0] = 1 - ctx.treatment[0, 0]
        if kind == "write_state":
            y[0, 0] = 99.0
        if kind == "drift_everything":  # causalsim's old default: everything moves toward the neighbours
            return {k: 0.5 * v + 0.5 * ctx.neighbour_mean(v) for k, v in {"y": y, "treated": ctx.treatment}.items()}
        return {"y": coef * y + ctx.treatment + 0.3 * ctx.neighbour_mean(y) + ctx.noise("y")}

    return update


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(2, 40),
    deg=st.floats(0.0, 5.0),
    seed=st.integers(0, 10_000),
    batch=st.integers(1, 4),
    kind=st.sampled_from(RULES),
    coef=st.floats(-0.9, 0.9),
)
def test_audit_treatment_is_frozen_under_any_rule(n, deg, seed, batch, kind, coef):
    adj = erdos_renyi(n, p=min(1.0, deg / max(n - 1, 1)), random_state=seed)
    dyn = NetworkDynamics(adj, _rule(kind, coef), init={"y": 0.0}, steps=3, random_state=seed)
    T = (np.random.default_rng(seed).random((n, batch)) < 0.5).astype(np.int64)
    before = T.copy()
    if kind in ("return_treatment", "drift_everything"):
        with pytest.raises(TreatmentWriteError):
            dyn.run(T)
    elif kind in ("write_treatment", "write_state"):
        with pytest.raises(ValueError):
            dyn.run(T)
    else:
        out = dyn.run(T)
        assert out["y"].shape == (n, batch) and np.isfinite(out["y"]).all()
        data = dyn.data(T[:, 0], "y")
        assert np.array_equal(data.frame["treated"].to_numpy(), before[:, 0])
    assert np.array_equal(T, before)  # the caller's assignment is untouched whatever the rule did


def test_treatment_cannot_be_a_state_and_names_are_checked():
    adj = watts_strogatz(20, 4, 0.0)
    with pytest.raises(TreatmentWriteError):
        NetworkDynamics(adj, lambda ctx: {}, init={"treated": 0.0})
    with pytest.raises(ValueError, match="exactly the states"):
        NetworkDynamics(adj, lambda ctx: {"z": ctx.state["y"]}, init={"y": 0.0}).run(np.zeros(20))
    with pytest.raises(ValueError, match="0/1"):
        NetworkDynamics(adj, lambda ctx: {"y": ctx.state["y"]}, init={"y": 0.0}).run(np.full(20, 2))


def test_common_random_numbers_across_runs_and_batches():
    adj = watts_strogatz(200, 4, 0.1, random_state=0)
    w = contagion_world(adj, contagion=0.4, random_state=3)
    a = (np.random.default_rng(0).random(200) < 0.5).astype(int)
    b = 1 - a
    single_a, single_b = w.run(a)["activity"], w.run(b)["activity"]
    both = w.run(np.column_stack([a, b]))["activity"]
    assert np.array_equal(single_a, w.run(a)["activity"])
    assert np.allclose(both[:, 0], single_a) and np.allclose(both[:, 1], single_b)
    hist = w.run(a, record=True)["activity"]
    assert hist.shape == (w.steps + 1, 200) and np.allclose(hist[-1], single_a)


# ---------------------------------------------------------------------- exact effects
def test_effects_without_contagion_match_closed_form():
    adj = watts_strogatz(300, 4, 0.0)  # every agent has 4 neighbours
    w = contagion_world(adj, direct=1.0, spillover=2.0, contagion=0.0, rate=0.5, steps=6, random_state=1)
    f = 1 - 0.5**6
    q = cf.NetworkEffects("treated", "activity", saturation=0.6, baseline=0.2, n_draws=300)
    t = w.network_effects(q)
    assert t["direct"] == pytest.approx(f * 1.0, abs=1e-10)  # exact for every agent and draw
    assert t["spillover"] == pytest.approx(f * 2.0 * (0.6 - 0.2), abs=0.02)
    assert t["total"] == pytest.approx(t["direct"] + t["spillover"], abs=1e-10)
    assert t["overall"] == pytest.approx(f * (0.6 - 0.2) * (1.0 + 2.0), abs=0.02)


def test_effects_by_flips_equal_brute_force_with_contagion():
    adj = erdos_renyi(12, mean_degree=3, random_state=4)
    w = contagion_world(adj, direct=1.0, spillover=1.5, contagion=0.6, steps=5, random_state=2)
    q = cf.NetworkEffects("treated", "activity", saturation=0.5, baseline=0.0, n_draws=4)
    fast = w.network_effects(q, random_state=7, chunk=5)
    rng = np.random.default_rng(7)
    draws = [(rng.random(12) < 0.5).astype(int) for _ in range(4)]

    def y(a):
        return w.run(a)["activity"]

    def own(a, t):
        out = np.empty(12)
        for i in range(12):
            b = a.copy()
            b[i] = t
            out[i] = y(b)[i]
        return out.mean()

    y1s = np.mean([own(a, 1) for a in draws])
    y0s = np.mean([own(a, 0) for a in draws])
    y0b = own(np.zeros(12, dtype=int), 0)
    assert fast["direct"] == pytest.approx(y1s - y0s, abs=1e-12)
    assert fast["spillover"] == pytest.approx(y0s - y0b, abs=1e-12)
    assert fast["overall"] == pytest.approx(np.mean([y(a).mean() for a in draws]) - y(np.zeros(12, dtype=int)).mean())


# ---------------------------------------------------------------------- estimators on dynamics
@pytest.fixture(scope="module")
def ws():
    return watts_strogatz(1000, 4, 0.1, random_state=0)


def _estimates(world, design, q, est, seeds):
    return np.array(
        [
            est.fit(world.data(np.asarray(design.draw(s).treatment), "activity")).estimate(q).estimate.to_numpy()
            for s in seeds
        ]
    )


def test_estimators_recover_dynamic_effects_without_contagion(ws):
    w = contagion_world(ws, direct=1.0, spillover=1.0, contagion=0.0, random_state=1)
    q = cf.NetworkEffects("treated", "activity", saturation=0.5, baseline=0.25, n_draws=10)
    truth = np.array([w.network_effects(q)[k] for k in EFFECTS])
    design = Bernoulli(n=1000, p=0.5)
    for est in (HajekExposure(design), ExposureRegression(design)):
        res = est.fit(w.data(np.asarray(design.draw(5).treatment), "activity")).estimate(q)
        z = np.abs(res.estimate.to_numpy() - truth) / res.uncertainty.se.to_numpy()
        assert np.all(z < 4), (type(est).__name__, res.table(), truth)


def test_contagion_biases_one_hop_spillover(ws):
    """A documented failure mode: with contagion, spillover reaches beyond neighbours and is underestimated."""
    w = contagion_world(ws, direct=1.0, spillover=1.0, contagion=0.5, random_state=1)
    q = cf.NetworkEffects("treated", "activity", saturation=0.5, baseline=0.25, n_draws=10)
    truth = w.network_effects(q)
    design = Bernoulli(n=1000, p=0.5)
    est = _estimates(w, design, q, HajekExposure(design), range(25)).mean(axis=0)
    assert abs(est[0] - truth["direct"]) < 0.05  # the direct effect survives
    assert truth["spillover"] - est[1] > 0.08  # about -0.13 against a true 0.59 in this world


@pytest.mark.slow
def test_dynamic_effect_intervals_cover_without_contagion(ws):
    w = contagion_world(ws, direct=1.0, spillover=1.0, contagion=0.0, random_state=1)
    q = cf.NetworkEffects("treated", "activity", saturation=0.5, baseline=0.25, n_draws=20)
    truth = np.array([w.network_effects(q)[k] for k in EFFECTS])
    design = Bernoulli(n=1000, p=0.5)
    for est in (HajekExposure(design), ExposureRegression(design)):
        hits = []
        for s in range(200):
            res = est.fit(w.data(np.asarray(design.draw(100 + s).treatment), "activity")).estimate(q)
            t = res.table(0.9)
            hits.append((t["lo"].to_numpy() <= truth) & (truth <= t["hi"].to_numpy()))
        cov = np.mean(hits, axis=0)
        assert np.all((cov >= 0.82) & (cov <= 0.97)), (type(est).__name__, cov)
