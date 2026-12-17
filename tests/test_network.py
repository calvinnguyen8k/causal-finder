import numpy as np
import pytest
from scipy import sparse

import causal_finder as cf
from causal_finder.simulate import Bernoulli, Gaussian, Linear, NeighbourMean, NetworkSCM, simulate


def ring(n):
    return sparse.diags([np.ones(n - 1), np.ones(n - 1), [1.0], [1.0]], [-1, 1, n - 1, -(n - 1)]).tocsr()


def world(adj, direct=1.0, spill=2.0):
    return NetworkSCM(
        {
            "t": Bernoulli(0.5),
            "share": NeighbourMean("t", adj),
            "y": Linear({"t": direct, "share": spill}, noise=Gaussian(1.0)),
        },
        adj,
    )


def test_exposure_is_the_share_of_treated_neighbours():
    adj = ring(6)
    scm = world(adj)
    v = scm.do(t=np.array([1, 0, 0, 0, 0, 0])).evaluate(scm.sample_noise(random_state=0))
    assert np.allclose(v["share"], [0, 0.5, 0, 0, 0, 0.5])  # own treatment never counts


def test_self_loops_rejected():
    with pytest.raises(ValueError):
        NeighbourMean("t", sparse.eye(3))


def test_network_effects_truth_linear():
    n = 300
    ds = simulate(world(ring(n), direct=1.0, spill=2.0), n, random_state=1, treatment="t", outcome="y")
    eff = ds.truth.answer(cf.NetworkEffects("t", "y", saturation=0.4, n_draws=50))
    assert eff["direct"] == pytest.approx(1.0)
    assert eff["spillover"] == pytest.approx(2.0 * 0.4, abs=0.05)
    assert eff["total"] == pytest.approx(1.0 + 0.8, abs=0.05)
    assert eff["overall"] == pytest.approx(0.4 * 1.0 + 0.8, abs=0.05)


def test_zero_spillover_world_has_zero_spillover():
    n = 200
    ds = simulate(world(ring(n), spill=0.0), n, random_state=2)
    eff = ds.truth.answer(cf.NetworkEffects("t", "y", saturation=0.7, n_draws=20))
    assert eff["spillover"] == pytest.approx(0.0, abs=1e-12)


def test_isolated_units_get_no_spillover():
    adj = sparse.csr_matrix((4, 4))
    ds = simulate(world(adj), 4, random_state=0)
    eff = ds.truth.answer(cf.NetworkEffects("t", "y", saturation=0.5, n_draws=20))
    assert eff["spillover"] == pytest.approx(0.0)


def test_network_world_is_a_fixed_population():
    n = 50
    ds = simulate(world(ring(n)), n, random_state=3)
    with pytest.raises(ValueError):
        ds.split(0.5)
    with pytest.raises(ValueError):
        ds.truth.answer(cf.ATE("t", "y", scope="superpopulation"))
    assert ds.data.network is not None and ds.data.network.shape == (n, n)


def test_treatment_is_never_changed_downstream():
    """Treatment drawn by the design stays as drawn: nothing in the model writes to it."""
    n = 100
    scm = world(ring(n))
    noise = scm.sample_noise(random_state=4)
    assign = (np.random.default_rng(0).random(n) < 0.3).astype(int)
    v = scm.do(t=assign).evaluate(noise)
    assert np.array_equal(v["t"], assign)
