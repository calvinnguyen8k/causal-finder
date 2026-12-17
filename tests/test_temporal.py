import numpy as np
import pytest

import causal_finder as cf
from causal_finder.core.exceptions import GraphError
from causal_finder.simulate import Gaussian, Linear, TemporalSCM


def ar_model(phi=0.8, beta=1.0):
    return TemporalSCM(
        {
            "x": Linear({}, noise=Gaussian(1.0)),
            "y": Linear({"y[t-1]": phi, "x": beta}, noise=Gaussian(1.0)),
        },
        init={"y": 0.0},
    )


def test_lag_structure():
    m = ar_model()
    assert m.graph.parents("y") == [("x", 0), ("y", 1)]
    with pytest.raises(GraphError):
        TemporalSCM({"a": Linear({"b": 1.0}), "b": Linear({"a": 1.0})})


def test_intervention_effect_decays_geometrically():
    """A one-off shift in x at step 5 moves y by beta * phi^k at step 5 + k, for every unit."""
    m = ar_model(phi=0.8, beta=1.0)
    ds = m.simulate(n=200, n_steps=20, random_state=0)
    base = cf.Scenario("base")
    noise = ds._noise
    x5 = ds.factual["x"][5]
    pulse = cf.Scenario("pulse").at(5, x=x5 + 1.0).at(6, x=None)
    eff = ds.scenario_effect(pulse, base, "y")
    expected = np.array([0.0] * 5 + [0.8**k for k in range(15)])
    assert np.allclose(eff, expected)
    assert noise["n"] == 200


def test_scenario_holds_until_released():
    m = ar_model()
    ds = m.simulate(n=10, n_steps=6, random_state=1)
    x = ds.trajectory(cf.Scenario("hold").at(2, x=3.0), "x")
    assert np.allclose(x[2:], 3.0)
    x2 = ds.trajectory(cf.Scenario("release").at(2, x=3.0).at(4, x=None), "x")
    assert np.allclose(x2[2:4], 3.0) and np.allclose(x2[4:], ds.factual["x"][4:])


def test_consistency_and_long_frame():
    m = ar_model()
    ds = m.simulate(n=30, n_steps=8, random_state=2)
    same = ds.trajectory(None)
    for k in same:
        assert np.array_equal(same[k], ds.factual[k])
    assert set(ds.frame.columns) == {"unit", "time", "x", "y"} and len(ds.frame) == 240


def test_pre_history_is_used():
    m = TemporalSCM({"y": Linear({"y[t-2]": 1.0}, noise=Gaussian(0.0))}, init={"y": 5.0})
    ds = m.simulate(n=3, n_steps=4, random_state=0)
    assert np.allclose(ds.factual["y"], 5.0)


def test_scenario_outside_horizon():
    ds = ar_model().simulate(n=3, n_steps=4, random_state=0)
    with pytest.raises(ValueError):
        ds.trajectory(cf.Scenario("late").at(10, x=1.0))
