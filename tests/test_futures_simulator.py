"""ScenarioSimulator and backtests against simulated temporal worlds with exact counterfactual trajectories.

- Fitting recovers the mechanisms; identical scenarios differ by exactly zero; a scenario's effect matches
  the true effect on the same units.
- Forecast intervals reach nominal coverage of each unit's true counterfactual trajectory, with an
  intervention (a ramp) after the origin; slow: over 150 worlds, also for the mean trajectory.
- Rolling-origin backtests refit on pre-origin rows only: poisoning every later row with NaN leaves the
  forecasts unchanged.
- Declared-model backtests score anchors and count skipped ones.
"""

import warnings

import numpy as np
import pytest

import causal_finder as cf
from causal_finder.futures import TemporalSCM, backtest, rolling_backtest, rolling_origin
from causal_finder.simulate.mechanisms import Gaussian, Linear

WORLD = cf.simulate.TemporalSCM(
    {
        "x": Linear({"x[t-1]": 0.6}, intercept=0.5),
        "y": Linear({"x": 1.0, "y[t-1]": 0.5, "x[t-1]": -0.3}, noise=Gaussian(0.7)),
    }
)
T, H = 30, 8


def history(seed, n=200, steps=T + H):
    ds = WORLD.simulate(n, steps, random_state=seed)
    return ds, cf.CausalData(ds.frame[ds.frame.time < T], unit="unit", time="time")


def fit(data, **kw):
    kw.setdefault("horizon", H)
    kw.setdefault("draws", 400)
    kw.setdefault("random_state", 0)
    return cf.futures.ScenarioSimulator(WORLD.graph, **kw).fit(data)


def test_fit_recovers_the_mechanisms():
    _, data = history(0)
    sim = fit(data)
    # design order: intercept, then parents sorted by (lag, name)
    np.testing.assert_allclose(sim.coef_["x"], [0.5, 0.6], atol=0.05)
    np.testing.assert_allclose(sim.coef_["y"], [0.0, 1.0, -0.3, 0.5], atol=0.06)
    assert np.sqrt(sim.sigma2_["y"]) == pytest.approx(0.7, abs=0.03)
    assert sim.steps_ == list(range(T, T + H))


def test_common_random_numbers_and_effect_against_truth():
    ds, data = history(1)
    sim = fit(data)
    push = cf.Scenario("push").at(T + 1, x=2.0)
    a, b = sim.estimate(push), sim.estimate(cf.Scenario("push again").at(T + 1, x=2.0))
    assert all(np.all(v == 0) for v in a.contrast(b).series.values())
    effect = a.contrast(sim.estimate()).mean("y")
    assert effect[0] == 0.0  # before the intervention
    true_effect = (ds.trajectory(push, "y") - ds.trajectory(None, "y"))[T:].mean(axis=1)
    np.testing.assert_allclose(effect, true_effect, atol=0.12)


def coverage(seed):
    ds, data = history(seed)
    sim = fit(data, random_state=seed)
    scen = cf.Scenario("ramp").at(T + 2, x=cf.Ramp(3.0, over=3))
    res = sim.estimate(scen)
    truth = ds.trajectory(scen, "y")[T:]
    lo, hi = res.unit_interval("y", 0.9)
    mlo, mhi = res.interval("y", 0.9)
    tm = truth.mean(axis=1)
    return np.mean((lo <= truth) & (truth <= hi)), np.mean((mlo <= tm) & (tm <= mhi))


def test_unit_forecast_intervals_cover_the_true_counterfactual_trajectory():
    unit = np.mean([coverage(s)[0] for s in range(3)])
    assert 0.86 <= unit <= 0.94


@pytest.mark.slow
def test_coverage_over_many_worlds():
    cov = np.array([coverage(100 + s) for s in range(150)])
    assert 0.88 <= cov[:, 0].mean() <= 0.92
    assert 0.86 <= cov[:, 1].mean() <= 0.94


def test_extrapolation_is_flagged():
    _, data = history(2)
    sim = fit(data)
    with pytest.warns(cf.AssumptionWarning, match="outside the range"):
        res = sim.estimate(cf.Scenario("far").at(T, x=50.0))
    assert res.diagnostics["support"].value["x"] == 1.0
    assert sim.estimate(cf.Scenario("near").at(T, x=1.0)).diagnostics["support"].status == "pass"


def test_errors():
    ds, data = history(3, n=20)
    with pytest.raises(TypeError, match="TimeGraph"):
        cf.futures.ScenarioSimulator(cf.DAG(["x"], [])).fit(data)
    with pytest.raises(ValueError, match="unit= and time="):
        fit(cf.CausalData(ds.frame))
    f = ds.frame[ds.frame.time < T].copy()
    f.loc[f.index[5], "y"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        fit(cf.CausalData(f, unit="unit", time="time"))
    f = ds.frame[ds.frame.time < T]
    f = f[~((f.unit == 3) & (f.time == T - 1))]
    with pytest.raises(ValueError, match="last step"):
        fit(cf.CausalData(f, unit="unit", time="time"))
    sim = fit(data)
    with pytest.raises(KeyError, match="variable"):
        sim.estimate(cf.Scenario("bad").at(T, z=1.0))
    with pytest.raises(TypeError, match="Scenario"):
        sim.estimate(cf.ATE("x", "y"))


# ----------------------------------------------------------------------------- backtests
def test_rolling_origin_is_calibrated_and_uses_only_pre_origin_rows():
    ds = WORLD.simulate(150, 40, random_state=4)
    data = cf.CausalData(ds.frame, unit="unit", time="time")
    sim = cf.futures.ScenarioSimulator(WORLD.graph, draws=300, random_state=0)
    bt = rolling_origin(sim, data, origins=[25, 30, 34], horizon=5)
    assert 0.86 <= bt.coverage <= 0.94
    assert set(bt.scores["origin"]) == {25, 30, 34}
    assert bt.by_origin()["n"].tolist() == [150 * 5 * 2] * 3
    assert "Coverage" in bt.summary() and bt.to_dict()["n"] == 4500
    assert all(r.steps[0] == o for o, r in bt.forecasts.items())
    # poison every row at or after each origin: the forecasts do not change
    for o in (25, 30, 34):
        poisoned = ds.frame.copy()
        poisoned.loc[poisoned.time >= o, ["x", "y"]] = np.nan
        pdata = cf.CausalData(poisoned, unit="unit", time="time")
        bp = rolling_origin(sim, pdata, origins=[o], horizon=5)
        clean = bt.scores[bt.scores.origin == o].reset_index(drop=True)
        for col in ("predicted", "lower", "upper"):
            np.testing.assert_array_equal(bp.scores[col].to_numpy(), clean[col].to_numpy())
        assert bp.scores["observed"].isna().all() and np.isnan(bp.coverage)


def test_backtest_detects_a_wrong_model():
    # the truth has y depending on x; a graph without that edge forecasts worse and less calibrated
    ds = WORLD.simulate(150, 40, random_state=5)
    data = cf.CausalData(ds.frame, unit="unit", time="time")
    wrong = cf.TimeGraph(["x", "y"], [("x", "x", 1), ("y", "y", 1)])
    right = rolling_origin(cf.futures.ScenarioSimulator(WORLD.graph, draws=300, random_state=0), data, [30], 5)
    bad = rolling_origin(cf.futures.ScenarioSimulator(wrong, draws=300, random_state=0), data, [30], 5, variables=["y"])
    good_y = right.scores[right.scores.variable == "y"]
    assert np.mean(np.abs(good_y.predicted - good_y.observed)) < bad.mae


def declared(draws=500):
    m = TemporalSCM(horizon=range(2000, 2006), draws=draws, random_state=0)
    m.parameter("g", "normal", loc=1.0, scale=0.1)
    m.state("s", lambda c: c.lag("s") + c.p.g + 0.2 * c.normal(), parents=["s:lag(1)"], init=lambda p: 0.0)
    return m


def test_declared_backtest_scores_anchors():
    m = declared()
    bt = backtest(m, {"s": {2001: 2.0, 2003: 4.1, 2010: 9.0}})
    assert len(bt.scores) == 2 and bt.skipped == 1
    assert bt.scores["inside"].all()
    assert bt.mape < 0.05
    with pytest.raises(KeyError):
        backtest(m, {"nope": {2001: 1.0}})
    far = backtest(m, {"s": {2001: 20.0}})
    assert not far.scores["inside"].any()
    pooled = rolling_backtest([("a", m, {"s": {2001: 2.0}}), ("b", declared(), {"s": {2002: 3.0}})])
    assert list(pooled.scores["origin"]) == ["a", "b"]
    with pytest.raises(ValueError):
        rolling_backtest([])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "too few" in bt.calibration_note()


@pytest.mark.parametrize("n", [5, 40, 1_500, 2_000, 2_500])
def test_coverage_p_value_is_an_exact_binomial_test_at_any_size(n):
    """1,030 to 2,000 scored values used to overflow (math.comb as a float); the exact test now uses log-space pmf."""
    import pandas as pd
    from scipy import stats

    from causal_finder.futures.backtest import _COLUMNS, BacktestResult

    k = int(0.88 * n)
    rows = [(0, "y", i, 0, 0.0, 0.0, -1.0, 1.0, i < k) for i in range(n)]
    bt = BacktestResult(pd.DataFrame(rows, columns=_COLUMNS), level=0.9)
    p = bt.coverage_p_value()
    assert 0.0 <= p <= 1.0
    if n <= 2_000:  # exact branch: equals scipy's two-sided exact binomial test
        assert p == pytest.approx(stats.binomtest(k, n, 0.9).pvalue, rel=1e-6)
    assert "observations" in bt.calibration_note()
