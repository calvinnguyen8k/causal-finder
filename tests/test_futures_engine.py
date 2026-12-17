#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (tests/test_futures.py). Modified for causal-finder: scenarios are
# causal_finder Scenario queries, results are ScenarioResult objects, claims and driver ranking
# are left out, and tests for common random numbers, node interventions and ramps are added.
"""The declared futures engine (futures.TemporalSCM): lags, levers, scenarios, support, structural rules."""

import numpy as np
import pytest

import causal_finder as cf
from causal_finder.futures import OutOfSupport, TemporalSCM
from causal_finder.futures import StructuralIntervention as SI


def simple(draws=300, seed=0):
    scm = TemporalSCM(horizon=range(2000, 2011), draws=draws, random_state=seed)
    scm.parameter("g", "normal", loc=0.10, scale=0.01)
    scm.parameter("decay", "fixed", value=0.05)
    scm.lever("policy", default=0.0)
    scm.exogenous("drive", lambda c: np.full(c.p.g.shape, float(c.t)))
    scm.add_equation(
        "flow",
        lambda c: 10.0 + c.p.g * c["drive"] + 5 * c["policy"],
        parents=["drive", "policy"],
        pre_history=[10.0, 10.0],
    )
    scm.state(
        "stock",
        lambda c: c.lag("stock", 1) * (1 - c.p.decay) + c.lag("flow", 2),
        parents=["flow:lag(2)", "stock:lag(1)"],
        init=lambda p: np.full(p.g.shape, 100.0),
    )
    return scm


def monthly(draws=500, seed=1, weights=None):
    """Three monthly steps with resampled episodes, YYYYMM step labels."""
    paths = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [-1.0, -2.0, -3.0]])
    scm = TemporalSCM(horizon=[202611, 202612, 202701], draws=draws, random_state=seed)
    scm.lever("shift", default=0.0)
    scm.empirical_path("shock", paths, weights=weights)
    scm.add_equation("y", lambda c: c["shock"] + c["shift"], parents=["shock", "shift"])
    return scm, paths


# -------------------------------------------------------------------- core
def test_runs_and_shapes():
    r = simple().run()
    assert r["stock"].shape == (11, 300)
    assert r.at("stock", 2005).shape == (300,)
    assert np.all(np.isfinite(r["stock"]))
    assert list(r.estimate.index) == list(range(2000, 2011))
    lo, hi = r.ci(0.9)
    assert (lo["stock"] <= r.estimate["stock"] + 1e-9).all() and (r.estimate["stock"] <= hi["stock"] + 1e-9).all()


def test_lag_uses_pre_history_then_series():
    r = simple(draws=5).run()
    assert np.allclose(r["stock"][0], 100.0 * 0.95 + 10.0)


def test_state_init_seeds_its_own_lag():
    scm = TemporalSCM(horizon=range(0, 3), draws=4, random_state=1)
    scm.state("s", lambda c: c.lag("s", 1) + 1.0, parents=["s:lag(1)"], init=lambda p: np.zeros(4))
    assert np.allclose(scm.run()["s"][:, 0], [1.0, 2.0, 3.0])


def test_cycle_at_lag_zero_is_rejected():
    scm = TemporalSCM(horizon=range(0, 3), draws=2)
    scm.add_equation("a", lambda c: c["b"], parents=["b"])
    scm.add_equation("b", lambda c: c["a"], parents=["a"])
    with pytest.raises(ValueError, match="cycle"):
        scm.run()


def test_lag_breaks_the_cycle():
    scm = TemporalSCM(horizon=range(0, 4), draws=2)
    scm.add_equation("a", lambda c: c.lag("b", 1) + 1.0, parents=["b:lag(1)"])
    scm.add_equation("b", lambda c: c["a"] * 2.0, parents=["a"], pre_history=[0.0])
    assert scm.run()["a"].shape[0] == 4


def test_bad_parent_spec_and_missing_history():
    scm = TemporalSCM(horizon=range(0, 2), draws=2)
    with pytest.raises(ValueError):
        scm.add_equation("a", lambda c: 1.0, parents=["b:lagg(2)"])
    scm = TemporalSCM(horizon=range(0, 3), draws=2)
    scm.add_equation("a", lambda c: c.lag("a", 5), parents=["a:lag(5)"])
    with pytest.raises(KeyError, match="history"):
        scm.run()


# ----------------------------------------------------------------- scenarios
def test_scenario_ramp_on_a_lever():
    r = simple().run(cf.Scenario("push").at(2005, policy=cf.Ramp(1.0, over=2)))
    path = r["policy"][:, 0]
    assert path[4] == 0.0
    assert path[5] == pytest.approx(0.5)
    assert path[6] == pytest.approx(1.0)
    assert path[-1] == pytest.approx(1.0)


def test_scenario_before_horizon_applies_immediately_and_release_restores_default():
    scm = simple()
    assert scm.run(cf.Scenario("early").at(1990, policy=0.4))["policy"][0, 0] == pytest.approx(0.4)
    r = scm.run(cf.Scenario("pulse").at(2003, policy=1.0).at(2006, policy=None))
    np.testing.assert_allclose(r["policy"][:, 0], [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0])


def test_scenario_on_a_node_overrides_its_equation():
    scm = simple()
    r = scm.run(cf.Scenario("hold").at(2004, flow=12.0).at(2008, flow=None))
    base = scm.run()
    assert np.all(r["flow"][4:8] == 12.0)
    np.testing.assert_array_equal(r["flow"][8:], base["flow"][8:])
    np.testing.assert_array_equal(r["flow"][:4], base["flow"][:4])
    with pytest.raises(KeyError, match="neither"):
        scm.run(cf.Scenario("bad").at(2004, nothing=1.0))


def test_scenario_helpers():
    s = cf.Scenario("x").at(2005, policy=1.0, other=1.0)
    assert s.without("policy").variables() == ["other"]
    merged = s | cf.Scenario("y").at(2005, policy=2.0)
    assert merged.plan[2005]["policy"] == 2.0
    with pytest.raises(ValueError):
        cf.Ramp(1.0, over=0)


def test_scenario_path_sets_each_step():
    scm, _ = monthly()
    s = cf.Scenario("Path").at(202612, shift=1.0).at(202701, shift=4.0)
    assert list(scm.run(s)["shift"][:, 0]) == [0.0, 1.0, 4.0]


# ------------------------------------------------------------- common random numbers
def test_identical_scenarios_differ_by_exactly_zero():
    scm = simple()
    a = scm.run(cf.Scenario("a").at(2004, policy=0.5))
    b = scm.run(cf.Scenario("b").at(2004, policy=0.5))
    d = a.contrast(b)
    assert all(np.all(v == 0.0) for v in d.series.values())
    assert d.diagnostics["common_random_numbers"].status == "pass"


def test_contrast_is_paired_and_noise_is_shared():
    scm = TemporalSCM(horizon=range(6), draws=400, random_state=2)
    scm.parameter("b", "normal", loc=1.0, scale=0.2)
    scm.lever("x", default=0.0)
    scm.state(
        "y", lambda c: 0.5 * c.lag("y") + c.p.b * c["x"] + c.normal(), parents=["y:lag(1)", "x"], init=lambda p: 0.0
    )
    base, push = scm.run(), scm.run(cf.Scenario("push").at(2, x=1.0))
    d = push.contrast(base)
    assert np.all(d["y"][:2] == 0.0)
    np.testing.assert_allclose(d["y"][2], scm.sample_params().b)  # exactly the effect, no noise
    assert np.std(d["y"][2]) < np.std(base["y"][2])
    other = TemporalSCM(horizon=range(6), draws=400, random_state=3)
    other.parameter("b", "normal", loc=1.0, scale=0.2)
    other.lever("x", default=0.0)
    other.state("y", lambda c: c.normal(), parents=[], init=lambda p: 0.0)
    with pytest.warns(cf.AssumptionWarning, match="share their parameter draws"):
        push.contrast(other.run())


# ------------------------------------------------------------- mechanisms
def test_out_of_support_is_flagged_not_silent():
    scm = simple()
    scm.mechanism("flow ~ drive", valid_range=(0, 3), outside="flag")
    with pytest.warns(cf.AssumptionWarning, match="support"):
        r = scm.run()
    rep = r.diagnostics["support"].value["flow ~ drive"]
    assert rep["first_step"] == 2004
    assert rep["max_fraction"] == 1.0


def test_out_of_support_can_raise_or_clip():
    scm = simple()
    scm.mechanism("flow ~ drive", valid_range=(0, 3), outside="error")
    with pytest.raises(OutOfSupport):
        scm.run()
    scm = simple()
    scm.mechanism("flow ~ drive", valid_range=(0, 3), outside="clip")
    with pytest.warns(cf.AssumptionWarning):
        r = scm.run()
    assert r["flow"][-1].mean() == pytest.approx(10.0 + 0.10 * 3, abs=0.02)


def test_clean_support_reports_clean():
    scm = simple()
    scm.mechanism("flow ~ drive", valid_range=(-1e9, 1e9))
    assert scm.run().diagnostics["support"].status == "pass"


# ------------------------------------------------------- structural change
def test_remove_edge_changes_the_result():
    def mk(rule):
        scm = simple(seed=3)
        if rule:
            scm.structural_rule(when="drive > 4", apply=SI.remove_edge("flow", "stock"), note="channel severed")
        return scm.run()

    intact, severed = mk(False), mk(True)
    assert severed.at("stock", 2010).mean() < intact.at("stock", 2010).mean()
    assert severed.fired and "structural_rules" in severed.diagnostics


def test_rule_fires_per_draw():
    scm = TemporalSCM(horizon=range(0, 2), draws=1000, random_state=5)
    scm.parameter("x", "normal", loc=0.0, scale=1.0)
    scm.exogenous("noise", lambda c: c.p.x)
    scm.add_equation("y", lambda c: c["noise"] + 100.0, parents=["noise"])
    scm.structural_rule(when="noise > 0", apply=SI.remove_edge("noise", "y"), note="half")
    frac = scm.run().fired["half"][0][1]
    assert 0.4 < frac < 0.6


def test_conditions():
    scm = simple()
    scm.structural_rule(when=lambda c: c["drive"] > 4, apply=SI.remove_edge("flow", "stock"), note="cb")
    assert scm.run().fired
    with pytest.raises(ValueError, match="cannot parse"):
        scm.structural_rule(when="drive is large", apply=SI.remove_edge("flow", "stock"))


# ------------------------------------------------------- parameters and episodes
def test_choice_parameter():
    scm = TemporalSCM(horizon=range(2020, 2022), draws=4000, random_state=3)
    scm.parameter("regime", "choice", values=[0.8, 1.0, 1.3], p=[0.2, 0.5, 0.3])
    p = scm.sample_params()
    assert set(np.unique(p.regime)) <= {0.8, 1.0, 1.3}
    assert np.mean(p.regime == 1.0) == pytest.approx(0.5, abs=0.03)
    with pytest.raises(ValueError, match="values"):
        scm.parameter("r2", "choice")


def test_empirical_paths():
    scm, paths = monthly()
    y = scm.run()["y"]
    rows = {tuple(r) for r in paths}
    assert all(tuple(y[:, d]) in rows for d in range(y.shape[1]))
    scm, _ = monthly(draws=2000, weights=[0.0, 1.0, 0.0])
    assert np.all(scm.run()["y"][0] == 10.0)
    scm, _ = monthly()
    d = scm.run(cf.Scenario("Shifted").at(0, shift=5.0)).contrast(scm.run())
    assert np.allclose(d["y"], 5.0)
    with pytest.raises(ValueError, match="steps"):
        TemporalSCM(horizon=[1, 2, 3]).empirical_path("shock", np.zeros((4, 2)))


def test_window_and_steps():
    scm, _ = monthly(draws=50)
    r = scm.run()
    y = r["y"]
    assert np.allclose(r.window("y"), y.mean(axis=0))
    assert np.allclose(r.window("y", 202612, 202701, agg="sum"), y[1] + y[2])
    assert np.allclose(r.window("y", agg="last"), y[-1])
    with pytest.raises(ValueError, match="agg"):
        r.window("y", agg="median")
    seen = []
    scm.add_equation("probe", lambda c: seen.append(c.step) or np.zeros(scm.draws))
    scm.run()
    assert seen == [202611, 202612, 202701]
    assert "Scenario: baseline" in r.summary()
    assert set(r.to_frame().columns) == {"step", "variable", "mean", "lower", "upper"}
