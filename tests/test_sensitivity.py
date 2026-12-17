"""Sensitivity analysis: known truth (omitted-variable identities, hidden confounders) and invariants."""

import warnings

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary, continuous_treatment
from scipy import stats

import causal_finder as cf
from causal_finder.estimation import AIPW, DML
from causal_finder.validate import (
    confounding_strength,
    e_value,
    linear_sensitivity,
    omitted_variable_bounds,
    ovb_bias,
    robustness_value,
)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cf.AssumptionWarning)
        yield


def _linear_world(n=3_000, seed=0, gamma=0.8, beta=2.0):
    """Continuous treatment d, hidden confounder u: d = 0.5 x1 + 0.3 x2 + 0.7 u + e, y = beta d + ... + gamma u."""
    rng = np.random.default_rng(seed)
    x1, x2, u = rng.normal(size=n), rng.binomial(1, 0.4, n), rng.normal(size=n)
    d = 0.5 * x1 + 0.3 * x2 + 0.7 * u + rng.normal(size=n)
    y = 1 + beta * d + x1 - 0.5 * x2 + gamma * u + rng.normal(size=n)
    frame = pd.DataFrame({"d": d, "y": y, "x1": x1, "x2": x2, "u": u})
    data = cf.CausalData(frame.drop(columns="u"), treatment="d", outcome="y", covariates=["x1", "x2"])
    return data, frame


def _ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    dof = len(y) - X.shape[1]
    cov = (r @ r / dof) * np.linalg.inv(X.T @ X)
    return beta[1:], np.sqrt(np.diag(cov))[1:], dof


def _partial_r2(t, dof):
    return t**2 / (t**2 + dof)


# --------------------------------------------------------------------------- linear: exact identities
def test_linear_adjustment_with_the_confounders_true_strength_recovers_the_long_regression():
    data, f = _linear_world()
    b_long, se_long, dof_long = _ols(f["y"].to_numpy(), f[["d", "x1", "x2", "u"]].to_numpy())
    g, gse, gdof = _ols(f["d"].to_numpy(), f[["x1", "x2", "u"]].to_numpy())
    r2yz = _partial_r2(b_long[3] / se_long[3], dof_long)  # u with y, given d and x
    r2dz = _partial_r2(g[2] / gse[2], gdof)  # u with d, given x
    s = linear_sensitivity(data, r2dz_x=r2dz, r2yz_dx=r2yz)
    assert s.scenarios["adjusted_estimate"].iloc[0] == pytest.approx(b_long[0], rel=1e-10)
    assert s.estimate > 2.2 and abs(b_long[0] - 2) < 0.1  # the short regression is biased, the long one is not


def test_linear_robustness_value_is_where_the_bias_equals_the_estimate():
    data, _ = _linear_world(gamma=0.3)
    for q in (1.0, 0.5):
        s = linear_sensitivity(data, q=q)
        rv = s.robustness_value
        bias = float(ovb_bias(s.se, s.stats["dof"], rv, rv))
        assert bias == pytest.approx(q * abs(s.estimate), rel=1e-10)
    # the significance version: at rv_alpha the adjusted t equals the critical value (or rv_alpha is 0)
    s = linear_sensitivity(data, q=1.0, alpha=0.05)
    rva = s.robustness_value_alpha
    row = linear_sensitivity(data, r2dz_x=rva, r2yz_dx=rva).scenarios.iloc[0]
    assert abs(row["adjusted_t"]) == pytest.approx(stats.t.ppf(0.975, s.stats["dof"] - 1), rel=1e-6)


def test_robustness_value_matches_its_closed_forms():
    assert robustness_value(0.0, 100) == 0.0
    assert robustness_value(1.0, 100, alpha=0.05) == 0.0  # not significant to begin with
    f = 3 / np.sqrt(100)
    assert robustness_value(3.0, 100) == pytest.approx(0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2))
    assert robustness_value(-3.0, 100) == robustness_value(3.0, 100)


def test_linear_benchmarks_flag_a_confounder_like_a_strong_covariate():
    data, _ = _linear_world(gamma=0.3)
    s = linear_sensitivity(data, benchmarks=["x1", "x2"], kd=[1, 3])
    assert list(s.scenarios.index) == ["1x x1", "3x x1", "1x x2", "3x x2"]
    # stronger benchmarks bound stronger confounders and move the estimate further
    assert s.scenarios.loc["3x x1", "r2dz_x"] > s.scenarios.loc["1x x1", "r2dz_x"]
    assert s.scenarios.loc["3x x1", "adjusted_estimate"] < s.scenarios.loc["1x x1", "adjusted_estimate"]
    assert s.stats["benchmarks"]["x1"]["r2dxj_x"] > s.stats["benchmarks"]["x2"]["r2dxj_x"]
    chk = {c.name: c for c in s.checks}
    assert chk["robustness_value"].status is cf.Status.PASS
    assert chk["benchmarked_confounding"].status is cf.Status.PASS  # a large effect survives 3x x1
    small, _ = _linear_world(gamma=0.0, beta=0.15)
    weak = linear_sensitivity(small, benchmarks=["x1"], kd=[1, 3])
    chk = {c.name: c for c in weak.checks}
    assert chk["benchmarked_confounding"].status is cf.Status.WARN  # a small one does not


def test_linear_sensitivity_discrete_treatment_and_graph():
    ds = confounded_binary(3_000, 4)
    a = linear_sensitivity(ds.data)
    b = linear_sensitivity(ds.data, graph=ds.graph)
    c = linear_sensitivity(ds.data, contrast=(0, 1))
    assert a.estimate == pytest.approx(b.estimate)
    assert c.estimate == pytest.approx(-a.estimate) and c.robustness_value == pytest.approx(a.robustness_value)
    with pytest.raises(ValueError, match="not an arm"):
        linear_sensitivity(ds.data, contrast=(1, 7))
    with pytest.raises(KeyError, match="adjustment set"):
        linear_sensitivity(ds.data, benchmarks=["y"])
    with pytest.raises(ValueError, match="give both"):
        linear_sensitivity(ds.data, r2dz_x=0.1)


def test_ovb_bias_rejects_impossible_r2():
    with pytest.raises(ValueError, match="partial R-squared"):
        ovb_bias(1.0, 10, 1.0, 0.1)


# --------------------------------------------------------------------------- general bounds (AIPW, DML)
def _paper_strength(long_el, short_el):
    """C_Y^2, C_D^2 and rho of an omitted variable, as defined by Chernozhukov et al. (2022)."""
    lo, sh = long_el[0], short_el[0]
    cy = (sh.sigma2 - lo.sigma2) / sh.sigma2
    cd = 1 - sh.nu2 / lo.nu2
    rho = (sh.theta - lo.theta) / np.sqrt((sh.sigma2 - lo.sigma2) * (lo.nu2 - sh.nu2))
    return cy, cd, rho


def test_bounds_at_the_hidden_confounders_strength_contain_the_truth():
    ds = confounded_binary(6_000, 8, hidden=1.0)
    full = cf.CausalData(ds.full, treatment="t", outcome="y", covariates=["x1", "x2", "x3", "u"])
    short = AIPW(outcome_model="linear", random_state=0).fit(ds.data)
    long = AIPW(outcome_model="linear", random_state=0).fit(full)
    q = cf.ATE("t", "y")
    naive = short.estimate(q)
    lo_ci, hi_ci = naive.ci()
    assert not lo_ci <= 2.0 <= hi_ci  # hidden confounding biases the estimate
    cy, cd, rho = _paper_strength(long._score_elements(q)[0], short._score_elements(q)[0])
    assert 0 < cy < 1 and 0 < cd < 1 and abs(rho) <= 1
    s = short.sensitivity(q, cf_y=cy, cf_d=cd, rho=[abs(rho), 1.0])
    exact, worst = s.scenarios.iloc[0], s.scenarios.iloc[1]
    # with the confounder's own strength and correlation, one bound is the estimate that adjusts for it
    theta_long = long.estimate(q).estimate
    assert min(abs(exact.estimate_lower - theta_long), abs(exact.estimate_upper - theta_long)) < 1e-10
    assert worst.ci_lower <= 2.0 <= worst.ci_upper
    # the true effect (2) is far from zero, so explaining the estimate away takes more than this confounder
    assert s.robustness_value > max(cy, cd)


def test_bounds_without_confounding_are_the_estimate_and_its_one_sided_interval():
    ds = confounded_binary(2_000, 5)
    est = AIPW(outcome_model="linear", random_state=0).fit(ds.data)
    res = est.estimate()
    row = est.sensitivity(cf_y=0.0, cf_d=0.0, level=0.95).scenarios.iloc[0]
    z = stats.norm.ppf(0.95)
    assert row.estimate_lower == pytest.approx(res.estimate) and row.estimate_upper == pytest.approx(res.estimate)
    assert row.se_lower == pytest.approx(res.uncertainty.se) and row.se_upper == pytest.approx(res.uncertainty.se)
    assert row.ci_lower == pytest.approx(res.estimate - z * res.uncertainty.se)


@pytest.mark.parametrize("make_query", [cf.ATE, cf.ATT, cf.ATC])
def test_robustness_value_brings_the_bound_to_the_null(make_query):
    ds = confounded_binary(2_000, 6)
    est = AIPW(outcome_model="linear", random_state=0).fit(ds.data)
    q = make_query("t", "y")
    s = est.sensitivity(q)
    rv, rva = s.robustness_value, s.robustness_value_alpha
    assert 0 < rva < rv < 1
    at_rv = est.sensitivity(q, cf_y=rv, cf_d=rv).scenarios.iloc[0]
    at_rva = est.sensitivity(q, cf_y=rva, cf_d=rva).scenarios.iloc[0]
    assert at_rv.estimate_lower == pytest.approx(0.0, abs=1e-8)
    assert at_rva.ci_lower == pytest.approx(0.0, abs=1e-8)
    # bounds widen with the strength and with rho
    rows = est.sensitivity(q, cf_y=[0.01, 0.05, 0.05], cf_d=[0.01, 0.05, 0.05], rho=[1.0, 1.0, 0.5]).scenarios
    assert rows.estimate_lower.iloc[0] > rows.estimate_lower.iloc[1] < rows.estimate_lower.iloc[2]


def test_benchmarks_refit_without_the_covariate():
    ds = confounded_binary(2_000, 7)
    est = AIPW(outcome_model="linear", random_state=0).fit(ds.data)
    s = est.sensitivity(benchmarks=["x1", ("x2", "x3")], data=ds.data)
    assert {"as strong as x1", "as strong as x2+x3"} <= set(s.scenarios.index)
    b = s.stats["benchmarks"]["x1"]
    short = AIPW(outcome_model="linear", random_state=0, covariates=["x2", "x3"]).fit(ds.data).estimate()
    assert b["delta"] == pytest.approx(short.estimate - est.estimate().estimate)
    assert any(c.name == "benchmarked_confounding" for c in s.checks)
    with pytest.raises(ValueError, match="pass the data"):
        est.sensitivity(benchmarks=["x1"])
    with pytest.raises(KeyError, match="adjustment set"):
        est.sensitivity(benchmarks=["zz"], data=ds.data)


def test_dml_sensitivity_irm_equals_aipw_and_plr_reports_in_the_query_direction():
    ds = confounded_binary(2_000, 9)
    aipw = AIPW(outcome_model="linear", random_state=0).fit(ds.data).sensitivity(cf_y=0.05, cf_d=0.05)
    irm = DML(outcome_model="linear", random_state=0).fit(ds.data).sensitivity(cf_y=0.05, cf_d=0.05)
    pd.testing.assert_frame_equal(aipw.scenarios, irm.scenarios)
    plr = DML("plr", outcome_model="linear", treatment_model="linear", random_state=0).fit(ds.data)
    fwd = plr.sensitivity(cf.ATE("t", "y", (1, 0)), cf_y=0.05, cf_d=0.05).scenarios.iloc[0]
    rev = plr.sensitivity(cf.ATE("t", "y", (0, 1)), cf_y=0.05, cf_d=0.05).scenarios.iloc[0]
    assert rev.estimate_lower == pytest.approx(-fwd.estimate_upper)
    assert rev.ci_upper == pytest.approx(-fwd.ci_lower)
    assert rev.se_lower == pytest.approx(fwd.se_upper)
    cont = continuous_treatment(2_000, 3, heterogeneous=False)
    dml = DML("plr", outcome_model="linear", treatment_model="linear", random_state=0).fit(cont.data)
    one = dml.sensitivity(cf.ATE("d", "y", (1.0, 0.0)), cf_y=0.02, cf_d=0.02).scenarios.iloc[0]
    two = dml.sensitivity(cf.ATE("d", "y", (2.0, 0.0)), cf_y=0.02, cf_d=0.02).scenarios.iloc[0]
    assert two.estimate_lower == pytest.approx(2 * one.estimate_lower)


def test_sensitivity_with_several_arms_and_repetitions():
    ds = cf.simulate.worlds.nba_nbo(n=3_000, random_state=1)
    est = AIPW(outcome_model="linear", n_rep=3, random_state=0).fit(ds.data)
    q = cf.ATE("offer", "converted", ("credit_card", "none"))
    s = est.sensitivity(q, cf_y=0.02, cf_d=0.02)
    res = est.estimate(q)
    assert s.estimate == pytest.approx(res.estimate) and s.se == pytest.approx(res.uncertainty.se)
    row = s.scenarios.iloc[0]
    assert row.estimate_lower < s.estimate < row.estimate_upper


def test_omitted_variable_bounds_input_checks():
    with pytest.raises(ValueError, match="no score elements"):
        omitted_variable_bounds([])
    with pytest.raises(ValueError, match="shares of variance"):
        confounding_strength(0.1, 1.0)
    assert confounding_strength(1.0, 0.5) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="correlation"):
        confounding_strength(0.1, 0.1, rho=2.0)


def test_summary_mentions_the_robustness_values():
    ds = confounded_binary(1_000, 2)
    text = AIPW(outcome_model="linear", random_state=0).fit(ds.data).sensitivity().summary()
    assert "robustness value" in text and "[pass] robustness_value" in text


# --------------------------------------------------------------------------- E-values
def test_e_value_known_values():
    # VanderWeele and Ding (2017): RR 3.9 (CI 1.8 to 8.7) has E-values 7.26 and 3.0
    ev = e_value(3.9, ci=(1.8, 8.7))
    assert ev["e_value"] == pytest.approx(3.9 + np.sqrt(3.9 * 2.9))
    assert ev["e_value"] == pytest.approx(7.26, abs=0.01)
    assert ev["e_value_ci"] == pytest.approx(3.0)
    # protective effects use the inverse; an interval crossing 1 needs no confounding
    assert e_value(1 / 3.9)["e_value"] == pytest.approx(ev["e_value"])
    assert e_value(1.5, ci=(0.9, 2.5))["e_value_ci"] == 1.0
    assert e_value(1.0)["e_value"] == 1.0


def test_e_value_conversions():
    assert e_value(4.0, kind="or", rare=False)["risk_ratio"] == pytest.approx(2.0)
    assert e_value(4.0, kind="or", rare=True)["risk_ratio"] == pytest.approx(4.0)
    hr = e_value(2.0, kind="hr", rare=False)["risk_ratio"]
    assert hr == pytest.approx((1 - 0.5 ** np.sqrt(2)) / (1 - 0.5 ** np.sqrt(0.5)))
    smd = e_value(0.5, kind="smd", se=0.1)
    assert smd["risk_ratio"] == pytest.approx(np.exp(0.455))
    assert smd["rr_lower"] == pytest.approx(np.exp(0.455 - 0.178))
    diff = e_value(1.0, kind="difference", sd=2.0, se=0.2)
    assert diff["risk_ratio"] == pytest.approx(smd["risk_ratio"])
    rd = e_value(-0.04, ci=(-0.06, -0.02), kind="risk_difference", baseline=0.2)
    assert rd["risk_ratio"] == pytest.approx(0.8) and rd["rr_upper"] == pytest.approx(0.9)
    assert rd["e_value_ci"] == pytest.approx(e_value(1 / 0.9)["e_value"])
    for bad in (dict(kind="or"), dict(kind="difference"), dict(kind="risk_difference"), dict(kind="xx")):
        with pytest.raises(ValueError):
            e_value(1.2, **bad)


def test_e_value_of_an_effect_result():
    ds = confounded_binary(3_000, 1, binary_outcome=True)
    res = AIPW(outcome_model="linear", random_state=0).fit(ds.data).estimate()
    base = float(ds.data.frame.loc[ds.data.frame["t"] == 0, "y"].mean())
    ev = e_value(res, kind="risk_difference", baseline=base)
    assert ev["risk_ratio"] == pytest.approx((base + res.estimate) / base)
    assert 1 < ev["e_value_ci"] < ev["e_value"]
