"""Sensitivity analysis and refuters against reference libraries (marker ``reference``).

- Linear (Cinelli-Hazlett) sensitivity equals PySensemakr's numeric functions: robustness values,
  benchmark bounds, adjusted estimates and standard errors. (PySensemakr's model-based entry points
  fail with current pandas, so the t-statistics come from statsmodels.)
- General bounds for AIPW and DML equal DoubleML's ``sensitivity_analysis`` (bounds on the estimate,
  robustness value) and ``sensitivity_benchmark`` (cf_y, cf_d, rho), given the same folds and models.
  DoubleML 0.11 reports the two bounds' standard errors the other way round (it combines the bias term
  with the score divided by its negative Jacobian); see docs/sensitivity.md.
- E-values equal DoWhy's ``EValueSensitivityAnalyzer`` conversions.
- Refuters reach the same conclusions as DoWhy's placebo, random-common-cause and subset refuters.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary, continuous_treatment

import causal_finder as cf
from causal_finder.estimation import AIPW, DML, RegressionAdjustment, make_model
from causal_finder.validate import data_subset, e_value, linear_sensitivity, placebo_treatment, random_common_cause

pytestmark = pytest.mark.reference
COVS = ["x1", "x2", "x3"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# --------------------------------------------------------------------------- PySensemakr
def test_linear_sensitivity_equals_sensemakr():
    smkr = pytest.importorskip("sensemakr")
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(0)
    n = 3_000
    x1, x2, u = rng.normal(size=n), rng.binomial(1, 0.4, n), rng.normal(size=n)
    d = 0.5 * x1 + 0.3 * x2 + 0.7 * u + rng.normal(size=n)
    y = 1 + 2 * d + x1 - 0.5 * x2 + 0.8 * u + rng.normal(size=n)
    df = pd.DataFrame({"d": d, "y": y, "x1": x1, "x2": x2})
    data = cf.CausalData(df, treatment="d", outcome="y", covariates=["x1", "x2"])
    ours = linear_sensitivity(data, benchmarks=["x1"], kd=[1, 2, 3], q=0.5)
    m = sm.OLS(df.y, sm.add_constant(df[["d", "x1", "x2"]])).fit()
    t, dof = float(m.tvalues["d"]), int(m.df_resid)
    assert ours.estimate == pytest.approx(float(m.params["d"]), rel=1e-12)
    assert ours.se == pytest.approx(float(m.bse["d"]), rel=1e-10)
    assert ours.robustness_value == pytest.approx(smkr.robustness_value(t_statistic=t, dof=dof, q=0.5).iloc[0])
    assert ours.robustness_value_alpha == pytest.approx(
        smkr.robustness_value(t_statistic=t, dof=dof, q=0.5, alpha=0.05).iloc[0]
    )
    assert ours.stats["partial_r2_yd_x"] == pytest.approx(float(smkr.partial_r2(t_statistic=t, dof=dof)))
    mt = sm.OLS(df.d, sm.add_constant(df[["x1", "x2"]])).fit()
    r2y = float(m.tvalues["x1"] ** 2 / (m.tvalues["x1"] ** 2 + m.df_resid))
    r2d = float(mt.tvalues["x1"] ** 2 / (mt.tvalues["x1"] ** 2 + mt.df_resid))
    ref = smkr.ovb_partial_r2_bound(r2dxj_x=r2d, r2yxj_dx=r2y, kd=[1, 2, 3])
    np.testing.assert_allclose(ours.scenarios["r2dz_x"], ref["r2dz_x"], rtol=1e-10)
    np.testing.assert_allclose(ours.scenarios["r2yz_dx"], ref["r2yz_dx"], rtol=1e-10)
    est, se = float(m.params["d"]), float(m.bse["d"])
    adj = smkr.adjusted_estimate(ref.r2dz_x.values, ref.r2yz_dx.values, estimate=est, se=se, dof=dof)
    adj_se = smkr.adjusted_se(ref.r2dz_x.values, ref.r2yz_dx.values, se=se, dof=dof)
    np.testing.assert_allclose(ours.scenarios["adjusted_estimate"], adj, rtol=1e-10)
    np.testing.assert_allclose(ours.scenarios["adjusted_se"], adj_se, rtol=1e-10, atol=1e-15)


# --------------------------------------------------------------------------- DoubleML
doubleml = pytest.importorskip("doubleml")


def _irm(ds, est, score):
    ref = doubleml.DoubleMLIRM(
        doubleml.DoubleMLData(ds.data.frame, y_col="y", d_cols="t", x_cols=COVS),
        make_model("linear", "continuous"),
        make_model("linear", "binary"),
        n_folds=5,
        score=score,
        trimming_threshold=0.01,
        draw_sample_splitting=False,
    )
    ref.set_sample_splitting([tuple(f) for f in est.reps_[0]["folds"]])
    return ref.fit()


def _assert_same_bounds(ours, ref, swapped_se=True):
    p = ref.sensitivity_params
    row = ours.scenarios.iloc[0]
    assert row.estimate_lower == pytest.approx(p["theta"]["lower"][0], abs=1e-10)
    assert row.estimate_upper == pytest.approx(p["theta"]["upper"][0], abs=1e-10)
    lo_se, hi_se = (row.se_upper, row.se_lower) if swapped_se else (row.se_lower, row.se_upper)
    assert lo_se == pytest.approx(p["se"]["lower"][0], rel=1e-8)
    assert hi_se == pytest.approx(p["se"]["upper"][0], rel=1e-8)
    # DoubleML finds the robustness value with a bounded scalar minimiser (tolerance about 1e-5)
    assert ours.robustness_value == pytest.approx(p["rv"][0], abs=1e-4)


@pytest.mark.parametrize(("score", "make_query"), [("ATE", cf.ATE), ("ATTE", cf.ATT)])
def test_aipw_sensitivity_equals_doubleml_irm(score, make_query):
    ds = confounded_binary(2_000, 31)
    est = AIPW(outcome_model="linear", random_state=1).fit(ds.data)
    ref = _irm(ds, est, score)
    ref.sensitivity_analysis(cf_y=0.04, cf_d=0.03, rho=0.8)
    ours = est.sensitivity(make_query("t", "y"), cf_y=0.04, cf_d=0.03, rho=0.8)
    _assert_same_bounds(ours, ref)
    bench = ref.sensitivity_benchmark(["x2"]).iloc[0]
    mine = est.sensitivity(make_query("t", "y"), benchmarks=["x2"], data=ds.data).stats["benchmarks"]["x2"]
    for key, theirs in (("cf_y", "cf_y"), ("cf_d", "cf_d"), ("rho", "rho"), ("delta", "delta_theta")):
        assert mine[key] == pytest.approx(float(bench[theirs]), abs=1e-10)


def test_plr_sensitivity_equals_doubleml_plr():
    ds = continuous_treatment(2_000, 41, heterogeneous=False)
    est = DML("plr", outcome_model="linear", treatment_model="linear", random_state=1).fit(ds.data)
    ref = doubleml.DoubleMLPLR(
        doubleml.DoubleMLData(ds.data.frame, y_col="y", d_cols="d", x_cols=COVS),
        make_model("linear", "continuous"),
        make_model("linear", "continuous"),
        n_folds=5,
        draw_sample_splitting=False,
    )
    ref.set_sample_splitting([tuple(f) for f in est.reps_[0]["folds"]])
    ref.fit()
    ref.sensitivity_analysis(cf_y=0.04, cf_d=0.03, rho=1.0)
    _assert_same_bounds(est.sensitivity(cf_y=0.04, cf_d=0.03), ref)
    bench = ref.sensitivity_benchmark(["x1"]).iloc[0]
    mine = est.sensitivity(benchmarks=["x1"], data=ds.data).stats["benchmarks"]["x1"]
    assert mine["cf_y"] == pytest.approx(float(bench["cf_y"]), abs=1e-10)
    assert mine["cf_d"] == pytest.approx(float(bench["cf_d"]), abs=1e-10)


# --------------------------------------------------------------------------- DoWhy
dowhy = pytest.importorskip("dowhy")


def _dowhy_evalue():
    from dowhy.causal_refuters.evalue_sensitivity_analyzer import EValueSensitivityAnalyzer

    an = EValueSensitivityAnalyzer.__new__(EValueSensitivityAnalyzer)
    an.logger = logging.getLogger("evalue")
    return an


@pytest.mark.parametrize(("est", "lo", "hi"), [(3.9, 1.8, 8.7), (0.6, 0.4, 0.9), (1.3, 0.8, 2.0)])
def test_e_value_equals_dowhy_for_risk_ratios(est, lo, hi):
    ref = _dowhy_evalue()._evalue_RR(est, lo, hi)
    ours = e_value(est, ci=(lo, hi))
    assert ours["e_value"] == pytest.approx(ref["evalue_estimate"])
    near = ref["evalue_lower_ci"] if est > 1 else ref["evalue_upper_ci"]
    assert ours["e_value_ci"] == pytest.approx(near)


@pytest.mark.parametrize("rare", [True, False])
def test_e_value_equals_dowhy_for_odds_ratios_and_mean_differences(rare):
    an = _dowhy_evalue()
    ref = an._evalue_OR(2.5, 1.4, 4.0, rare=rare)
    ours = e_value(2.5, ci=(1.4, 4.0), kind="or", rare=rare)
    assert ours["e_value"] == pytest.approx(ref["evalue_estimate"])
    assert ours["e_value_ci"] == pytest.approx(ref["evalue_lower_ci"])
    md = an._evalue_MD(0.4, se=0.1)
    ours = e_value(0.4, kind="smd", se=0.1)
    assert ours["e_value"] == pytest.approx(md["evalue_estimate"])
    assert ours["e_value_ci"] == pytest.approx(md["evalue_lower_ci"])


def test_refuters_agree_with_dowhy():
    ds = confounded_binary(2_000, 3)
    f = ds.data.frame
    model = dowhy.CausalModel(data=f, treatment="t", outcome="y", common_causes=COVS)
    ident = model.identify_effect(proceed_when_unidentifiable=True)
    base = model.estimate_effect(ident, method_name="backdoor.linear_regression")
    ours_ra = RegressionAdjustment()
    se = ours_ra.fit(ds.data).estimate().uncertainty.se
    # placebo treatment: both centre on zero
    ref = model.refute_estimate(
        ident,
        base,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=20,
        random_seed=0,
    )
    ours = placebo_treatment(ours_ra, ds.data, n_sims=20, random_state=0)
    assert abs(ref.new_effect) < 3 * ours.sd / np.sqrt(20) + 0.05
    assert ours.check.status is cf.Status.PASS
    # random common cause: both leave the estimate where it was
    ref = model.refute_estimate(ident, base, method_name="random_common_cause", num_simulations=10, random_seed=0)
    ours = random_common_cause(ours_ra, ds.data, n_sims=10, random_state=0)
    assert abs(ref.new_effect - base.value) < 0.5 * se and ours.check.status is cf.Status.PASS
    # data subset: both centre on the full-data estimate
    ref = model.refute_estimate(
        ident, base, method_name="data_subset_refuter", subset_fraction=0.8, num_simulations=10, random_seed=0
    )
    ours = data_subset(ours_ra, ds.data, n_sims=10, random_state=0)
    assert abs(ref.new_effect - base.value) < se and ours.check.status is cf.Status.PASS
