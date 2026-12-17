"""Effect estimators against reference libraries (marker ``reference``; CI's slow-and-reference job).

Given the same folds and the same nuisance models:

- AIPW and DML(IRM) equal DoubleML's ``DoubleMLIRM`` (ATE and ATTE scores): estimate and standard error.
- DML(PLR) equals DoubleML's ``DoubleMLPLR`` (estimate and standard error) and EconML's
  ``LinearDML`` (estimate; EconML's standard error uses a small-sample factor).
- IPW with propensities fitted on all rows equals DoWhy's propensity score weighting (Hajek weights)
  for the ATE, ATT and ATC.
- RegressionAdjustment's estimate equals the coefficient on ``t`` in statsmodels' OLS of
  ``y ~ t * (x - mean(x))`` (Lin, 2013), and the least-squares part of its standard error equals
  that coefficient's HC0 standard error.
- AIPW agrees with EconML's ``LinearDRLearner`` (which fits one outcome model on covariates and
  treatment, not one per arm) within one standard error.
"""

import warnings

import numpy as np
import pytest
from estimation_worlds import confounded_binary, continuous_treatment

import causal_finder as cf
from causal_finder.estimation import AIPW, DML, IPW, RegressionAdjustment, make_model

pytestmark = pytest.mark.reference

doubleml = pytest.importorskip("doubleml")
COVS = ["x1", "x2", "x3"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture(scope="module")
def ds():
    return confounded_binary(2_000, 3)


def _dml_data(frame, d):
    return doubleml.DoubleMLData(frame, y_col="y", d_cols=d, x_cols=COVS)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(("score", "make_query"), [("ATE", cf.ATE), ("ATTE", cf.ATT)])
def test_aipw_equals_doubleml_irm(seed, score, make_query):
    ds = confounded_binary(2_000, 30 + seed)
    est = AIPW(outcome_model="linear", random_state=seed).fit(ds.data)
    ref = doubleml.DoubleMLIRM(
        _dml_data(ds.data.frame, "t"),
        make_model("linear", "continuous"),
        make_model("linear", "binary"),
        n_folds=5,
        score=score,
        trimming_threshold=0.01,
        draw_sample_splitting=False,
    )
    ref.set_sample_splitting([tuple(f) for f in est.reps_[0]["folds"]])
    ref.fit()
    res = est.estimate(make_query("t", "y"))
    assert res.estimate == pytest.approx(ref.coef[0], abs=1e-10)
    assert res.uncertainty.se == pytest.approx(ref.se[0], rel=1e-8)


def test_aipw_equals_doubleml_irm_with_boosting(ds):
    """The same with a learned outcome model: DoubleML refits the same seeded model on the same folds."""
    est = AIPW(random_state=4).fit(ds.data)
    om = make_model("boosting", "continuous", random_state=None)
    # AIPW seeds the default model per repetition; recover that seed's model for DoubleML
    seed = int(np.random.default_rng(4).integers(2**31 - 1))
    om.set_params(random_state=seed)
    ref = doubleml.DoubleMLIRM(
        _dml_data(ds.data.frame, "t"),
        om,
        make_model("linear", "binary"),
        n_folds=5,
        trimming_threshold=0.01,
        draw_sample_splitting=False,
    )
    ref.set_sample_splitting([tuple(f) for f in est.reps_[0]["folds"]])
    ref.fit()
    res = est.estimate()
    assert res.estimate == pytest.approx(ref.coef[0], abs=1e-10)
    assert res.uncertainty.se == pytest.approx(ref.se[0], rel=1e-8)


@pytest.mark.parametrize("seed", range(3))
def test_plr_equals_doubleml_and_econml_continuous_treatment(seed):
    econml_dml = pytest.importorskip("econml.dml")
    ds = continuous_treatment(2_000, 40 + seed, heterogeneous=False)
    est = DML("plr", outcome_model="linear", treatment_model="linear", random_state=seed).fit(ds.data)
    res = est.estimate()
    folds = [tuple(f) for f in est.reps_[0]["folds"]]
    f = ds.data.frame
    ref = doubleml.DoubleMLPLR(
        _dml_data(f, "d"),
        make_model("linear", "continuous"),
        make_model("linear", "continuous"),
        n_folds=5,
        draw_sample_splitting=False,
    )
    ref.set_sample_splitting(folds)
    ref.fit()
    assert res.estimate == pytest.approx(ref.coef[0], abs=1e-10)
    assert res.uncertainty.se == pytest.approx(ref.se[0], rel=1e-8)
    eco = econml_dml.LinearDML(
        model_y=make_model("linear", "continuous"), model_t=make_model("linear", "continuous"), cv=folds
    )
    eco.fit(f["y"].to_numpy(), f["d"].to_numpy(), X=None, W=f[COVS].to_numpy())
    assert res.estimate == pytest.approx(float(eco.ate()), abs=1e-10)
    assert res.uncertainty.se == pytest.approx(float(eco.ate_inference().stderr_mean), rel=0.01)


def test_plr_equals_doubleml_and_econml_binary_treatment(ds):
    econml_dml = pytest.importorskip("econml.dml")
    est = DML("plr", outcome_model="linear", treatment_model="linear", random_state=0).fit(ds.data)
    res = est.estimate()
    folds = [tuple(f) for f in est.reps_[0]["folds"]]
    f = ds.data.frame
    ref = doubleml.DoubleMLPLR(
        _dml_data(f, "t"),
        make_model("linear", "continuous"),
        make_model("linear", "binary"),
        n_folds=5,
        draw_sample_splitting=False,
    )
    ref.set_sample_splitting(folds)
    ref.fit()
    assert res.estimate == pytest.approx(ref.coef[0], abs=1e-10)
    assert res.uncertainty.se == pytest.approx(ref.se[0], rel=1e-8)
    eco = econml_dml.LinearDML(
        model_y=make_model("linear", "continuous"),
        model_t=make_model("linear", "binary"),
        discrete_treatment=True,
        cv=folds,
    )
    eco.fit(f["y"].to_numpy(), f["t"].to_numpy(), X=None, W=f[COVS].to_numpy())
    assert res.estimate == pytest.approx(float(eco.ate()), abs=1e-10)


@pytest.mark.parametrize(("population", "make_query"), [("ate", cf.ATE), ("att", cf.ATT), ("atc", cf.ATC)])
def test_ipw_equals_dowhy(ds, population, make_query):
    dowhy = pytest.importorskip("dowhy")
    model = dowhy.CausalModel(data=ds.data.frame, treatment="t", outcome="y", common_causes=COVS)
    ident = model.identify_effect(proceed_when_unidentifiable=True)
    ref = model.estimate_effect(
        ident,
        method_name="backdoor.propensity_score_weighting",
        target_units=population,
        method_params={
            "weighting_scheme": "ips_normalized_weight",
            "propensity_score_model": make_model("linear", "binary"),
            "min_ps_score": 0.01,
            "max_ps_score": 0.99,
        },
    )
    ours = IPW(n_folds=1, clip=0.01).fit(ds.data).estimate(make_query("t", "y"))
    assert ours.estimate == pytest.approx(ref.value, abs=1e-8)


def test_regression_adjustment_decomposes_into_statsmodels_lin_regression(ds):
    sm = pytest.importorskip("statsmodels.api")
    f = ds.data.frame
    X = f[COVS].to_numpy()
    Xc = X - X.mean(axis=0)
    t = f["t"].to_numpy()
    D = sm.add_constant(np.column_stack([t, Xc, t[:, None] * Xc]))
    ols = sm.OLS(f["y"].to_numpy(), D).fit(cov_type="HC0")
    est = RegressionAdjustment().fit(ds.data)
    res = est.estimate()
    assert res.estimate == pytest.approx(ols.params[1], abs=1e-10)
    # the influence function has two parts: the least-squares fits (whose variance is exactly the HC0
    # variance of the coefficient on t) and the averaging over a sample of covariates
    Z, n = est.Z_, len(t)
    c = Z.mean(axis=0)
    fits = np.zeros(n)
    for k, sign in ((1, 1.0), (0, -1.0)):
        r = f["y"].to_numpy() - Z @ est.coef_[k]
        fits += sign * np.where(t == k, n * r * (Z @ (est.bread_[k] @ c)), 0.0)
    assert np.sqrt(np.mean(fits**2) / n) == pytest.approx(ols.bse[1], rel=1e-8)
    tau_i = Z @ (est.coef_[1] - est.coef_[0])
    assert res.uncertainty.se == pytest.approx(np.sqrt(np.mean((fits + tau_i - res.estimate) ** 2) / n), rel=1e-10)
    # and the averaging part adds roughly Var(tau(X)) / n
    assert res.uncertainty.se**2 == pytest.approx(ols.bse[1] ** 2 + np.var(tau_i) / n, rel=0.05)


@pytest.mark.parametrize("seed", range(3))
def test_aipw_agrees_with_econml_drlearner(seed):
    econml_dr = pytest.importorskip("econml.dr")
    ds = confounded_binary(3_000, 50 + seed)
    est = AIPW(outcome_model="linear", random_state=seed).fit(ds.data)
    res = est.estimate()
    f = ds.data.frame
    dr = econml_dr.LinearDRLearner(
        model_regression=make_model("linear", "continuous"),
        model_propensity=make_model("linear", "binary"),
        cv=[tuple(fo) for fo in est.reps_[0]["folds"]],
        min_propensity=0.01,
    )
    dr.fit(f["y"].to_numpy(), f["t"].to_numpy(), X=None, W=f[COVS].to_numpy())
    assert abs(res.estimate - float(dr.ate(T0=0, T1=1))) < res.uncertainty.se
