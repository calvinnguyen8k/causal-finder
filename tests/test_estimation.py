"""Effect estimators: interface, errors, cross-fitting, diagnostics and the score algebra."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary, continuous_treatment, randomized_binary, true_propensity
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LinearRegression

import causal_finder as cf
from causal_finder.core.crossfit import check_folds, predict_out_of_fold
from causal_finder.estimation import (
    AIPW,
    DML,
    IPW,
    DifferenceInMeans,
    RegressionAdjustment,
    aipw_score,
    ipw_score,
    make_model,
)

ALL = [
    lambda: DifferenceInMeans(),
    lambda: RegressionAdjustment(),
    lambda: IPW(random_state=0),
    lambda: AIPW(outcome_model="linear", random_state=0),
    lambda: DML("irm", outcome_model="linear", random_state=0),
    lambda: DML("plr", outcome_model="linear", treatment_model="linear", random_state=0),
]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cf.AssumptionWarning)
        yield


@pytest.fixture(scope="module")
def ds():
    return confounded_binary(2_000, seed=1)


# --------------------------------------------------------------------------- interface
@pytest.mark.parametrize("make", ALL)
def test_interface_default_query_result_and_json(make, ds):
    est = make()
    res = est.fit(ds.data).estimate()
    assert isinstance(res, cf.EffectResult)
    assert res.query == cf.ATE("t", "y", (1, 0))
    assert np.isfinite(res.estimate) and res.uncertainty.se > 0
    lo, hi = res.ci()
    assert lo < res.estimate < hi
    json.dumps(res.to_dict())
    assert "assumes" in res.summary()
    assert any("SUTVA" in a.name for a in res.assumptions)
    # cloning keeps the configuration and drops the fitted state
    c = clone(est)
    assert c.get_params() == est.get_params()
    assert not hasattr(c, "prep_")


@pytest.mark.parametrize("make", ALL)
def test_estimate_before_fit_raises(make):
    with pytest.raises(cf.NotFittedError):
        make().estimate(cf.ATE("t", "y"))


@pytest.mark.parametrize("make", ALL)
def test_query_for_other_variables_is_refused(make, ds):
    est = make().fit(ds.data)
    with pytest.raises(ValueError, match="fitted for"):
        est.estimate(cf.ATE("t", "x1"))
    with pytest.raises(ValueError, match="not in the fitted data"):
        if isinstance(est, DML) and est.model == "plr":
            est.estimate(cf.ATE("t", "y", (2, 0)))
        else:
            est.estimate(cf.ATE("t", "y", (2, 0)))


def test_non_ate_queries_are_refused(ds):
    est = AIPW(outcome_model="linear").fit(ds.data)
    with pytest.raises(TypeError, match="ATE"):
        est.estimate(cf.CATE("t", "y", by=("x1",)))


@pytest.mark.parametrize(
    "make",
    [lambda: IPW(random_state=3), lambda: AIPW(outcome_model="boosting", random_state=3, n_rep=2)],
)
def test_same_seed_same_answer(make, ds):
    a = make().fit(ds.data).estimate()
    b = make().fit(ds.data).estimate()
    assert a.estimate == b.estimate and a.uncertainty.se == b.uncertainty.se


def test_roles_are_required():
    df = pd.DataFrame({"t": [0, 1] * 50, "y": np.arange(100.0)})
    with pytest.raises(ValueError, match="roles"):
        AIPW().fit(cf.CausalData(df))


def test_missing_outcome_is_refused_not_dropped():
    ds = cf.simulate.worlds.churn(2_000, dropout=0.05, random_state=0)
    with pytest.raises(ValueError, match="missing"):
        AIPW(outcome_model="linear").fit(ds.data)


def test_continuous_treatment_needs_plr():
    ds = continuous_treatment(500, seed=0)
    with pytest.raises(ValueError, match="plr"):
        AIPW().fit(ds.data)
    est = DML("plr", outcome_model="linear", treatment_model="linear", random_state=0).fit(ds.data)
    res, one = est.estimate(cf.ATE("d", "y", (2, 0))), est.estimate(cf.ATE("d", "y", (1, 0)))
    assert res.estimate == pytest.approx(2 * one.estimate) and res.uncertainty.se == pytest.approx(
        2 * one.uncertainty.se
    )


def test_plr_only_answers_the_whole_population(ds):
    est = DML("plr", outcome_model="linear").fit(ds.data)
    with pytest.raises(ValueError, match="population"):
        est.estimate(cf.ATT("t", "y"))


def test_bad_parameters():
    ds = randomized_binary(200, 0)
    with pytest.raises(ValueError, match="n_folds"):
        AIPW(n_folds=1).fit(ds.data)
    with pytest.raises(ValueError, match="clip"):
        AIPW(clip=0.6).fit(ds.data)
    with pytest.raises(ValueError, match="model"):
        DML("xyz").fit(ds.data)
    with pytest.raises(ValueError, match="shortcut"):
        AIPW(outcome_model="forest").fit(ds.data)
    with pytest.raises(ValueError, match="probabilities"):
        make_model(LinearRegression(), "categorical")


def test_multi_arm_needs_an_explicit_contrast():
    ds = cf.simulate.worlds.nba_nbo(2_000, random_state=0)
    est = AIPW(outcome_model="linear", random_state=0).fit(ds.data)
    with pytest.raises(ValueError, match="contrast"):
        est.estimate()
    a = est.estimate(cf.ATE("offer", "converted", ("credit_card", "none")))
    b = est.estimate(cf.ATE("offer", "converted", ("none", "credit_card")))
    assert a.estimate == pytest.approx(-b.estimate) and a.uncertainty.se == pytest.approx(b.uncertainty.se)


def test_plr_multi_arm_contrast_sign():
    ds = cf.simulate.worlds.nba_nbo(2_000, random_state=0)
    est = DML("plr", outcome_model="linear", random_state=0).fit(ds.data)
    a = est.estimate(cf.ATE("offer", "converted", ("credit_card", "none")))
    b = est.estimate(cf.ATE("offer", "converted", ("none", "credit_card")))
    assert a.estimate == pytest.approx(-b.estimate)
    assert a.estimate > 0  # credit-card offers raise conversion in this world


def test_dml_irm_equals_aipw(ds):
    q = cf.ATT("t", "y")
    a = AIPW(outcome_model="linear", random_state=5, n_rep=3).fit(ds.data).estimate(q)
    d = DML("irm", outcome_model="linear", random_state=5, n_rep=3).fit(ds.data).estimate(q)
    assert a.estimate == d.estimate and a.uncertainty.se == d.uncertainty.se
    assert d.provenance.method == "DML"


# --------------------------------------------------------------------------- adjustment sets
def test_graph_chooses_the_adjustment_set(ds):
    est = AIPW(outcome_model="linear").fit(ds.data, graph=ds.graph)
    assert set(est.prep_.adjustment) == {"x1", "x2", "x3"}
    assert est.prep_.adjustment_source.startswith("graph")


def test_graph_rejects_an_invalid_user_set(ds):
    with pytest.raises(cf.NotIdentified, match="not a valid adjustment set"):
        AIPW(covariates=["x1"]).fit(ds.data, graph=ds.graph)


def test_hidden_confounder_in_graph_is_not_identified():
    ds = confounded_binary(500, 0, hidden=1.0)
    with pytest.raises(cf.NotIdentified):
        AIPW().fit(ds.data, graph=ds.graph)


def test_front_door_graph_is_refused_with_a_reason():
    from causal_finder.simulate import SCM, Linear, Threshold, simulate

    scm = SCM(
        {
            "u": Linear({}),
            "t": Threshold({"u": 1.0}),
            "m": Linear({"t": 1.0}),
            "y": Linear({"m": 1.0, "u": 1.0}),
        },
        hidden={"u"},
    )
    ds = simulate(scm, 300, 0, treatment="t", outcome="y")
    with pytest.raises(cf.NotIdentified, match="front-door"):
        AIPW().fit(ds.data, graph=ds.graph)


def test_no_effect_graph_is_reported():
    from causal_finder.simulate import SCM, Linear, Threshold, simulate

    scm = SCM({"x": Linear({}), "t": Threshold({"x": 1.0}), "y": Linear({"x": 1.0})})
    ds = simulate(scm, 2_000, 0, treatment="t", outcome="y")
    res = AIPW(outcome_model="linear", random_state=0).fit(ds.data, graph=ds.graph).estimate()
    assert res.diagnostics["graph_implies_no_effect"].value is True
    assert abs(res.estimate) < 4 * res.uncertainty.se


def test_categorical_covariates_are_one_hot_encoded():
    ds = cf.simulate.worlds.churn(2_000, random_state=0)
    est = RegressionAdjustment().fit(ds.data)
    assert "segment=affluent" in est.prep_.feature_names and "segment=sme" in est.prep_.feature_names
    assert "segment=mass" not in est.prep_.feature_names


def test_no_covariates_aipw_reduces_to_difference_in_means():
    ds = randomized_binary(1_000, 2)
    data = cf.CausalData(ds.data.frame, treatment="t", outcome="y")
    a = AIPW(outcome_model="linear", propensity_model="linear", random_state=0).fit(data).estimate()
    d = DifferenceInMeans().fit(data).estimate()
    # with no covariates, out-of-fold arm means and shares: equal up to fold noise
    assert a.estimate == pytest.approx(d.estimate, abs=0.02)


# --------------------------------------------------------------------------- cross-fitting
class _Memoriser(BaseEstimator, RegressorMixin):
    """Predicts the training target for rows it has seen, and NaN otherwise."""

    def fit(self, X, y):
        self.seen_ = {tuple(r): v for r, v in zip(X, y, strict=True)}
        return self

    def predict(self, X):
        return np.array([self.seen_.get(tuple(r), -999.0) for r in X])


def test_out_of_fold_predictions_never_come_from_a_model_that_saw_the_row():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = rng.normal(size=200)
    data = cf.CausalData(pd.DataFrame(X, columns=["a", "b"]).assign(y=y))
    folds = list(data.folds(5, random_state=0))
    pred, models = predict_out_of_fold(_Memoriser(), X, y, folds)
    assert np.all(pred == -999.0)
    assert len(models) == 5


def test_check_folds():
    with pytest.raises(ValueError, match="overlap"):
        check_folds([(np.array([0, 1]), np.array([1, 2]))], 3)
    with pytest.raises(ValueError, match="exactly once"):
        check_folds([(np.array([0]), np.array([1]))], 3)


class _ConstClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


def test_missing_class_in_a_fold_gets_zero_probability():
    X = np.zeros((6, 1))
    y = np.array([0, 0, 1, 1, 2, 0])
    folds = [(np.array([0, 1, 2, 3]), np.array([4, 5])), (np.array([4, 5]), np.array([0, 1, 2, 3]))]
    p, _ = predict_out_of_fold(_ConstClassifier(), X, y, folds, proba=True, classes=[0, 1, 2])
    np.testing.assert_allclose(p[4], [0.5, 0.5, 0.0])  # trained on classes 0 and 1
    np.testing.assert_allclose(p[0], [0.5, 0.0, 0.5])  # trained on classes 0 and 2
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


# --------------------------------------------------------------------------- score algebra
def test_aipw_with_true_nuisances_is_the_oracle_estimator():
    ds = confounded_binary(4_000, 3)
    f = ds.full
    e = true_propensity(ds)
    x1, x2, x3 = f["x1"].to_numpy(), f["x2"].to_numpy(), f["x3"].to_numpy()
    mu1 = 1 + (2 + x1) + x1 + 0.5 * x2 - x3
    mu0 = 1 + x1 + 0.5 * x2 - x3
    t, y = f["t"].to_numpy() == 1, f["y"].to_numpy()
    est, psi = aipw_score(y, t, ~t, mu1, mu0, e, 1 - e, "all")
    assert est == pytest.approx(np.mean(mu1 - mu0 + t * (y - mu1) / e - (~t) * (y - mu0) / (1 - e)))
    assert abs(psi.mean()) < 1e-12
    truth = ds.truth.answer(cf.ATE("t", "y", scope="superpopulation"))
    assert abs(est - truth) < 4 * np.sqrt(np.mean(psi**2) / len(psi))
    # with the outcome model exactly right, the ATT score gives E[Y(1)-Y(0) | T=1] up to noise
    att, psi_t = aipw_score(y, t, ~t, mu1, mu0, e, 1 - e, "treated")
    assert abs(att - (2 + x1[t]).mean()) < 4 * np.sqrt(np.mean(psi_t**2) / len(psi_t))


def test_ipw_hajek_equals_horvitz_thompson_when_weights_average_to_one():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    a = np.array([True, False, True, False])
    e = np.full(4, 0.5)
    h, _ = ipw_score(y, a, ~a, e, 1 - e, "all", normalize=True)
    ht, _ = ipw_score(y, a, ~a, e, 1 - e, "all", normalize=False)
    assert h == pytest.approx(ht) == pytest.approx(-1.0)


def test_att_and_atc_weights_on_a_two_stratum_example():
    """Exact check: one binary confounder, known propensities, stratum-wise truth."""
    # stratum 0: e=0.2, effect 1; stratum 1: e=0.8, effect 3
    rows = []
    for s, e, eff in ((0, 0.2, 1.0), (1, 0.8, 3.0)):
        n_t, n_c = round(100 * e), round(100 * (1 - e))
        rows += [(s, 1, 10 * s + eff, e)] * n_t + [(s, 0, 10 * s, e)] * n_c
    s, t, y, e = map(np.array, zip(*rows, strict=True))
    a = t == 1
    # ATT = mean effect among treated = (20*1 + 80*3)/100 = 2.6, ATC = (80*1 + 20*3)/100 = 1.4, ATE = 2
    for norm in (True, False):
        assert ipw_score(y, a, ~a, e, 1 - e, "treated", norm)[0] == pytest.approx(2.6)
        assert ipw_score(y, a, ~a, e, 1 - e, "control", norm)[0] == pytest.approx(1.4)
        assert ipw_score(y, a, ~a, e, 1 - e, "all", norm)[0] == pytest.approx(2.0)
    mu1, mu0 = 10 * s + np.where(s == 1, 3.0, 1.0), 10.0 * s
    assert aipw_score(y, a, ~a, mu1, mu0, e, 1 - e, "treated")[0] == pytest.approx(2.6)
    assert aipw_score(y, a, ~a, mu1, mu0, e, 1 - e, "control")[0] == pytest.approx(1.4)
    # doubly robust: a wrong outcome model with the right propensity still gives the truth here
    z = np.zeros_like(y)
    assert aipw_score(y, a, ~a, z, z, e, 1 - e, "all")[0] == pytest.approx(2.0)
    assert aipw_score(y, a, ~a, z, z, e, 1 - e, "treated")[0] == pytest.approx(2.6)
    assert aipw_score(y, a, ~a, z, z, e, 1 - e, "control")[0] == pytest.approx(1.4)
    # and a wrong propensity with the right outcome model too
    half = np.full_like(e, 0.5)
    assert aipw_score(y, a, ~a, mu1, mu0, half, half, "all")[0] == pytest.approx(2.0)


def test_regression_adjustment_matches_lin_interacted_ols():
    """The point estimate equals the coefficient on t in y ~ t * (x - mean(x)) (Lin, 2013)."""
    ds = confounded_binary(1_000, 4)
    f = ds.data.frame
    X = f[["x1", "x2", "x3"]].to_numpy()
    Xc = X - X.mean(axis=0)
    t = f["t"].to_numpy()
    D = np.column_stack([np.ones(len(t)), t, Xc, t[:, None] * Xc])
    beta = np.linalg.lstsq(D, f["y"].to_numpy(), rcond=None)[0]
    res = RegressionAdjustment().fit(ds.data).estimate()
    assert res.estimate == pytest.approx(beta[1], abs=1e-10)


# --------------------------------------------------------------------------- diagnostics
def test_overlap_warnings_fire_with_poor_overlap_and_not_with_good():
    good = IPW(random_state=0).fit(confounded_binary(3_000, 5, overlap=0.5).data).estimate()
    bad = IPW(random_state=0).fit(confounded_binary(3_000, 5, overlap=4.0).data).estimate()
    assert good.diagnostics["overlap"].status is cf.Status.PASS
    assert good.diagnostics["effective_sample_size"].status is cf.Status.PASS
    assert bad.diagnostics["overlap"].status is cf.Status.WARN
    assert bad.diagnostics["propensity_clipping"].status is cf.Status.WARN
    assert bad.diagnostics["effective_sample_size"].status is cf.Status.WARN


def test_overlap_warning_is_raised_as_python_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        AIPW(outcome_model="linear", random_state=0).fit(confounded_binary(3_000, 5, overlap=4.0).data).estimate()
    assert any(issubclass(x.category, cf.AssumptionWarning) and "overlap" in str(x.message) for x in w)


def test_weighted_balance_is_good_when_the_propensity_model_is_right(ds):
    res = IPW(random_state=0).fit(ds.data).estimate()
    assert res.diagnostics["weighted_balance"].status is cf.Status.PASS
    raw = RegressionAdjustment().fit(ds.data).estimate().diagnostics["raw_balance"]
    assert raw.value["max_abs_smd"] > 0.1  # the world is confounded


def test_difference_in_means_flags_confounding_but_not_randomisation():
    conf = DifferenceInMeans().fit(confounded_binary(3_000, 6).data).estimate()
    rand = DifferenceInMeans().fit(randomized_binary(3_000, 6).data).estimate()
    assert conf.diagnostics["randomization_balance"].status is cf.Status.WARN
    assert rand.diagnostics["randomization_balance"].status is cf.Status.PASS


def test_nuisance_fit_is_reported(ds):
    res = AIPW(outcome_model="linear", random_state=0).fit(ds.data).estimate()
    v = res.diagnostics["nuisance_fit"].value
    assert v["outcome_r2[1]"] > 0.5 and v["propensity_skill"] > 0.05
    assert v["outcome_model"] == "LinearRegression"


def test_interference_is_flagged_on_network_data():
    ds = randomized_binary(200, 0)
    net = np.zeros((200, 200))
    net[0, 1] = net[1, 0] = 1
    data = cf.CausalData(ds.data.frame, treatment="t", outcome="y", covariates=["x"], network=net)
    res = DifferenceInMeans().fit(data).estimate()
    assert res.diagnostics["interference"].status is cf.Status.WARN


def test_plr_reports_little_treatment_variation():
    from causal_finder.simulate import SCM, Custom, Gaussian, Linear, simulate

    scm = SCM(
        {
            "x": Linear({}, noise=Gaussian(1.0)),
            "d": Custom(lambda pa, u: pa["x"] + 0.05 * u, parents=("x",), noise=Gaussian(1.0)),
            "y": Linear({"d": 1.0, "x": 1.0}),
        }
    )
    ds = simulate(scm, 2_000, 0, treatment="d", outcome="y", covariates=["x"])
    res = DML("plr", outcome_model="linear", treatment_model="linear").fit(ds.data).estimate()
    assert res.diagnostics["treatment_variation"].status is cf.Status.WARN


def test_linear_propensity_shortcut_is_the_unpenalised_mle_without_deprecation_warnings():
    """scikit-learn 1.10 deprecated LogisticRegression's C (removed in 1.14); the shortcut must not use it there."""
    from causal_finder.estimation import make_model

    rng = np.random.default_rng(0)
    X = rng.normal(size=(2_000, 3))
    y = (rng.random(2_000) < 1 / (1 + np.exp(-(0.3 + X @ [1.0, -0.5, 0.2])))).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        model = make_model("linear", "binary", 0).fit(X, y)
    # Newton-Raphson maximum likelihood by hand
    Z = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(4)
    for _ in range(25):
        p = 1 / (1 + np.exp(-Z @ beta))
        beta += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (y - p))
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], 1 / (1 + np.exp(-Z @ beta)), atol=1e-5)
