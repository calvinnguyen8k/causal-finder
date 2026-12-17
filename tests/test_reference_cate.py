"""CATE learners and uplift curves against CausalML and EconML (marker ``reference``).

- T- and S-learners with least squares equal CausalML's ``BaseTRegressor`` and
  ``BaseSRegressor`` exactly.
- X- and R-learners agree with CausalML's (correlation above 0.999); they
  differ only in cross-fitting details.
- The DR learner agrees with CausalML's ``BaseDRRegressor`` when both use the
  same propensities (correlation above 0.99), and with EconML's
  ``LinearDRLearner`` given the same folds (correlation above 0.99, slope
  within one standard error). With its default propensity model (clipped at
  0.001) CausalML's DR learner was far off the truth in this world; see
  docs/estimation.md.
- Qini and cumulative-gain curves equal CausalML's ``get_qini`` and ``get_cumgain``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary
from sklearn.linear_model import LinearRegression

from causal_finder.estimation import DRLearner, RLearner, SLearner, TLearner, XLearner, make_model
from causal_finder.evaluate import uplift_curves

pytestmark = pytest.mark.reference
meta = pytest.importorskip("causalml.inference.meta")
COVS = ["x1", "x2", "x3"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture(scope="module", params=[7, 8])
def split(request):
    ds = confounded_binary(3_000, request.param)
    tr, te = ds.split(0.5, random_state=0)
    f, g = tr.data.frame, te.data.frame
    return tr, te, f[COVS].to_numpy(), f["t"].to_numpy(), f["y"].to_numpy(), g[COVS].to_numpy()


def _ours(learner, tr, te):
    return learner.fit(tr.data).estimate().predict(te.data)[1].to_numpy()


@pytest.mark.parametrize(("ours", "theirs"), [(TLearner, "BaseTRegressor"), (SLearner, "BaseSRegressor")])
def test_t_and_s_learners_equal_causalml(split, ours, theirs):
    tr, te, X, t, y, Xt = split
    ref = getattr(meta, theirs)(learner=LinearRegression())
    ref.fit(X, t, y)
    np.testing.assert_allclose(_ours(ours(outcome_model="linear"), tr, te), ref.predict(Xt).ravel(), atol=1e-8)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (lambda: XLearner(outcome_model="linear", final_model="linear"), "BaseXRegressor"),
        (lambda: RLearner(outcome_model="linear"), "BaseRRegressor"),
    ],
)
def test_x_and_r_learners_agree_with_causalml(split, ours, theirs):
    tr, te, X, t, y, Xt = split
    ref = getattr(meta, theirs)(learner=LinearRegression())
    ref.fit(X, t, y)
    assert np.corrcoef(_ours(ours(), tr, te), ref.predict(Xt).ravel())[0, 1] > 0.999


def test_dr_learner_agrees_with_causalml_given_the_same_propensities(split):
    tr, te, X, t, y, Xt = split
    est = DRLearner(outcome_model="linear", random_state=0).fit(tr.data)
    ref = meta.BaseDRRegressor(learner=LinearRegression())
    ref.fit(X, t, y, p=np.clip(est.rep_["e"][:, 1], 0.01, 0.99), seed=0)
    assert np.corrcoef(est.predict(te.data)[1], ref.predict(Xt).ravel())[0, 1] > 0.99


def test_dr_learner_agrees_with_econml(split):
    econml_dr = pytest.importorskip("econml.dr")
    tr, te, X, t, y, Xt = split
    est = DRLearner(outcome_model="linear", random_state=0).fit(tr.data)
    ref = econml_dr.LinearDRLearner(
        model_regression=make_model("linear", "continuous"),
        model_propensity=make_model("linear", "binary"),
        cv=[tuple(f) for f in est.rep_["folds"]],
        min_propensity=0.01,
    )
    ref.fit(y, t, X=X)
    assert np.corrcoef(est.predict(te.data)[1], ref.effect(Xt))[0, 1] > 0.99
    coef = est.coefficients(1)
    assert abs(coef.loc["x1", "coef"] - float(np.ravel(ref.coef_(T=1))[0])) < coef.loc["x1", "se"]


def test_curves_equal_causalml(split):
    metrics = pytest.importorskip("causalml.metrics")
    tr, te, *_ = split
    g = te.data.frame
    s = np.random.default_rng(0).normal(size=len(g))  # continuous scores: no ties to break differently
    df = pd.DataFrame({"y": g["y"].to_numpy(), "w": g["t"].to_numpy(), "m": s})
    ours = uplift_curves(s, g["t"].to_numpy() == 1, g["y"].to_numpy())
    both = (ours["n_t"] > 0) & (ours["n_c"] > 0)
    q = metrics.get_qini(df, outcome_col="y", treatment_col="w")["m"]
    gain = metrics.get_cumgain(df, outcome_col="y", treatment_col="w")["m"]
    np.testing.assert_allclose(ours.loc[both, "qini"], q.loc[ours.index[both]], atol=1e-9)
    np.testing.assert_allclose(ours.loc[both, "gain"], gain.loc[ours.index[both]], atol=1e-9)
