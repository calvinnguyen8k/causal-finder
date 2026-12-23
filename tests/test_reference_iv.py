"""Instrumental variables against linearmodels and DoWhy (marker ``reference``).

- Two-stage least squares coefficients and robust (HC0, HC1) and cluster-robust (CR1) standard errors
  equal linearmodels' ``IV2SLS`` (``debiased=False`` is HC0, ``debiased=True`` is HC1 / CR1).
- The robust first-stage F statistic equals linearmodels' partial F (Wald form) for one instrument.
- The Wald estimator equals DoWhy's instrumental-variable estimate.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.estimation import TwoStageLS, Wald

pytestmark = pytest.mark.reference


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def world(n=3000, seed=0, n_instruments=2):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, n_instruments))
    u = rng.standard_normal(n)
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    d = Z @ np.linspace(0.5, 1.0, n_instruments) + u + 0.4 * x1 + rng.standard_normal(n)
    y = 1.5 * d + 2 * u + x1 - x2 + rng.standard_normal(n) * (1 + np.abs(x1))
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "g": rng.integers(0, 80, n)})
    for j in range(n_instruments):
        df[f"z{j}"] = Z[:, j]
    return df


@pytest.mark.parametrize(
    "cov_type, lm_kwargs",
    [("HC0", {"cov_type": "robust", "debiased": False}), ("HC1", {"cov_type": "robust", "debiased": True})],
)
def test_tsls_equals_linearmodels(cov_type, lm_kwargs):
    lm = pytest.importorskip("linearmodels")
    df = world()
    data = cf.CausalData(df, treatment="d", outcome="y", covariates=["x1", "x2"])
    ours = TwoStageLS(["z0", "z1"], cov_type=cov_type).fit(data)
    r = ours.estimate()
    exog = df[["x1", "x2"]].assign(const=1.0)
    ref = lm.IV2SLS(df["y"], exog, df["d"], df[["z0", "z1"]]).fit(**lm_kwargs)
    assert r.estimate == pytest.approx(ref.params["d"], rel=1e-10)
    assert r.uncertainty.se == pytest.approx(ref.std_errors["d"], rel=1e-8)
    beta = ours.fit_["beta"]
    assert beta[1] == pytest.approx(ref.params["const"], rel=1e-8)


def test_cluster_robust_tsls_equals_linearmodels():
    lm = pytest.importorskip("linearmodels")
    df = world(seed=1)
    data = cf.CausalData(df, treatment="d", outcome="y", covariates=["x1", "x2"])
    r = TwoStageLS(["z0", "z1"], cluster="g").fit(data).estimate()
    exog = df[["x1", "x2"]].assign(const=1.0)
    ref = lm.IV2SLS(df["y"], exog, df["d"], df[["z0", "z1"]]).fit(cov_type="clustered", clusters=df["g"], debiased=True)
    assert r.estimate == pytest.approx(ref.params["d"], rel=1e-10)
    assert r.uncertainty.se == pytest.approx(ref.std_errors["d"], rel=1e-8)


def test_first_stage_f_equals_linearmodels_partial_f():
    lm = pytest.importorskip("linearmodels")
    df = world(seed=2, n_instruments=1)
    data = cf.CausalData(df, treatment="d", outcome="y", covariates=["x1", "x2"])
    ours = TwoStageLS("z0", cov_type="HC0").fit(data)
    exog = df[["x1", "x2"]].assign(const=1.0)
    ref = lm.IV2SLS(df["y"], exog, df["d"], df[["z0"]]).fit(cov_type="robust", debiased=False)
    diag = ref.first_stage.diagnostics
    # linearmodels' partial F is its robust Wald statistic over the number of instruments (here one)
    assert ours.first_["F"] == pytest.approx(float(diag.loc["d", "f.stat"]), rel=1e-6)


def test_wald_equals_dowhy_iv():
    dowhy = pytest.importorskip("dowhy")
    rng = np.random.default_rng(3)
    n = 20_000
    z = rng.integers(0, 2, n)
    u = rng.standard_normal(n)
    d = ((0.8 * z + 0.6 * u + rng.standard_normal(n)) > 0.5).astype(int)
    y = 1.0 * d + u + rng.standard_normal(n)
    df = pd.DataFrame({"z": z, "d": d, "y": y})
    ours = Wald("z").fit(cf.CausalData(df, treatment="d", outcome="y")).estimate()
    model = dowhy.CausalModel(data=df, treatment="d", outcome="y", instruments=["z"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    ref = model.estimate_effect(estimand, method_name="iv.instrumental_variable")
    assert ours.estimate == pytest.approx(float(ref.value), rel=1e-8)


@pytest.mark.parametrize("cov_type,lm_kwargs", [("HC0", {"debiased": False}), ("HC1", {"debiased": True})])
def test_rollout_effect_equals_linearmodels_iv_times_the_delivery_rate(cov_type, lm_kwargs):
    """Pass mark 6 of docs/design.md, Section 10.12.8: agreement to 1e-8."""
    lm = pytest.importorskip("linearmodels")
    from causal_finder.experiments import CampaignEstimator

    ds = cf.simulate.worlds.campaign_2x2(
        n_base=60_000, volume=10_000, holdout_share=0.3, random_state=0, non_delivery=0.1,
        contamination={"rule": 0.05, "model": 0.15}, contamination_by="baseline",
    )  # fmt: skip
    res = CampaignEstimator(ds.design, cov_type=cov_type).fit(ds.data).estimate()
    f = ds.data.frame
    for arm in ("rule", "model"):
        g = f[f["selection_arm"] == arm].astype({"converted": float, "contacted": float})
        z = (g["group"] == "campaign").astype(float)
        iv = lm.IV2SLS(g["converted"], np.ones(len(g)), g["contacted"], z).fit(cov_type="robust", **lm_kwargs)
        delivery = g.loc[z == 1, "contacted"].mean()
        row = res.row(f"campaign effect ({arm}), rollout")
        assert row["estimate"] == pytest.approx(iv.params["contacted"] * delivery, rel=1e-8)
        # the delivery rate is itself estimated, which moves the error a little
        assert row["se"] == pytest.approx(iv.std_errors["contacted"] * delivery, rel=0.02)
