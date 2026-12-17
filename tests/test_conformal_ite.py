"""ConformalITE: interval coverage of individual effects on held-out units.

- Weighted conformal quantile: equal weights give the usual split-conformal quantile; a test weight that
  dwarfs the calibration weights gives an unbounded interval.
- Calibration units (one outcome observed): coverage close to nominal under confounding and
  heteroscedastic noise, with normalised scores; new units: at least nominal (Bonferroni, conservative).
- Randomised treatment (propensity_model=None); fitted rows are refused for new-unit intervals.
- Slow: average coverage over repeated draws.
"""

import warnings

import numpy as np
import pytest

import causal_finder as cf
from causal_finder.core.exceptions import AssumptionWarning, LeakageError
from causal_finder.counterfactual import weighted_conformal_quantile
from causal_finder.simulate.mechanisms import Bernoulli, Custom, Gaussian, Linear, Threshold


def _y(pa, u):
    return pa["z"] + pa["t"] * (1 + pa["z"]) + np.sin(pa["w"]) + (0.5 + np.abs(pa["z"])) * u


WORLD = cf.simulate.SCM(
    {
        "z": Linear(),
        "w": Linear(),
        "t": Threshold({"z": 0.8}),
        "y": Custom(_y, ["z", "w", "t"], noise=Gaussian(1.0)),
    }
)


def _y_indep(pa, u):
    # each arm has its own noise, so the individual effect itself is noisy
    return pa["z"] + pa["t"] * (1 + pa["z"]) + np.where(pa["t"] == 1, u[:, 0], u[:, 1])


class _TwoNoises(Gaussian):
    def sample(self, n, rng):
        return rng.normal(0, 1, (n, 2))


INDEP = cf.simulate.SCM(
    {"z": Linear(), "t": Threshold({"z": 0.8}), "y": Custom(_y_indep, ["z", "t"], noise=_TwoNoises())}
)


def coverage(ds, level=0.9, seed=0, **kw):
    train, test = ds.split(test_size=0.25, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        m = cf.counterfactual.ConformalITE(random_state=seed, **kw).fit(train.data)
        res = m.estimate(cf.ITE("t", "y"))
    iv = m.predict_interval(test.data, level=level)
    ite_new = test.truth.ite(cf.ITE("t", "y"))
    new = float(((iv["lower"] <= ite_new) & (ite_new <= iv["upper"])).mean())
    lo, hi = res.ci(level)
    ite_cal = train.truth.ite(cf.ITE("t", "y")).loc[lo.index]
    cal = float(((lo <= ite_cal) & (ite_cal <= hi)).mean())
    return new, cal, m, res, iv


def test_weighted_quantile_matches_split_conformal():
    rng = np.random.default_rng(0)
    s = rng.exponential(size=99)
    q = weighted_conformal_quantile(s, np.ones(99), np.ones(3), 0.9)
    k = int(np.ceil((99 + 1) * 0.9))  # the k-th smallest score
    np.testing.assert_allclose(q, np.sort(s)[k - 1])
    assert np.isinf(weighted_conformal_quantile(s, np.ones(99), np.array([1e6]), 0.9)).all()
    with pytest.raises(ValueError):
        weighted_conformal_quantile(s, np.ones(99), np.ones(1), 1.0)


@pytest.mark.parametrize("score", ["absolute", "normalized"])
def test_coverage_on_held_out_and_calibration_units(score):
    ds = cf.simulate.simulate(WORLD, 6000, random_state=1, treatment="t", outcome="y", covariates=["z", "w"])
    new, cal, m, res, iv = coverage(ds, score=score)
    assert new >= 0.88
    assert 0.86 <= cal <= 0.94
    assert res.diagnostics["infinite_intervals"].status == "pass"
    assert res.uncertainty.kind == "conformal"
    assert len(res.estimate) == m.n_cal_
    _, test = ds.split(test_size=0.25, random_state=0)
    np.testing.assert_allclose(res.predict(test.data), iv["ite"].to_numpy())


def test_normalized_scores_adapt_the_width():
    ds = cf.simulate.simulate(WORLD, 6000, random_state=2, treatment="t", outcome="y", covariates=["z", "w"])
    *_, iv = coverage(ds, score="normalized")
    _, test = ds.split(test_size=0.25, random_state=0)
    z = test.data["z"].to_numpy()
    width = (iv["upper"] - iv["lower"]).to_numpy()
    assert width[np.abs(z) > 1.5].mean() > 1.5 * width[np.abs(z) < 0.3].mean()


def test_independent_noise_and_randomised_treatment():
    ds = cf.simulate.simulate(INDEP, 6000, random_state=3, treatment="t", outcome="y", covariates=["z"])
    new, cal, *_ = coverage(ds, outcome_model="linear")
    assert new >= 0.88 and 0.86 <= cal <= 0.94
    scm = cf.simulate.SCM({"z": Linear(), "t": Bernoulli(0.3), "y": Custom(_y_indep, ["z", "t"], noise=_TwoNoises())})
    ds = cf.simulate.simulate(scm, 4000, random_state=4, treatment="t", outcome="y", covariates=["z"])
    new, cal, m, res, _ = coverage(ds, outcome_model="linear", propensity_model=None)
    assert new >= 0.88 and 0.86 <= cal <= 0.94
    assert any("randomised" in a.name for a in res.assumptions)


def test_errors_and_leakage():
    ds = cf.simulate.simulate(WORLD, 1000, random_state=5, treatment="t", outcome="y", covariates=["z", "w"])
    m = cf.counterfactual.ConformalITE(outcome_model="linear", random_state=0).fit(ds.data)
    with pytest.raises(LeakageError):
        m.predict_interval(ds.data)
    with pytest.raises(TypeError, match="ITE"):
        m.estimate(cf.ATE("t", "y"))
    with pytest.raises(ValueError, match="score"):
        cf.counterfactual.ConformalITE(score="cqr").fit(ds.data)
    binary = cf.simulate.simulate(
        cf.simulate.SCM({"z": Linear(), "t": Threshold({"z": 1.0}), "y": Threshold({"t": 1.0})}),
        500,
        random_state=0,
        treatment="t",
        outcome="y",
        covariates=["z"],
    )
    with pytest.raises(ValueError, match="numeric outcome"):
        cf.counterfactual.ConformalITE().fit(binary.data)


@pytest.mark.slow
def test_average_coverage_over_draws():
    news, cals = [], []
    for r in range(40):
        ds = cf.simulate.simulate(INDEP, 3000, random_state=200 + r, treatment="t", outcome="y", covariates=["z"])
        new, cal, *_ = coverage(ds, seed=r, outcome_model="linear")
        news.append(new)
        cals.append(cal)
    assert np.mean(news) >= 0.9 - 0.005
    assert 0.885 <= np.mean(cals) <= 0.915
