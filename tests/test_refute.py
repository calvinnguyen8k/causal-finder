"""Refuters: a correct estimator passes them; estimators with known defects fail the right one."""

import warnings

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary

import causal_finder as cf
from causal_finder.core.base import Estimator
from causal_finder.core.result import EffectResult
from causal_finder.estimation import AIPW, DRLearner, RegressionAdjustment
from causal_finder.validate import data_subset, placebo_outcome, placebo_treatment, random_common_cause, refute


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cf.AssumptionWarning)
        yield


@pytest.fixture(scope="module")
def ds():
    return confounded_binary(2_000, 3)


class _Stub(Estimator):
    """Difference in means plus a defect: a constant bias, a bias per covariate, or a bias that grows with n."""

    def __init__(self, covariates=None, defect="none"):
        self.covariates = covariates
        self.defect = defect

    def _fit(self, data, graph):
        f = data.frame
        t, y = f[data.treatment].to_numpy(), f[data.outcome].to_numpy(dtype=float)
        self.dim_ = float(y[t == 1].mean() - y[t == 0].mean())
        self.n_cov_ = len(self.covariates) if self.covariates is not None else len(data.covariates)
        self.n_ = len(f)
        self.first_ = y[0]
        self.query_ = cf.ATE(data.treatment, data.outcome)

    def _default_query(self):
        return self.query_

    def _estimate(self, query):
        if self.defect == "never" or (self.defect == "sometimes" and self.first_ > 0):
            return EffectResult(query, float("nan"), uncertainty=None, provenance=self._provenance())
        bias = {
            "none": 0.0,
            "sometimes": 0.0,
            "constant": 1.0,
            "per_covariate": 0.5 * self.n_cov_,
            "size": self.n_ / 1000,
        }[self.defect]
        return EffectResult(query=query, estimate=self.dim_ + bias, uncertainty=None, provenance=self._provenance())


def test_refits_without_an_estimate_are_reported(ds):
    f = ds.data.frame.assign(**{ds.data.outcome: np.random.default_rng(0).normal(size=len(ds.data))})
    f = f.assign(**{ds.data.outcome: np.r_[-1.0, f[ds.data.outcome].to_numpy()[1:]]})
    data = cf.CausalData(f, treatment=ds.data.treatment, outcome=ds.data.outcome, covariates=ds.data.covariates)
    r = placebo_outcome(_Stub(defect="sometimes"), data, n_sims=20, random_state=0)
    lost = int(np.isnan(r.estimates).sum())
    assert 0 < lost < 20 and r.check.status is cf.Status.WARN
    assert f"{lost} of 20 refits gave no estimate" in r.check.message and np.isfinite(r.check.value["mean"])
    r = placebo_outcome(_Stub(defect="sometimes"), data, n_sims=2, random_state=3)
    assert np.isnan(r.estimates).sum() == 1 and "too few are left" in r.check.message
    with pytest.raises(ValueError, match="no valid estimate to test"):
        placebo_outcome(_Stub(defect="never"), data)


@pytest.mark.parametrize("make", [RegressionAdjustment, lambda: AIPW(outcome_model="linear", random_state=0)])
def test_a_correct_estimator_passes_every_refuter(ds, make):
    results = refute(make(), ds.data, n_sims=15, random_state=0)
    assert [r.name for r in results] == ["placebo_treatment", "placebo_outcome", "random_common_cause", "data_subset"]
    for r in results:
        assert r.check.status is cf.Status.PASS, r.summary()
        assert len(r.estimates) == 15
    pt = results[0]
    assert abs(pt.mean) < 0.1 and pt.check.value["p_value"] == pytest.approx(1 / 16)  # 2.0 beats every placebo
    assert results[2].mean == pytest.approx(results[2].original, abs=0.02)


def test_refuters_work_with_a_graph(ds):
    r = placebo_treatment(RegressionAdjustment(), ds.data, graph=ds.graph, n_sims=10, random_state=1)
    assert r.check.status is cf.Status.PASS
    rcc = random_common_cause(AIPW(outcome_model="linear", random_state=0), ds.data, graph=ds.graph, n_sims=3)
    assert rcc.check.status is cf.Status.PASS


def test_a_constant_bias_fails_the_placebo_tests(ds):
    bad = _Stub(defect="constant")
    assert placebo_treatment(bad, ds.data, n_sims=10, random_state=0).check.status is cf.Status.WARN
    assert placebo_outcome(bad, ds.data, n_sims=10, random_state=0).check.status is cf.Status.WARN
    assert data_subset(bad, ds.data, n_sims=10, random_state=0).check.status is cf.Status.PASS


def test_dependence_on_an_irrelevant_covariate_fails_random_common_cause(ds):
    r = random_common_cause(_Stub(defect="per_covariate"), ds.data, n_sims=3, random_state=0)
    assert r.check.status is cf.Status.WARN and r.mean - r.original == pytest.approx(0.5)


def test_dependence_on_sample_size_fails_data_subset(ds):
    r = data_subset(_Stub(defect="size"), ds.data, fraction=0.5, n_sims=10, random_state=0)
    assert r.check.status is cf.Status.WARN


def test_refuters_reject_unit_level_results_and_bad_arguments(ds):
    with pytest.raises(TypeError, match="average effects"):
        placebo_treatment(DRLearner(outcome_model="linear"), ds.data, query=cf.Uplift("t", "y", (1,), 0), n_sims=2)
    with pytest.raises(ValueError, match="fraction"):
        data_subset(RegressionAdjustment(), ds.data, fraction=1.0)
    with pytest.raises(ValueError, match="unknown refuter"):
        refute(RegressionAdjustment(), ds.data, tests=["nope"])


def test_refuters_do_not_change_the_data_or_the_estimator(ds):
    before = ds.data.frame.copy()
    est = RegressionAdjustment()
    refute(est, ds.data, n_sims=3, random_state=0)
    pd.testing.assert_frame_equal(ds.data.frame, before)
    assert not hasattr(est, "prep_")


def test_with_columns_replaces_and_adds():
    d = cf.CausalData(
        pd.DataFrame({"t": [0, 1, 0, 1], "y": [1.0, 2, 3, 4], "x": ["a", "b", "a", "b"]}), "t", "y", ["x"]
    )
    e = d.with_columns({"t": [1, 0, 1, 0], "z": np.arange(4.0)}, covariates=["x", "z"])
    assert e.frame["t"].tolist() == [1, 0, 1, 0] and e.covariates == ("x", "z") and e.kind("z") is cf.VarKind.CONTINUOUS
    assert d.frame["t"].tolist() == [0, 1, 0, 1] and "z" not in d.specs
    with pytest.raises(ValueError, match="outside its levels"):
        d.with_columns({"x": ["a", "c", "a", "b"]})
    with pytest.raises(ValueError, match="values for"):
        d.with_columns({"z": [1, 2]})
