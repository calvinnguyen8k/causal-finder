import json
import warnings

import numpy as np
import pytest

from causal_finder.core.base import Estimator
from causal_finder.core.data import CausalData
from causal_finder.core.exceptions import AssumptionWarning, NotFittedError
from causal_finder.core.query import ATE
from causal_finder.core.result import Check, Diagnostics, EffectResult, Status, Uncertainty


def test_uncertainty_intervals():
    u = Uncertainty(se=1.0, estimate=2.0)
    lo, hi = u.ci(0.95)
    assert lo == pytest.approx(2 - 1.959964, abs=1e-5) and hi == pytest.approx(2 + 1.959964, abs=1e-5)
    d = Uncertainty(draws=np.arange(1001.0), kind="bootstrap")
    assert d.ci(0.9) == pytest.approx((50.0, 950.0))
    with pytest.raises(ValueError):
        Uncertainty().ci()


def test_diagnostics_warn_and_summarise():
    d = Diagnostics([Check("a", "pass")])
    with pytest.warns(AssumptionWarning, match="overlap"):
        d.add(Check("overlap", Status.WARN, value=0.003, threshold=0.01, message="extreme propensities"))
    assert d.worst is Status.WARN and d["overlap"].value == 0.003 and "a" in d
    assert len(d.to_frame()) == 2


class Mean(Estimator):
    """A toy estimator to exercise the interface."""

    def __init__(self, shift: float = 0.0):
        self.shift = shift

    def _fit(self, data, graph):
        f = data.frame
        self.means_ = f.groupby(data.treatment)[data.outcome].mean()
        self.t_, self.y_ = data.treatment, data.outcome

    def _default_query(self):
        return ATE(self.t_, self.y_)

    def _estimate(self, query):
        est = self.means_[query.arm] - self.means_[query.reference] + self.shift
        return EffectResult(query, float(est), Uncertainty(se=0.1, estimate=float(est)), provenance=self._provenance())


def test_fit_estimate_interface(rng):
    import pandas as pd

    df = pd.DataFrame({"t": rng.integers(0, 2, 500)})
    df["y"] = 1.5 * df.t + rng.normal(size=500)
    m = Mean()
    with pytest.raises(NotFittedError):
        m.estimate()
    res = m.fit(CausalData(df, treatment="t", outcome="y")).estimate()
    assert abs(res.estimate - 1.5) < 0.4
    assert res.provenance.n_rows == 500 and res.provenance.method == "Mean"
    payload = json.loads(res.to_json())
    assert payload["query"]["type"] == "ATE" and payload["uncertainty"]["kind"] == "analytic"
    assert "estimate" in res.summary()
    from sklearn.base import clone

    assert clone(Mean(shift=2.0)).shift == 2.0


def test_fit_requires_causal_data():
    with pytest.raises(TypeError):
        Mean().fit(np.zeros((3, 2)))


def test_no_warnings_from_clean_results():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Diagnostics([Check("ok", "pass")])
