"""Kaplan-Meier against lifelines (marker ``reference``).

- Survival curves equal lifelines' ``KaplanMeierFitter`` exactly, with ties and censoring, also weighted.
- Greenwood variance reproduces lifelines' log(-log) confidence interval.
- Restricted mean survival time equals ``lifelines.utils.restricted_mean_survival_time``.
"""

import numpy as np
import pytest

from causal_finder.estimation.survival import kaplan_meier

pytestmark = pytest.mark.reference


def sample(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    t = rng.weibull(1.3, n) * 10
    c = rng.uniform(2, 20, n)
    dur = np.minimum(t, c).round(1)  # rounding creates ties between events and censorings
    return dur, (t <= c).astype(int)


def test_kaplan_meier_equals_lifelines():
    lifelines = pytest.importorskip("lifelines")
    dur, ev = sample()
    ours = kaplan_meier(dur, ev)
    ref = lifelines.KaplanMeierFitter().fit(dur, ev)
    grid = np.linspace(0, 25, 501)
    np.testing.assert_allclose([ours.at(t) for t in grid], ref.survival_function_at_times(grid).to_numpy(), atol=1e-12)
    # lifelines' log(-log) interval from the Greenwood sum
    z = 1.959963984540054
    ci = ref.confidence_interval_
    for t in (2.0, 5.0, 9.0):
        s = ours.at(t)
        gw = ours.variance_at(t) / s**2
        v = np.sqrt(gw) / np.log(s)
        lo, hi = np.exp(-np.exp(np.log(-np.log(s)) - z * v)), np.exp(-np.exp(np.log(-np.log(s)) + z * v))
        row = ci.loc[ci.index <= t].iloc[-1]
        assert lo == pytest.approx(row.iloc[0], rel=1e-6)
        assert hi == pytest.approx(row.iloc[1], rel=1e-6)


def test_weighted_kaplan_meier_equals_lifelines():
    lifelines = pytest.importorskip("lifelines")
    dur, ev = sample(1, 800)
    w = np.random.default_rng(2).uniform(0.2, 3, len(dur))
    ours = kaplan_meier(dur, ev, weights=w)
    ref = lifelines.KaplanMeierFitter().fit(dur, ev, weights=w)
    grid = np.linspace(0, 20, 201)
    np.testing.assert_allclose([ours.at(t) for t in grid], ref.survival_function_at_times(grid).to_numpy(), atol=1e-10)


@pytest.mark.parametrize("horizon", [3.0, 7.5, 15.0])
def test_rmst_equals_lifelines(horizon):
    lifelines = pytest.importorskip("lifelines")
    from lifelines.utils import restricted_mean_survival_time

    dur, ev = sample(3)
    ref = restricted_mean_survival_time(lifelines.KaplanMeierFitter().fit(dur, ev), t=horizon)
    assert kaplan_meier(dur, ev).rmst(horizon) == pytest.approx(ref, rel=1e-6)
