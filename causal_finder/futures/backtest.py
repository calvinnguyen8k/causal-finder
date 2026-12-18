#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (causalsim/futures/backtest.py). Modified for causal-finder:
# scores kept as a table (also per unit), any interval level, skipped observations counted
# instead of printed, and a rolling-origin backtest that refits a ScenarioSimulator on the
# history before each origin only.
"""Backtests: score forecasts against what was then observed.

A model that cannot retrodict the recent past has no standing to forecast,
and its backtest score belongs next to every forecast it produces.

- :func:`backtest` scores a declared :class:`~causal_finder.futures.TemporalSCM`
  against observed anchors ``{node: {step: value}}``: whether the declared
  mechanism reproduces them, and whether the stated intervals are calibrated
  rather than merely wide.
- :func:`rolling_origin` refits a :class:`~causal_finder.futures.ScenarioSimulator`
  at each origin on the rows **before** that origin only, forecasts the next
  steps, and scores every unit's observed values. Rows at or after the origin
  are removed before fitting, so they cannot leak into the forecast.

Calibration is judged with an exact binomial test of the coverage against
the nominal level. Scores on one path (and units sharing a shock) are
correlated, so the test is a guide, not an exact test.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.data import CausalData
from ..core.query import Scenario

_COLUMNS = ["origin", "variable", "step", "unit", "observed", "predicted", "lower", "upper", "inside"]


class BacktestResult:
    """Scores of forecasts against observations, one row per observed value.

    ``scores`` has the columns origin, variable, step, unit, observed,
    predicted (the forecast mean), lower, upper (the interval at ``level``)
    and inside. Observations that are missing are kept with ``inside`` NaN
    and left out of every summary.
    """

    def __init__(self, scores: pd.DataFrame, level: float = 0.9, skipped: int = 0, forecasts: dict | None = None):
        self.scores = scores.reset_index(drop=True)
        self.level = level
        self.skipped = skipped
        self.forecasts = forecasts or {}

    @property
    def _scored(self) -> pd.DataFrame:
        return self.scores[self.scores["observed"].notna()]

    @property
    def coverage(self) -> float:
        """Share of observations inside their interval."""
        s = self._scored
        return float(s["inside"].astype(float).mean()) if len(s) else float("nan")

    @property
    def mae(self) -> float:
        s = self._scored
        return float(np.mean(np.abs(s["predicted"] - s["observed"]))) if len(s) else float("nan")

    @property
    def bias(self) -> float:
        """Mean forecast minus observed."""
        s = self._scored
        return float(np.mean(s["predicted"] - s["observed"])) if len(s) else float("nan")

    @property
    def mape(self) -> float:
        """Mean absolute percentage error over observations that are not zero."""
        s = self._scored
        s = s[s["observed"] != 0]
        return float(np.mean(np.abs((s["predicted"] - s["observed"]) / s["observed"]))) if len(s) else float("nan")

    def coverage_p_value(self) -> float:
        """Two-sided exact binomial p-value of the coverage against the nominal level."""
        s = self._scored
        n = len(s)
        if n == 0:
            return float("nan")
        k = int(s["inside"].astype(bool).sum())
        if n > 2000:  # normal approximation; the exact sum is slow and equal to it here
            from scipy import stats

            z = (k - n * self.level) / np.sqrt(n * self.level * (1 - self.level))
            return float(2 * stats.norm.sf(abs(z)))
        from scipy import stats

        # scipy's pmf works in logs; comb(n, j) as a float overflows from about n = 1030
        pmf = stats.binom.pmf(np.arange(n + 1), n, self.level)
        return float(min(1.0, pmf[pmf <= pmf[k] * (1 + 1e-9)].sum()))

    def calibration_note(self) -> str:
        c = self.coverage
        n = len(self._scored)
        if np.isnan(c):
            return "no observations scored"
        if n < 5:
            return f"Only {n} observations scored: too few to say anything about calibration."
        p = self.coverage_p_value()
        nominal = f"{self.level:.0%}"
        if p >= 0.05:
            return (
                f"Coverage {c:.1%} of {n} observations is consistent with the nominal {nominal} (binomial p = {p:.2f})."
            )
        if c > self.level:
            return (
                f"Intervals are too wide: {c:.1%} coverage of {n} observations is above the nominal {nominal} "
                f"(binomial p = {p:.3g})."
            )
        return (
            f"Intervals are too narrow: {c:.1%} coverage of {n} observations is below the nominal {nominal} "
            f"(binomial p = {p:.3g}); the model is more confident than its record justifies."
        )

    def by_origin(self) -> pd.DataFrame:
        s = self._scored.assign(err=lambda d: d["predicted"] - d["observed"])
        return s.groupby("origin").agg(
            n=("observed", "size"),
            coverage=("inside", lambda x: float(np.mean(x.astype(float)))),
            mae=("err", lambda e: float(np.mean(np.abs(e)))),
            bias=("err", "mean"),
        )

    def summary(self) -> str:
        lines = [
            f"Backtest: {len(self._scored)} observations from {self.scores['origin'].nunique()} origin(s)",
            f"  MAE:      {self.mae:.4g}",
            f"  Bias:     {self.bias:+.4g}",
            f"  Coverage: {self.coverage:.1%} inside the {self.level:.0%} interval",
            f"  {self.calibration_note()}",
        ]
        if self.skipped:
            lines.append(f"  {self.skipped} observation(s) outside the horizon were skipped")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "n": len(self._scored),
            "coverage": self.coverage,
            "coverage_p_value": self.coverage_p_value(),
            "mae": self.mae,
            "bias": self.bias,
            "skipped": self.skipped,
        }


def backtest(model, observations: dict, scenario: Scenario | None = None, level: float = 0.9) -> BacktestResult:
    """Score a declared model against observed anchors ``{node: {step: value}}``.

    Every anchor must be a node or lever of the model. Steps outside the
    horizon are counted in ``skipped`` rather than silently dropped.
    """
    run = model.run(scenario)
    rows, skipped = [], 0
    a = (1 - level) / 2
    for anchor, series in observations.items():
        if anchor not in run.series:
            raise KeyError(f"{anchor!r} is not a node in this model")
        for step, obs in series.items():
            step = int(step)
            if step not in run.steps:
                skipped += 1
                continue
            v = run.at(anchor, step)
            lo, hi = np.quantile(v, a), np.quantile(v, 1 - a)
            rows.append((run.steps[0], anchor, step, None, float(obs), float(v.mean()), lo, hi, bool(lo <= obs <= hi)))
    return BacktestResult(pd.DataFrame(rows, columns=_COLUMNS), level=level, skipped=skipped)


def rolling_backtest(cases: Iterable, level: float = 0.9) -> BacktestResult:
    """Pool backtests of declared models built for several origins.

    ``cases``: ``(label, model, observations)`` or ``(label, model, observations, scenario)``.
    Build each model with only the information available at its origin;
    that discipline belongs to the caller here (:func:`rolling_origin`
    enforces it for fitted simulators).
    """
    frames, skipped = [], 0
    for case in cases:
        label, model, obs = case[0], case[1], case[2]
        scen = case[3] if len(case) > 3 else None
        res = backtest(model, obs, scenario=scen, level=level)
        frames.append(res.scores.assign(origin=label))
        skipped += res.skipped
    if not frames:
        raise ValueError("rolling_backtest needs at least one case")
    return BacktestResult(pd.concat(frames), level=level, skipped=skipped)


def rolling_origin(
    simulator,
    data: CausalData,
    origins: Iterable[int],
    horizon: int | None = None,
    scenario: Scenario | None = None,
    variables: Iterable[str] | None = None,
    level: float = 0.9,
) -> BacktestResult:
    """Refit ``simulator`` at each origin on the rows before it, forecast, and score.

    For origin ``o``, the simulator is cloned and fitted on the rows with
    ``time < o`` (the others are removed from the data first), then
    forecasts ``horizon`` steps from ``o`` under ``scenario`` (default: no
    intervention, which is right when nothing was intervened on in that
    window). Every observed value of ``variables`` in the window is scored
    against its unit's interval at ``level``.
    """
    if data.time is None or data.unit is None:
        raise ValueError("the data needs unit= and time= roles")
    h = int(horizon if horizon is not None else simulator.horizon)
    frame = data.frame
    time = frame[data.time].to_numpy()
    rows, forecasts = [], {}
    a = (1 - level) / 2
    for o in sorted(int(x) for x in origins):
        train = data.subset(time < o)
        if len(train) == 0:
            raise ValueError(f"no history before origin {o}")
        est = clone(simulator).set_params(horizon=h).fit(train)
        if est.t_last_ != o - 1:
            raise ValueError(f"the history before origin {o} ends at step {est.t_last_}, not {o - 1}")
        res = est.estimate(scenario if scenario is not None else Scenario("baseline"))
        forecasts[o] = res
        vars_ = list(variables) if variables is not None else list(est.variables_)
        units = pd.Index(est.units_)
        window = frame[(time >= o) & (time < o + h)]
        u_pos = units.get_indexer(window[data.unit].to_numpy())
        s_pos = window[data.time].to_numpy() - o
        keep = u_pos >= 0
        for v in vars_:
            x = res.series[v]  # (steps, draws, units)
            lo = np.quantile(x, a, axis=1)
            hi = np.quantile(x, 1 - a, axis=1)
            m = x.mean(axis=1)
            obs = window[v].to_numpy(dtype=float)
            for i in np.flatnonzero(keep):
                si, ui = s_pos[i], u_pos[i]
                ob = obs[i]
                inside = bool(lo[si, ui] <= ob <= hi[si, ui]) if np.isfinite(ob) else np.nan
                rows.append((o, v, o + si, units[ui], ob, m[si, ui], lo[si, ui], hi[si, ui], inside))
    return BacktestResult(pd.DataFrame(rows, columns=_COLUMNS), level=level, forecasts=forecasts)
