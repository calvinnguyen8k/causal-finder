# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Scenario results: simulated trajectories per draw, intervals, and paired contrasts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.query import Scenario
from ..core.result import Check, Diagnostics, Provenance, Result, Uncertainty


@dataclass(frozen=True)
class ScenarioResult(Result):
    """Trajectories of every variable under one scenario.

    ``series[var]`` has shape ``(steps, draws)``, or ``(steps, draws, units)``
    when the simulation follows units. ``estimate`` is the mean trajectory (a
    frame, steps by variables; averaged over units too), and ``ci(level)`` its
    equal-tailed interval over draws. :meth:`contrast` subtracts another result
    draw by draw: with common random numbers that difference is the causal
    effect of switching scenarios, free of Monte Carlo noise.
    """

    steps: tuple = ()
    series: dict = field(default_factory=dict)
    params: Any = None
    fired: dict = field(default_factory=dict)

    @classmethod
    def from_series(
        cls,
        scenario: Scenario,
        series: dict,
        steps,
        support=None,
        fired=None,
        params=None,
        method: str = "",
        checks=(),
        assumptions=(),
        provenance: Provenance | None = None,
    ) -> ScenarioResult:
        steps = tuple(steps)
        series = {k: np.asarray(v, dtype=float) for k, v in series.items()}
        diag = Diagnostics()
        if support is not None:
            diag.add(support.check())
        if fired:
            diag.add(
                Check(
                    "structural_rules",
                    "pass",
                    {k: v for k, v in fired.items()},
                    message="structural rules changed the graph in some draws: "
                    + "; ".join(f"{k} from step {v[0][0]}" for k, v in fired.items()),
                )
            )
        for c in checks:
            diag.add(c)
        est = _frame(series, steps, lambda a: a.mean(axis=1))
        return cls(
            query=scenario,
            estimate=est,
            uncertainty=Uncertainty(kind="monte-carlo", interval=lambda level: _interval(series, steps, level)),
            diagnostics=diag,
            assumptions=tuple(assumptions),
            provenance=provenance or Provenance(method=method),
            steps=steps,
            series=series,
            params=params,
            fired=dict(fired or {}),
        )

    # ------------------------------------------------------------------ access
    @property
    def name(self) -> str:
        return self.query.name

    @property
    def n_draws(self) -> int:
        return next(iter(self.series.values())).shape[1]

    def __getitem__(self, var: str) -> np.ndarray:
        return self.series[var]

    def draws(self, var: str) -> np.ndarray:
        """``(steps, draws)``: per draw, averaged over units when there are units."""
        a = self.series[var]
        return a.mean(axis=2) if a.ndim == 3 else a

    def mean(self, var: str) -> np.ndarray:
        return self.draws(var).mean(axis=1)

    def interval(self, var: str, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        a = (1 - level) / 2
        d = self.draws(var)
        return np.quantile(d, a, axis=1), np.quantile(d, 1 - a, axis=1)

    def unit_interval(self, var: str, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        """``(steps, units)`` prediction intervals for each unit's own trajectory."""
        x = self.series[var]
        if x.ndim != 3:
            raise ValueError("this result has no units")
        a = (1 - level) / 2
        return np.quantile(x, a, axis=1), np.quantile(x, 1 - a, axis=1)

    def at(self, var: str, step: int) -> np.ndarray:
        """Per-draw values at a step label."""
        return self.draws(var)[self.steps.index(int(step))]

    def window(self, var: str, start: int | None = None, end: int | None = None, agg: str = "mean") -> np.ndarray:
        """A node aggregated over a span of steps, per draw (``agg`` in mean, sum, min, max, last)."""
        i0 = 0 if start is None else self.steps.index(start)
        i1 = len(self.steps) - 1 if end is None else self.steps.index(end)
        block = self.draws(var)[i0 : i1 + 1]
        fns = {"mean": np.mean, "sum": np.sum, "min": np.min, "max": np.max}
        if agg == "last":
            return block[-1]
        if agg not in fns:
            raise ValueError(f"agg must be one of {sorted(fns) + ['last']}")
        return fns[agg](block, axis=0)

    def contrast(self, other: ScenarioResult, name: str | None = None) -> ScenarioResult:
        """This scenario minus ``other``, draw by draw (and unit by unit).

        Both results must come from the same model, with the same draws and
        steps: then the difference uses common random numbers and is exactly
        zero for identical scenarios.
        """
        if self.steps != other.steps:
            raise ValueError("the two results cover different steps")
        common = [k for k in self.series if k in other.series]
        if any(self.series[k].shape != other.series[k].shape for k in common):
            raise ValueError("the two results have different numbers of draws or units; run them on the same model")
        same_params = _same_params(self.params, other.params)
        series = {k: self.series[k] - other.series[k] for k in common}
        check = Check(
            "common_random_numbers",
            "pass" if same_params else "warn",
            same_params,
            message="paired draw by draw: both scenarios used the same parameter draws and noise"
            if same_params
            else "the two results do not share their parameter draws, so the contrast mixes in Monte Carlo noise",
        )
        q = Scenario(name or f"{self.name} vs {other.name}")
        return ScenarioResult.from_series(
            q, series, self.steps, params=self.params, checks=[check], provenance=self.provenance
        )

    def to_frame(self, level: float = 0.9) -> pd.DataFrame:
        """Long format: step, variable, mean and interval."""
        rows = []
        for var in self.series:
            lo, hi = self.interval(var, level)
            m = self.mean(var)
            for i, s in enumerate(self.steps):
                rows.append((s, var, m[i], lo[i], hi[i]))
        return pd.DataFrame(rows, columns=["step", "variable", "mean", "lower", "upper"])

    def summary(self, variables=None, step: int | None = None) -> str:
        step = self.steps[-1] if step is None else step
        variables = variables or sorted(self.series)
        lines = [
            f"Scenario: {self.name}   step {step}   draws: {self.n_draws}",
            f"  {'variable':22s} {'mean':>9s}   90%",
        ]
        for v in variables:
            d = self.at(v, step)
            lines.append(f"  {v:22s} {d.mean():9.3f}   [{np.quantile(d, 0.05):.3f}, {np.quantile(d, 0.95):.3f}]")
        for c in self.diagnostics:
            lines.append(f"  [{c.status.value}] {c.name}: {c.message}")
        return "\n".join(lines)


def _frame(series, steps, fn) -> pd.DataFrame:
    cols = {}
    for k, a in series.items():
        a = a.mean(axis=2) if a.ndim == 3 else a
        cols[k] = fn(a)
    return pd.DataFrame(cols, index=pd.Index(steps, name="step"))


def _interval(series, steps, level):
    if not 0 < level < 1:
        raise ValueError("level is between 0 and 1")
    a = (1 - level) / 2
    return (
        _frame(series, steps, lambda x: np.quantile(x, a, axis=1)),
        _frame(series, steps, lambda x: np.quantile(x, 1 - a, axis=1)),
    )


def _same_params(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if a is b:
        return True
    ka, kb = set(a.keys()), set(b.keys())
    return ka == kb and all(np.array_equal(a[k], b[k]) for k in ka)
