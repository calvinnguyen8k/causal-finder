# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Unit-level temporal SCMs: lagged mechanisms with stored noise.

Parents are written ``"x"`` for the same step and ``"x[t-k]"`` for ``k``
steps back. Each unit's noise is drawn once for the whole horizon, so a
scenario evaluated on the same noise is that unit's counterfactual
trajectory. Values before step 0 come from ``init``.

This engine is for simulation with exact truth. The scenario engine with
parameter uncertainty, declared extrapolation and backtests is
:mod:`causal_finder.futures`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy
from typing import Any

import numpy as np
import pandas as pd

from ..core.graph import TimeGraph
from ..core.query import Ramp, Scenario
from ..core.random import RandomState, check_random_state
from ..core.variables import VariableSpec
from .mechanisms import Mechanism, parse_parent

Init = float | np.ndarray | Callable[[int, np.random.Generator], np.ndarray]


class TemporalSCM:
    """A structural causal model unrolled over time.

    Categorical variables are held as codes ``0, 1, ...`` (the position of the
    level) in initial values, scenarios and trajectories.

    >>> from causal_finder.simulate.mechanisms import Linear
    >>> m = TemporalSCM({"x": Linear({"x[t-1]": 0.8}), "y": Linear({"x": 1.0, "y[t-1]": 0.5})})
    >>> m.graph.max_lag
    1
    """

    def __init__(self, mechanisms: Mapping[str, Mechanism], init: Mapping[str, Init] | None = None, hidden=()) -> None:
        self.mechanisms = dict(mechanisms)
        self.init = dict(init or {})
        self.hidden = frozenset(hidden)
        edges = []
        for node, mech in self.mechanisms.items():
            if mech.cross_unit:
                raise ValueError("cross-unit mechanisms are not supported in TemporalSCM yet")
            for p in mech.parents:
                name, lag = parse_parent(p)
                if name not in self.mechanisms:
                    raise KeyError(f"{node} has parent {name!r}, which has no mechanism")
                edges.append((name, node, lag))
        self.graph = TimeGraph(list(self.mechanisms), edges)
        self._order = self.graph.contemporaneous_order()
        self.specs = {
            n: VariableSpec(n, m.kind, levels=m.levels, observed=n not in self.hidden)
            for n, m in self.mechanisms.items()
        }
        self.mechanisms = {n: copy(m) for n, m in self.mechanisms.items()}  # another model may use the same objects
        for m in self.mechanisms.values():
            m.bind(self.specs)

    def sample_noise(self, n: int, n_steps: int, random_state: RandomState = None) -> dict:
        """Noise for ``n`` units over ``n_steps`` steps: ``{node: array of shape (n_steps, n, ...)}``."""
        rng = check_random_state(random_state)
        noise = {}
        for node in self._order:
            m = self.mechanisms[node]
            noise[node] = None if m.noise is None else np.stack([m.sample_noise(n, rng) for _ in range(n_steps)])
        init = {}
        for node, v in self.init.items():
            init[node] = (
                np.asarray(v(n, rng)) if callable(v) else np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
            )
        return {"steps": noise, "init": init, "n": n, "n_steps": n_steps}

    def evaluate(self, noise: dict, scenario: Scenario | Mapping[int, Mapping[str, Any]] | None = None) -> dict:
        """Trajectories ``{node: array (n_steps, n)}`` under a scenario's interventions.

        A scenario sets ``variable = value`` at a step and every later step until
        another value is given (``None`` releases it). A :class:`~causal_finder.core.query.Ramp`
        moves each unit from its value at the step before to the target.
        """
        plan = scenario.plan if isinstance(scenario, Scenario) else (scenario or {})
        n, T = noise["n"], noise["n_steps"]
        for t in plan:
            if not 0 <= t < T:
                raise ValueError(f"step {t} is outside the horizon 0..{T - 1}")
        values = {node: np.zeros((T, n)) for node in self._order}
        active: dict[str, Any] = {}
        for t in range(T):
            for k, v in plan.get(t, {}).items():
                if k not in self.mechanisms:
                    raise KeyError(f"{k} is not a variable of the model")
                if v is None:
                    active.pop(k, None)
                elif isinstance(v, Ramp):
                    base = values[k][t - 1].copy() if t > 0 else noise["init"].get(k, np.zeros(n))
                    active[k] = (v, t, base)
                else:
                    active[k] = v
            for node in self._order:
                if node in active:
                    v = active[node]
                    if isinstance(v, tuple):
                        ramp, t0, base = v
                        v = ramp.value(base, t - t0)
                    values[node][t] = np.broadcast_to(np.asarray(v, dtype=float), (n,))
                    continue
                m = self.mechanisms[node]
                pa = {}
                for p in m.parents:
                    name, lag = parse_parent(p)
                    if t - lag >= 0:
                        pa[p] = values[name][t - lag]
                    else:
                        pa[p] = noise["init"].get(name, np.zeros(n))
                u = None if noise["steps"][node] is None else noise["steps"][node][t]
                values[node][t] = m(pa, u, n)
        return values

    def to_frame(self, values: dict, hidden: bool = True) -> pd.DataFrame:
        """Long format: one row per unit and step."""
        T, n = next(iter(values.values())).shape
        cols = {"unit": np.tile(np.arange(n), T), "time": np.repeat(np.arange(T), n)}
        for node in self._order:
            if hidden or node not in self.hidden:
                cols[node] = values[node].reshape(-1)
        return pd.DataFrame(cols)

    def simulate(self, n: int, n_steps: int, random_state: RandomState = None) -> TemporalDataset:
        rng = check_random_state(random_state)
        noise = self.sample_noise(n, n_steps, rng)
        return TemporalDataset(self, noise, self.evaluate(noise))


class TemporalDataset:
    """Simulated trajectories plus exact scenario truth."""

    def __init__(self, scm: TemporalSCM, noise: dict, factual: dict) -> None:
        self.scm = scm
        self._noise = noise
        self.factual = factual
        self.frame = scm.to_frame(factual, hidden=False)

    def trajectory(self, scenario: Scenario | None = None, variable: str | None = None) -> pd.DataFrame | np.ndarray:
        """Every unit's trajectory under ``scenario`` (same noise), as ``{var: (steps, units)}`` or one array."""
        vals = self.scm.evaluate(self._noise, scenario)
        return vals[variable] if variable is not None else vals

    def scenario_effect(self, scenario: Scenario, baseline: Scenario | None, outcome: str) -> np.ndarray:
        """Mean over units of ``outcome`` under ``scenario`` minus under ``baseline``, per step."""
        a = self.trajectory(scenario, outcome)
        b = self.trajectory(baseline, outcome)
        return (a - b).mean(axis=1)
