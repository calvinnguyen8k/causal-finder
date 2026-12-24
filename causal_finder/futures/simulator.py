# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Scenario forecasts from a temporal model fitted to history.

:class:`ScenarioSimulator` takes a time graph (which variables drive which,
at which lags) and a panel of history (units observed over time), fits one
mechanism per variable, and simulates every unit forward from the end of its
history under a :class:`~causal_finder.core.query.Scenario`. Forecast
intervals carry both sources of uncertainty:

- **parameters**: each draw uses coefficients drawn from their sampling
  distribution (``N(beta_hat, cov)``, with the noise variance drawn from its
  scaled inverse chi-squared distribution);
- **noise**: each draw adds noise to every variable at every step, resampled
  from the fitted residuals (``noise="bootstrap"``) or Gaussian.

Every scenario estimated from the same fitted simulator uses the same
parameter draws and the same noise (common random numbers), so contrasts
between scenarios are causal contrasts, exactly zero for identical scenarios.

Assumptions: the time graph is right and has no hidden common causes
(including none between a unit's past and its noise); mechanisms are linear
in the parents with an intercept, the same for every unit and stable over
time; noise is independent over time and units. Intervening on a variable
outside the range it took in history is extrapolation, flagged by the
``support`` diagnostic.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import CausalMethod
from ..core.data import CausalData
from ..core.design import standardiser
from ..core.graph import TimeGraph
from ..core.query import Query, Ramp, Scenario
from ..core.result import Assumption, Check
from ..core.variables import VarKind
from .result import ScenarioResult


class ScenarioSimulator(CausalMethod):
    """Fit a linear temporal model from a panel and forecast scenarios.

    Parameters
    ----------
    graph : TimeGraph
        Variables and lagged edges ``(parent, child, lag)``; lag 0 edges must
        form a DAG. May also be given to ``fit``.
    horizon : int
        Steps to forecast after the end of the history.
    draws : int
        Monte Carlo draws per unit.
    noise : "bootstrap" or "gaussian"
        How each draw's noise is generated.
    parameter_uncertainty : bool
        Draw coefficients from their sampling distribution (default). With
        ``False`` only noise varies, and intervals are too narrow on short histories.
    random_state : int, optional
        Seeds the parameter draws and noise; the same for every scenario.

    Notes
    -----
    The data needs ``unit`` and ``time`` roles (``CausalData(df, unit=..., time=...)``),
    one row per unit and step, consecutive integer steps, and every unit
    observed at the last step. ``estimate(scenario)`` returns a
    :class:`~causal_finder.futures.result.ScenarioResult` whose series have
    shape ``(steps, draws, units)``; scenario steps are time labels, continuing
    those of the data.

    Examples
    --------
    >>> import causal_finder as cf
    >>> from causal_finder.simulate.mechanisms import Linear
    >>> world = cf.simulate.TemporalSCM({"x": Linear({"x[t-1]": 0.6}), "y": Linear({"x": 1.0, "y[t-1]": 0.5})})
    >>> ds = world.simulate(50, 40, random_state=0)
    >>> data = cf.CausalData(ds.frame, unit="unit", time="time")
    >>> sim = cf.futures.ScenarioSimulator(world.graph, horizon=5, draws=200, random_state=0).fit(data)
    >>> push = sim.estimate(cf.Scenario("push").at(40, x=2.0))
    >>> effect = push.contrast(sim.estimate(cf.Scenario("base"))).mean("y")
    >>> bool(abs(effect[0] - 2.0) < 0.2)
    True
    """

    def __init__(
        self,
        graph: TimeGraph | None = None,
        horizon: int = 12,
        draws: int = 500,
        noise: str = "bootstrap",
        parameter_uncertainty: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.graph = graph
        self.horizon = horizon
        self.draws = draws
        self.noise = noise
        self.parameter_uncertainty = parameter_uncertainty
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph) -> None:
        G = graph if graph is not None else self.graph
        if not isinstance(G, TimeGraph):
            raise TypeError("ScenarioSimulator needs a TimeGraph: ScenarioSimulator(graph=TimeGraph(...))")
        if self.noise not in ("bootstrap", "gaussian"):
            raise ValueError("noise is 'bootstrap' or 'gaussian'")
        if int(self.horizon) < 1 or int(self.draws) < 2:
            raise ValueError("horizon must be at least 1 and draws at least 2")
        if data.unit is None or data.time is None:
            raise ValueError("the data needs unit= and time= roles: CausalData(df, unit=..., time=...)")
        frame = data.frame
        variables = list(G.contemporaneous_order())
        for v in variables:
            if v not in frame.columns:
                raise KeyError(f"graph variable {v!r} is not in the data")
            if data.specs[v].kind not in (VarKind.CONTINUOUS, VarKind.COUNT, VarKind.BINARY):
                raise ValueError(f"{v!r} is {data.specs[v].kind.value}; the simulator models numeric variables")
        if frame[[data.unit, data.time, *variables]].isna().any().any():
            raise ValueError("the history has missing values in the graph's variables")
        t = frame[data.time].to_numpy()
        if not np.issubdtype(t.dtype, np.integer):
            raise ValueError("time must hold integer steps")
        units = pd.unique(frame[data.unit])
        t_min, t_max = int(t.min()), int(t.max())
        T = t_max - t_min + 1
        idx = pd.MultiIndex.from_arrays([frame[data.unit].to_numpy(), t - t_min])
        if not idx.is_unique:
            raise ValueError("each unit may appear once per step")
        cube = {}
        for v in variables:
            arr = np.full((T, len(units)), np.nan)
            u_pos = pd.Index(units).get_indexer(frame[data.unit].to_numpy())
            arr[t - t_min, u_pos] = frame[v].to_numpy(dtype=float)
            cube[v] = arr
        last = np.vstack([~np.isnan(cube[v][-1]) for v in variables]).all(axis=0)
        if not last.all():
            raise ValueError(f"{int((~last).sum())} units are not observed at the last step {t_max}")
        L = max(G.max_lag, 0)

        self.coef_, self.cov_, self.sigma2_, self.dof_, self.resid_, self.design_ = {}, {}, {}, {}, {}, {}
        self.support_, self._standard_ = {}, {}
        for v in variables:
            parents = sorted(G.parents(v), key=lambda pl: (pl[1], str(pl[0])))
            rows = []
            for lag_t in range(L, T):
                cols = [np.ones(len(units))] + [cube[p][lag_t - lag] for p, lag in parents]
                rows.append((np.column_stack(cols), cube[v][lag_t]))
            X = np.vstack([r[0] for r in rows])
            y = np.concatenate([r[1] for r in rows])
            ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
            X, y = X[ok], y[ok]
            k = X.shape[1]
            if len(y) <= k + 1:
                raise ValueError(f"too little history to fit {v!r}: {len(y)} complete rows for {k} coefficients")
            basis = standardiser(X)
            Xs = X @ basis
            P = np.linalg.pinv(Xs, rcond=1e-7)  # nearly identical parents share their coefficient
            beta = P @ y
            resid = y - Xs @ beta
            dof = len(y) - k
            s2 = float(resid @ resid / dof)
            cov = s2 * P @ P.T
            self.coef_[v], self.cov_[v], self.sigma2_[v], self.dof_[v] = basis @ beta, basis @ cov @ basis.T, s2, dof
            self._standard_[v] = (basis, cov)  # drawing from cov_ itself loses columns with large units
            self.resid_[v] = resid
            self.design_[v] = parents
            self.support_[v] = (float(np.min(cube[v][~np.isnan(cube[v])])), float(np.max(cube[v][~np.isnan(cube[v])])))
        self.variables_ = variables
        self.units_ = units
        self.t_last_ = t_max
        self.history_ = {v: cube[v][T - max(L, 1) :] for v in variables}  # at least the last step, for ramps
        self.max_lag_ = L
        self.time_graph_ = G

    # ------------------------------------------------------------------ simulate
    def _default_query(self) -> Query:
        return Scenario("baseline")

    @property
    def steps_(self) -> list[int]:
        return [self.t_last_ + 1 + k for k in range(int(self.horizon))]

    def _draw_parameters(self, rng: np.random.Generator) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        D = int(self.draws)
        out = {}
        for v in self.variables_:
            beta, (basis, cov), s2, dof = self.coef_[v], self._standard_[v], self.sigma2_[v], self.dof_[v]
            if self.parameter_uncertainty:
                spread = dof / rng.chisquare(dof, D)
                s2_d = s2 * spread
                z = rng.multivariate_normal(np.zeros(len(beta)), cov, size=D, method="eigh")
                b_d = beta + z @ basis.T * np.sqrt(spread)[:, None]
            else:
                s2_d = np.full(D, s2)
                b_d = np.tile(beta, (D, 1))
            out[v] = (b_d, s2_d)
        return out

    def _draw_noise(self, rng: np.random.Generator, n_units: int) -> dict[str, np.ndarray]:
        H, D = int(self.horizon), int(self.draws)
        out = {}
        for v in self.variables_:
            if self.noise == "bootstrap":
                s2 = self.sigma2_[v]  # 0 for a variable that never changed
                r = self.resid_[v] / np.sqrt(s2 if s2 > 0 else 1.0)  # standardised, rescaled per draw below
                e = rng.choice(r, size=(H, D, n_units))
            else:
                e = rng.standard_normal((H, D, n_units))
            out[v] = e
        return out

    def _estimate(self, query: Query) -> ScenarioResult:
        if not isinstance(query, Scenario):
            raise TypeError(f"ScenarioSimulator answers Scenario queries, not {type(query).__name__}")
        H, D, N = int(self.horizon), int(self.draws), len(self.units_)
        if H * D * N * len(self.variables_) > 2e8:
            raise MemoryError("horizon x draws x units is too large; lower draws or forecast fewer units")
        rng = np.random.default_rng([0 if self.random_state is None else int(self.random_state), 7])
        params = self._draw_parameters(rng)
        noise = self._draw_noise(rng, N)
        steps = self.steps_
        schedule: dict[int, list] = {}
        for label in sorted(query.plan):
            if label > steps[-1]:
                continue
            i = 0 if label <= steps[0] else steps.index(label)
            for var, v in query.plan[label].items():
                if var not in self.variables_:
                    raise KeyError(f"{var!r} is not a variable of the fitted model")
                schedule.setdefault(i, []).append((var, v))

        L = max(self.max_lag_, 1)
        vals = {v: np.empty((L + H, D, N)) for v in self.variables_}
        for v in self.variables_:
            vals[v][:L] = self.history_[v][:, None, :]
        active: dict[str, Any] = {}
        out_of_range: dict[str, float] = {}
        for h in range(H):
            t = L + h
            for var, v in schedule.get(h, ()):
                if v is None:
                    active.pop(var, None)
                elif isinstance(v, Ramp):
                    active[var] = (v, h, vals[var][t - 1].copy())
                else:
                    active[var] = np.broadcast_to(np.asarray(v, dtype=float), (D, N))
            for v in self.variables_:
                if v in active:
                    a = active[v]
                    x = a[0].value(a[2], h - a[1]) if isinstance(a, tuple) else a
                    vals[v][t] = x
                    lo, hi = self.support_[v]
                    target = np.asarray(a[0].to if isinstance(a, tuple) else x)  # a ramp is judged by where it goes
                    frac = float(np.mean((target < lo) | (target > hi)))
                    if frac > 0:
                        out_of_range[v] = max(out_of_range.get(v, 0.0), frac)
                    continue
                b_d, s2_d = params[v]
                mean = np.broadcast_to(b_d[:, 0][:, None], (D, N)).copy()
                for j, (p, lag) in enumerate(self.design_[v], start=1):
                    mean += b_d[:, j][:, None] * vals[p][t - lag]
                vals[v][t] = mean + np.sqrt(s2_d)[:, None] * noise[v][h]
        series = {v: vals[v][L:] for v in self.variables_}
        support = Check(
            "support",
            "warn" if out_of_range else "pass",
            out_of_range,
            message=(
                f"the scenario sets {sorted(out_of_range)} outside the range seen in history (share of draws shown): "
                "these forecasts extrapolate the fitted linear mechanisms"
                if out_of_range
                else "every intervened value lies within the range seen in history"
            ),
        )
        fit_check = Check(
            "fit",
            "pass",
            {v: {"coef": self.coef_[v].tolist(), "noise_sd": float(np.sqrt(self.sigma2_[v]))} for v in self.variables_},
            message="least-squares mechanisms on lagged parents, with an intercept",
        )
        assumptions = (
            Assumption("the time graph is right, with no hidden common causes", testable=False, status="asserted"),
            Assumption(
                "mechanisms are linear, the same for every unit and stable over time",
                testable=True,
                status="see backtest",
            ),
            Assumption("noise is independent over time and units", testable=True, status="see backtest"),
        )
        return ScenarioResult.from_series(
            query,
            series,
            steps,
            params=_ParamDraws(params),
            checks=[fit_check, support],
            assumptions=assumptions,
            provenance=self._provenance(),
        )

    def unit_index(self) -> pd.Index:
        """The units, in the order of the last axis of every series."""
        return pd.Index(self.units_, name="unit")


class _ParamDraws:
    """Parameter draws keyed by variable, comparable between results (common random numbers)."""

    def __init__(self, params: dict) -> None:
        self._d = {f"{v}:{i}": arr for v, (b, s2) in params.items() for i, arr in enumerate([*b.T, s2])}

    def keys(self):
        return self._d.keys()

    def __getitem__(self, k):
        return self._d[k]
