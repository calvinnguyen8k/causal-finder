# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Agents on a fixed network whose states evolve over steps, with the treatment frozen.

:class:`NetworkDynamics` runs user-written update rules for every agent at
every step. The rules see the agents' states, their own and their
neighbours' values, fixed covariates, and the treatment, but they cannot
change the treatment:

- the treatment is handed to the rules as a read-only array, so writing to
  it raises;
- a rule that returns a value for the treatment raises
  :class:`TreatmentWriteError`;
- the states are read-only too, so a rule cannot change the past.

This is the treatment-freeze invariant. causalsim's agent simulator updated
every state variable toward the neighbours' values, the treatment included,
so treatments drifted until almost every agent was "treated" and the
control group vanished.

Runs are vectorised over a batch of assignments (an ``n x B`` matrix), and
every agent's noise is fixed per step and variable, so two assignments are
compared on the same noise (common random numbers). That makes exact
Hudgens-Halloran effects computable even with contagion, where an agent's
outcome depends on agents far away: :meth:`NetworkDynamics.network_effects`
flips one agent's treatment at a time while holding everyone else's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ..core.data import CausalData
from ..core.query import NetworkEffects
from ..core.random import RandomState, check_random_state
from ..simulate.networks import check_undirected

__all__ = ["NetworkDynamics", "Context", "TreatmentWriteError", "contagion_world"]


class TreatmentWriteError(RuntimeError):
    """An update rule tried to change the treatment."""


def _ro(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.setflags(write=False)
    return v


@dataclass
class Context:
    """What an update rule sees at one step. Arrays are ``n x B`` (B assignments run together) and read-only."""

    step: int
    state: Mapping[str, np.ndarray]
    treatment: np.ndarray
    covariates: Mapping[str, np.ndarray]
    _weights: sparse.csr_matrix
    _noise: Callable[[str], np.ndarray]

    def neighbour_mean(self, values: np.ndarray) -> np.ndarray:
        """Mean over each agent's neighbours (0 for an agent without neighbours); the agent itself never counts."""
        return self._weights @ np.asarray(values, dtype=float)

    def noise(self, name: str) -> np.ndarray:
        """Standard normal noise for this step and ``name``, fixed per agent (``n x 1``, shared by the batch)."""
        return self._noise(name)


class NetworkDynamics:
    """Agents on an undirected network with states updated by ``update`` for ``steps`` steps.

    Parameters
    ----------
    adjacency : square 0/1 matrix
        The network (undirected, no self-loops).
    update : callable
        ``update(ctx) -> {state: new values}``. Every state must be returned
        at every step; returning ``treatment`` raises
        :class:`TreatmentWriteError`.
    init : mapping
        Initial value of each state: a number, an ``n`` vector, or
        ``callable(ctx) -> n x B`` (the context has the covariates and the
        treatment).
    steps : int
        Number of updates.
    covariates : mapping, optional
        Fixed per-agent values (``n`` vectors), passed to the rules and
        included in the data.
    random_state : int
        Seed of every agent's noise (fixed across assignments).
    """

    def __init__(
        self,
        adjacency,
        update: Callable[[Context], Mapping[str, np.ndarray]],
        init: Mapping[str, Any],
        steps: int = 10,
        covariates: Mapping[str, Any] | None = None,
        random_state: int = 0,
        treatment: str = "treated",
    ) -> None:
        self.adjacency = check_undirected(adjacency)
        n = self.adjacency.shape[0]
        self.n = n
        deg = np.asarray(self.adjacency.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=float), where=deg > 0)
        self._weights = (sparse.diags(inv) @ self.adjacency.astype(float)).tocsr()
        if steps < 1:
            raise ValueError("steps must be at least 1")
        self.steps = int(steps)
        self.update = update
        self.init = dict(init)
        if not self.init:
            raise ValueError("give at least one state in init")
        if treatment in self.init:
            raise TreatmentWriteError(f"{treatment!r} is the treatment; it cannot be a state")
        self.treatment = treatment
        self.covariates = {k: np.asarray(v, dtype=float).reshape(n) for k, v in (covariates or {}).items()}
        clash = set(self.covariates) & (set(self.init) | {treatment})
        if clash:
            raise ValueError(f"names used twice: {sorted(clash)}")
        self.random_state = int(random_state)

    # ------------------------------------------------------------------ running
    def _noise_fn(self, step: int) -> Callable[[str], np.ndarray]:
        cache: dict[str, np.ndarray] = {}
        keys: dict[int, str] = {}

        def noise(name: str) -> np.ndarray:
            if name not in cache:
                key = sum(ord(c) * 31**i for i, c in enumerate(name)) % (2**31)
                if key in keys:
                    raise ValueError(f"noise names {keys[key]!r} and {name!r} give the same draws; rename one")
                keys[key] = name
                rng = np.random.default_rng([self.random_state, step, key])
                cache[name] = _ro(rng.standard_normal((self.n, 1)))
            return cache[name]

        return noise

    def _context(self, step, state, T) -> Context:
        covs = {k: _ro(v[:, None]) for k, v in self.covariates.items()}
        return Context(step, {k: _ro(v) for k, v in state.items()}, T, covs, self._weights, self._noise_fn(step))

    def run(self, treatment, record: bool = False) -> dict[str, np.ndarray]:
        """Run under ``treatment`` (``n`` or ``n x B`` 0/1). Returns the final states (``n`` or ``n x B``).

        With ``record=True`` each state is ``(steps + 1) x n x B``, from the initial values on.
        """
        T = np.asarray(treatment)
        single = T.ndim == 1
        T = T[:, None] if single else T
        if T.shape[0] != self.n:
            raise ValueError(f"the treatment has {T.shape[0]} rows for {self.n} agents")
        if not np.isin(T, (0, 1)).all():
            raise ValueError("the treatment is 0/1")
        T = _ro(T.astype(np.int64))
        B = T.shape[1]
        state = {}
        ctx0 = self._context(0, {}, T)
        for name, v in self.init.items():
            val = np.asarray(v(ctx0) if callable(v) else v, dtype=float)
            if val.ndim == 1:
                val = val[:, None]
            state[name] = np.broadcast_to(val, (self.n, B)).copy()
        history = {k: [v.copy()] for k, v in state.items()} if record else None
        for step in range(1, self.steps + 1):
            new = self.update(self._context(step, state, T))
            if self.treatment in new:
                raise TreatmentWriteError(
                    f"the update rule returned {self.treatment!r}; the treatment is fixed by the design"
                )
            missing = set(state) - set(new)
            extra = set(new) - set(state)
            if missing or extra:
                raise ValueError(f"the update must return exactly the states {sorted(state)}")
            state = {k: np.broadcast_to(np.asarray(new[k], dtype=float), (self.n, B)).copy() for k in state}
            if record:
                for k, v in state.items():
                    history[k].append(v.copy())
        if record:
            out = {k: np.stack(v) for k, v in history.items()}
            return {k: v[:, :, 0] for k, v in out.items()} if single else out
        return {k: v[:, 0] for k, v in state.items()} if single else state

    def data(self, treatment, outcome: str) -> CausalData:
        """One row per agent: covariates, the treatment and the final ``outcome``, with the network."""
        final = self.run(treatment)
        t = np.asarray(treatment).astype(np.int64)
        if outcome not in final:
            raise KeyError(f"{outcome!r} is not a state")
        frame = pd.DataFrame({**self.covariates, self.treatment: t, outcome: final[outcome]})
        return CausalData(
            frame,
            treatment=self.treatment,
            outcome=outcome,
            covariates=list(self.covariates),
            network=self.adjacency,
        )

    # ------------------------------------------------------------------ truth
    def _own_flip_outcomes(self, a: np.ndarray, own: int, outcome: str, natural: np.ndarray, chunk: int) -> np.ndarray:
        """``Y_i(own, a_-i)`` for every agent: flip each agent whose treatment differs, one per batch column."""
        out = natural.copy()
        idx = np.flatnonzero(a != own)
        for start in range(0, len(idx), chunk):
            sel = idx[start : start + chunk]
            T = np.repeat(a[:, None], len(sel), axis=1)
            T[sel, np.arange(len(sel))] = own
            y = self.run(T)[outcome]
            out[sel] = y[sel, np.arange(len(sel))]
        return out

    def network_effects(
        self, query: NetworkEffects, n_draws: int | None = None, random_state: RandomState = 0, chunk: int = 256
    ) -> dict[str, float]:
        """Exact direct, spillover, total and overall effects at the final step (Hudgens and Halloran, 2008).

        Averages over ``n_draws`` Bernoulli allocations (``query.n_draws`` by
        default). For each allocation every agent's own treatment is flipped
        while the others' are held, so contagion through any path counts.
        """
        if query.treatment != self.treatment:
            raise ValueError(f"the treatment here is {self.treatment!r}")
        y = query.outcome
        n_draws = int(n_draws or query.n_draws)
        rng = check_random_state(random_state)

        def draws(p: float):
            if p in (0.0, 1.0):
                return [np.full(self.n, int(p))]
            return [(rng.random(self.n) < p).astype(np.int64) for _ in range(n_draws)]

        def means(p: float) -> tuple[float, float, float]:
            y1 = y0 = yn = 0.0
            ds = draws(p)
            for a in ds:
                nat = self.run(a)[y]
                yn += nat.mean()
                y1 += self._own_flip_outcomes(a, 1, y, nat, chunk).mean()
                y0 += self._own_flip_outcomes(a, 0, y, nat, chunk).mean()
            k = len(ds)
            return y1 / k, y0 / k, yn / k

        s, b = float(query.saturation), float(query.baseline)
        y1s, y0s, yns = means(s)
        y1b, y0b, ynb = means(b)
        return {"direct": y1s - y0s, "spillover": y0s - y0b, "total": y1s - y0b, "overall": yns - ynb}


def contagion_world(
    adjacency,
    direct: float = 1.0,
    spillover: float = 1.0,
    contagion: float = 0.0,
    rate: float = 0.5,
    steps: int = 8,
    noise: float = 0.5,
    random_state: int = 0,
) -> NetworkDynamics:
    """A synthetic activity world: each agent's activity moves toward a target that the campaign raises.

    ``activity_{t+1} = (1 - rate) activity_t + rate (base + direct T + spillover G + contagion N_t) + noise e_t``

    with ``base`` a fixed agent covariate (``x``), ``G`` the share of treated
    neighbours and ``N_t`` the neighbours' mean activity. With
    ``contagion=0`` an agent depends on others only through ``G``; with
    contagion, effects travel along the network and 1-hop exposure
    mappings are misspecified.
    """
    if not 0 < rate <= 1:
        raise ValueError("rate is in (0, 1]")
    if abs(contagion) >= 1:
        raise ValueError("|contagion| < 1 keeps activity bounded")
    n = sparse.csr_matrix(adjacency).shape[0]
    x = np.random.default_rng([random_state, 99]).normal(size=n)

    def update(ctx: Context):
        a = ctx.state["activity"]
        target = ctx.covariates["x"] + direct * ctx.treatment + spillover * ctx.neighbour_mean(ctx.treatment)
        if contagion:
            target = target + contagion * ctx.neighbour_mean(a)
        return {"activity": (1 - rate) * a + rate * target + noise * ctx.noise("activity")}

    return NetworkDynamics(
        adjacency,
        update,
        init={"activity": lambda ctx: np.repeat(ctx.covariates["x"], ctx.treatment.shape[1], axis=1)},
        steps=steps,
        covariates={"x": x},
        random_state=random_state,
    )
