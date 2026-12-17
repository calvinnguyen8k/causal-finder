# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Network worlds: units whose outcomes depend on their neighbours' treatments.

A :class:`NetworkSCM` is an SCM over a fixed set of units joined by a
network. Spillover enters only through *exposure* nodes, deterministic
functions of other units' values such as the share of treated neighbours
(:class:`NeighbourMean`). Treatment is assigned by a design and is never
changed by anything downstream, so it cannot leak into the control group.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import sparse

from ..core.query import NetworkEffects
from .mechanisms import Mechanism
from .scm import SCM, Noise


class NeighbourMean(Mechanism):
    """Mean of ``source`` over a unit's neighbours (0 for a unit with none).

    With a 0/1 treatment this is the share of treated neighbours. A unit's own
    value never enters its exposure.
    """

    cross_unit = True

    def __init__(self, source: str, adjacency) -> None:
        a = sparse.csr_matrix(adjacency, dtype=float)
        if a.shape[0] != a.shape[1]:
            raise ValueError("adjacency must be square")
        if a.diagonal().any():
            raise ValueError("adjacency has self-loops")
        deg = np.asarray(a.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        self.weights = sparse.diags(inv) @ a
        self.source = source
        self.noise = None

    @property
    def parents(self):
        return (self.source,)

    def __call__(self, pa, u, n):
        if n != self.weights.shape[0]:
            raise ValueError(f"the network has {self.weights.shape[0]} units but {n} were given")
        return self.weights @ np.asarray(pa[self.source], dtype=float)


class NetworkSCM(SCM):
    """An SCM over the units of a fixed network.

    ``adjacency`` is the (symmetric, for undirected networks) 0/1 matrix of
    who is connected to whom. The number of units is fixed by it, so the
    world is a finite population: sample-level estimands only.
    """

    fixed_population = True

    def __init__(self, mechanisms: Mapping[str, Mechanism], adjacency, hidden=(), interventions=None, cuts=None):
        self.adjacency = sparse.csr_matrix(adjacency)
        super().__init__(mechanisms, hidden=hidden, interventions=interventions, cuts=cuts)

    @property
    def n_units(self) -> int:
        return self.adjacency.shape[0]

    def sample_noise(self, n=None, random_state=None) -> Noise:
        if n is not None and n != self.n_units:
            raise ValueError(f"this network has {self.n_units} units")
        return super().sample_noise(self.n_units, random_state)

    def exposure_nodes(self, treatment: str) -> list[str]:
        """Cross-unit nodes that read the treatment directly."""
        return [n for n, m in self.mechanisms.items() if m.cross_unit and treatment in m.parents]

    def replace(self, node, mechanism):
        mechs = dict(self.mechanisms)
        mechs[node] = mechanism
        return type(self)(mechs, self.adjacency, hidden=self.hidden, interventions=self.interventions, cuts=self.cuts)


def network_effects_truth(scm: SCM, noise: Noise, query: NetworkEffects, rows: np.ndarray, seed: int = 0) -> dict:
    """Direct, spillover, total and overall effects under Bernoulli designs (Hudgens and Halloran, 2008).

    Averages over ``query.n_draws`` assignments, with each unit's noise held
    fixed. Needs spillover to run only through exposure nodes of the
    treatment, so that ``Y_i(t_i, T_-i)`` can be computed for every unit at
    once by fixing the exposures.
    """
    if not isinstance(scm, NetworkSCM):
        raise TypeError("network effects need a NetworkSCM")
    t, y = query.treatment, query.outcome
    exposures = scm.exposure_nodes(t)
    others = [n for n, m in scm.mechanisms.items() if m.cross_unit and n not in exposures]
    downstream = scm.graph.descendants(t)
    if any(n in downstream for n in others):
        raise NotImplementedError(
            "spillover through cross-unit nodes other than direct exposures of the treatment (for example "
            "contagion between outcomes) needs unit-by-unit evaluation, which is not implemented yet"
        )
    n = scm.n_units
    rng = np.random.default_rng([seed, 3])
    base = scm.reset()

    def exposures_of(assign: np.ndarray) -> dict:
        vals = base.do({t: assign}).evaluate(noise)
        return {e: vals[e] for e in exposures}

    def draws(p: float):
        if p in (0.0, 1.0):
            return [np.full(n, int(p))]
        return [(rng.random(n) < p).astype(np.int64) for _ in range(query.n_draws)]

    def mean_outcome(assigns, own: int | None) -> float:
        acc = np.zeros(n)
        for a in assigns:
            if own is None:
                yv = base.do({t: a}).evaluate(noise)[y]
            else:
                yv = base.do({t: np.full(n, own), **exposures_of(a)}).evaluate(noise)[y]
            acc += yv
        return float(np.mean(acc[rows] / len(assigns)))

    at_p, at_base = draws(query.saturation), draws(query.baseline)
    y1_p, y0_p = mean_outcome(at_p, 1), mean_outcome(at_p, 0)
    y0_base = mean_outcome(at_base, 0)
    return {
        "direct": y1_p - y0_p,
        "spillover": y0_p - y0_base,
        "total": y1_p - y0_base,
        "overall": mean_outcome(at_p, None) - mean_outcome(at_base, None),
    }
