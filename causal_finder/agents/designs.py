# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Randomised designs for units on a network.

A design draws a treatment assignment once; the assignment is returned as a
read-only array, so nothing downstream can change who was treated (the
treatment-freeze invariant; causalsim's agent simulator let treatments drift
toward neighbours' values until the control group vanished).

Designs know their own randomisation, which the exposure estimators need:

- the probability of each exposure condition for each unit
  (:meth:`Design.exposure_probabilities`), exact where a formula exists and
  otherwise by Monte Carlo over the design with ``(count + 1) / (draws + 1)``
  so that no possible condition gets probability zero (Aronow and Samii,
  2017; Fattorini, 2006);
- the randomisation blocks (units, or clusters), which say which units'
  estimates are dependent (:meth:`Design.blocks`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse, stats

from ..core.random import RandomState, check_random_state

__all__ = [
    "Design",
    "Bernoulli",
    "CompleteRandomization",
    "ClusterRandomization",
    "TwoStageSaturation",
    "Assignment",
    "ExposureTable",
]


@dataclass(frozen=True)
class Assignment:
    """One draw of a design: ``treatment`` (read-only 0/1 array) and, for cluster designs, per-cluster values."""

    treatment: np.ndarray
    cluster_treatment: np.ndarray | None = None
    cluster_saturation: np.ndarray | None = None

    def __post_init__(self) -> None:
        for arr in (self.treatment, self.cluster_treatment, self.cluster_saturation):
            if arr is not None:
                arr.setflags(write=False)


@dataclass(frozen=True)
class ExposureTable:
    """Design probabilities of ``(own treatment, number of treated neighbours)`` per unit.

    ``prob[i, t, k]``; ``support[i, t, k]`` is True where the design can
    produce the condition (seen in a draw, or positive exactly); ``method`` is
    ``"exact"`` or ``"monte-carlo"`` with ``n_draws`` draws.
    """

    prob: np.ndarray
    support: np.ndarray
    method: str
    n_draws: int


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64).copy()
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Design:
    """Base class: ``draw(random_state)`` gives an :class:`Assignment` for ``n`` units."""

    n: int = field(default=0)

    # ------------------------------------------------------------------ drawing
    def draw(self, random_state: RandomState = None) -> Assignment:
        rng = check_random_state(random_state)
        return self._draw(rng)

    def _draw(self, rng: np.random.Generator) -> Assignment:  # pragma: no cover - abstract
        raise NotImplementedError

    def draw_many(self, n_draws: int, random_state: RandomState = None) -> np.ndarray:
        """``n x n_draws`` 0/1 matrix of independent assignments."""
        rng = check_random_state(random_state)
        return np.column_stack([self._draw(rng).treatment for _ in range(n_draws)])

    # ------------------------------------------------------------------ structure
    def blocks(self) -> np.ndarray:
        """Randomisation block of each unit: units whose treatments are drawn together share a block."""
        return np.arange(self.n)

    def treated_probability(self) -> np.ndarray:
        """``P(T_i = 1)`` for every unit."""
        raise NotImplementedError

    # ------------------------------------------------------------------ exposure probabilities
    def exposure_probabilities(
        self, adjacency, n_draws: int = 10_000, random_state: RandomState = 0, chunk: int = 500
    ) -> ExposureTable:
        """``P(T_i = t, K_i = k)``: own treatment and number of treated neighbours, ``n x 2 x (max_degree + 1)``.

        Exact for designs with a formula; otherwise Monte Carlo with
        ``(count + 1) / (n_draws + 1)`` for every condition a unit can reach,
        and ``support`` marks the conditions seen in at least one draw.
        """
        exact = self._exact_exposure(adjacency)
        if exact is not None:
            return ExposureTable(exact, exact > 0, "exact", 0)
        return self._mc_exposure(adjacency, n_draws, random_state, chunk)

    def _exact_exposure(self, adjacency) -> np.ndarray | None:
        return None

    def _mc_exposure(self, adjacency, n_draws, random_state, chunk) -> np.ndarray:
        a = sparse.csr_matrix(adjacency, dtype=np.int64)
        n = a.shape[0]
        deg = np.asarray(a.sum(axis=1)).ravel()
        D = int(deg.max()) if n else 0
        width = 2 * (D + 1)
        counts = np.zeros(n * width, dtype=np.int64)
        rng = check_random_state(random_state)
        done = 0
        while done < n_draws:
            m = min(chunk, n_draws - done)
            T = self.draw_many(m, rng)
            K = a @ T
            idx = (np.arange(n)[:, None] * width + T * (D + 1) + K).ravel()
            counts += np.bincount(idx, minlength=n * width)
            done += m
        counts = counts.reshape(n, 2, D + 1)
        reachable = self._reachable(deg, D)
        return ExposureTable(np.where(reachable, (counts + 1) / (n_draws + 1), 0.0), counts > 0, "monte-carlo", n_draws)

    def _reachable(self, deg: np.ndarray, D: int) -> np.ndarray:
        """Which ``(t, k)`` a unit could have under some assignment (``k <= degree``; ``t`` per design)."""
        k = np.arange(D + 1)[None, None, :]
        ok = k <= deg[:, None, None]
        p = self.treated_probability()
        t_ok = np.stack([p < 1, p > 0], axis=1)[:, :, None]
        return ok & t_ok

    def describe(self) -> str:
        return type(self).__name__


@dataclass(frozen=True)
class Bernoulli(Design):
    """Each unit treated independently with probability ``p``."""

    p: float = 0.5

    def __post_init__(self) -> None:
        if not 0 < self.p < 1:
            raise ValueError("p must be strictly between 0 and 1")
        if self.n < 1:
            raise ValueError("n must be positive")

    def _draw(self, rng):
        return Assignment(_frozen(rng.random(self.n) < self.p))

    def treated_probability(self):
        return np.full(self.n, self.p)

    def _exact_exposure(self, adjacency):
        deg = np.asarray(sparse.csr_matrix(adjacency).sum(axis=1)).ravel().astype(int)
        D = int(deg.max()) if len(deg) else 0
        k = np.arange(D + 1)
        pk = stats.binom.pmf(k[None, :], deg[:, None], self.p)
        return np.stack([(1 - self.p) * pk, self.p * pk], axis=1)

    def describe(self):
        return f"Bernoulli(p={self.p})"


@dataclass(frozen=True)
class CompleteRandomization(Design):
    """Exactly ``n_treated`` of the ``n`` units treated, all subsets equally likely."""

    n_treated: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.n_treated < self.n:
            raise ValueError("n_treated must be between 1 and n - 1")

    def _draw(self, rng):
        t = np.zeros(self.n, dtype=np.int64)
        t[rng.choice(self.n, self.n_treated, replace=False)] = 1
        return Assignment(_frozen(t))

    def treated_probability(self):
        return np.full(self.n, self.n_treated / self.n)

    def _exact_exposure(self, adjacency):
        deg = np.asarray(sparse.csr_matrix(adjacency).sum(axis=1)).ravel().astype(int)
        D = int(deg.max()) if len(deg) else 0
        k = np.arange(D + 1)[None, :]
        n, m = self.n, self.n_treated
        out = np.empty((n, 2, D + 1))
        for t in (0, 1):
            pt = m / n if t else 1 - m / n
            # the other n - 1 units hold m - t treated; d of them are neighbours
            out[:, t, :] = pt * stats.hypergeom.pmf(k, n - 1, m - t, deg[:, None])
        return np.nan_to_num(out)

    def describe(self):
        return f"CompleteRandomization({self.n_treated} of {self.n})"


@dataclass(frozen=True)
class ClusterRandomization(Design):
    """Whole clusters treated: each cluster independently with probability ``p``."""

    clusters: Sequence[int] | np.ndarray = ()
    p: float = 0.5

    def __post_init__(self) -> None:
        c = np.asarray(self.clusters)
        if c.ndim != 1 or len(c) == 0:
            raise ValueError("clusters gives a cluster label for every unit")
        _, codes = np.unique(c, return_inverse=True)
        object.__setattr__(self, "clusters", codes)
        object.__setattr__(self, "n", len(codes))
        if not 0 < self.p < 1:
            raise ValueError("p must be strictly between 0 and 1")

    @property
    def n_clusters(self) -> int:
        return int(self.clusters.max()) + 1

    def _draw(self, rng):
        ct = (rng.random(self.n_clusters) < self.p).astype(np.int64)
        return Assignment(_frozen(ct[self.clusters]), cluster_treatment=_frozen(ct))

    def blocks(self):
        return np.asarray(self.clusters)

    def treated_probability(self):
        return np.full(self.n, self.p)

    def describe(self):
        return f"ClusterRandomization({self.n_clusters} clusters, p={self.p})"


@dataclass(frozen=True)
class TwoStageSaturation(Design):
    """Two-stage randomised saturation (Hudgens and Halloran, 2008; Baird et al., 2018).

    Stage 1: each cluster gets one of ``saturations`` (with ``weights``,
    equal by default; with ``complete=True`` the clusters are split as evenly
    as the weights allow). Stage 2: within a cluster of saturation ``s`` each
    unit is treated independently with probability ``s``. Clusters at
    saturation 0 give units with no treated neighbours inside their cluster,
    which is what spillover against no treatment needs.
    """

    clusters: Sequence[int] | np.ndarray = ()
    saturations: Sequence[float] = (0.0, 0.5)
    weights: Sequence[float] | None = None
    complete: bool = True

    def __post_init__(self) -> None:
        c = np.asarray(self.clusters)
        if c.ndim != 1 or len(c) == 0:
            raise ValueError("clusters gives a cluster label for every unit")
        _, codes = np.unique(c, return_inverse=True)
        object.__setattr__(self, "clusters", codes)
        object.__setattr__(self, "n", len(codes))
        s = tuple(float(v) for v in self.saturations)
        if not s or any(not 0 <= v <= 1 for v in s):
            raise ValueError("saturations are probabilities")
        object.__setattr__(self, "saturations", s)
        w = np.full(len(s), 1 / len(s)) if self.weights is None else np.asarray(self.weights, dtype=float)
        if w.shape != (len(s),) or (w < 0).any() or not np.isclose(w.sum(), 1):
            raise ValueError("weights give one probability per saturation, summing to 1")
        object.__setattr__(self, "weights", tuple(w))

    @property
    def n_clusters(self) -> int:
        return int(self.clusters.max()) + 1

    def _cluster_levels(self, rng) -> np.ndarray:
        G, w = self.n_clusters, np.asarray(self.weights)
        if self.complete:
            counts = np.floor(w * G).astype(int)
            rest = G - counts.sum()
            if rest:  # the remaining clusters by weight, without replacement
                extra = rng.choice(len(w), size=rest, replace=False, p=w) if rest <= (w > 0).sum() else None
                if extra is None:
                    extra = rng.choice(len(w), size=rest, p=w)
                np.add.at(counts, extra, 1)
            levels = np.repeat(np.arange(len(w)), counts)
            return rng.permutation(levels)
        return rng.choice(len(w), size=G, p=w)

    def _draw(self, rng):
        lv = self._cluster_levels(rng)
        sat = np.asarray(self.saturations)[lv]
        t = (rng.random(self.n) < sat[self.clusters]).astype(np.int64)
        return Assignment(_frozen(t), cluster_saturation=np.asarray(sat, dtype=float).copy())

    def blocks(self):
        return np.asarray(self.clusters)

    def treated_probability(self):
        return np.full(self.n, float(np.dot(self.weights, self.saturations)))

    def _reachable(self, deg, D):
        k = np.arange(D + 1)[None, None, :]
        ok = k <= deg[:, None, None]
        s = np.asarray(self.saturations)[np.asarray(self.weights) > 0]
        t_ok = np.array([bool((s < 1).any()), bool((s > 0).any())])[None, :, None]
        return ok & t_ok

    def describe(self):
        return f"TwoStageSaturation({self.n_clusters} clusters, saturations={list(self.saturations)})"
