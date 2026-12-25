# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Exposure mappings: what of the others' treatments reaches a unit.

An exposure mapping assumes a unit's outcome depends on everyone's
treatments only through its own treatment and a summary of its neighbours'
treatments (Aronow and Samii, 2017). All mappings here summarise the number
of treated neighbours ``k`` out of the unit's ``d`` neighbours, coarsened
into levels:

- :class:`NeighbourCount`: every ``k`` is its own level (the finest; the
  outcome may depend on the share treated in any way).
- :class:`FractionTreatedNeighbours`: the share ``k / d`` in bins.
- :class:`AnyTreatedNeighbour`: whether any neighbour is treated.

A coarser mapping pools units, which helps when degrees are large, but it
assumes the outcome is the same for every ``k`` within a level. If outcomes
depend on neighbours further away (contagion), every 1-hop mapping is
misspecified and the estimates are approximations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["ExposureMapping", "NeighbourCount", "FractionTreatedNeighbours", "AnyTreatedNeighbour"]


@dataclass(frozen=True)
class ExposureMapping:
    """Base class: ``level(k, d)`` maps treated-neighbour counts to exposure levels ``0..n_levels - 1``."""

    def level(self, k: np.ndarray, d: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def n_levels(self, max_degree: int) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def level_matrix(self, deg: np.ndarray, max_degree: int) -> np.ndarray:
        """``n x (max_degree + 1)`` level of each possible ``k`` for each unit (-1 where ``k > d``)."""
        k = np.arange(max_degree + 1)[None, :]
        d = np.asarray(deg)[:, None]
        lv = self.level(np.broadcast_to(k, (len(deg), max_degree + 1)), np.broadcast_to(d, (len(deg), max_degree + 1)))
        return np.where(k <= d, lv, -1)

    def aggregate(self, prob: np.ndarray, deg: np.ndarray) -> np.ndarray:
        """Sum ``n x 2 x (D+1)`` probabilities over the ``k`` in each level: ``n x 2 x L``."""
        D = prob.shape[2] - 1
        L = self.n_levels(D)
        lm = self.level_matrix(deg, D)
        out = np.zeros((prob.shape[0], 2, L))
        for lv in range(L):
            mask = (lm == lv)[:, None, :]
            out[:, :, lv] = np.where(mask, prob, 0).sum(axis=2)
        return out

    def target(self, deg: np.ndarray, saturation: float, max_degree: int) -> np.ndarray:
        """``P(level)`` for each unit when every other unit is treated with probability ``saturation``: ``n x L``."""
        k = np.arange(max_degree + 1)[None, :]
        pk = stats.binom.pmf(k, np.asarray(deg)[:, None], saturation)
        return self.aggregate(np.stack([pk, pk], axis=1), deg)[:, 0, :]

    def describe(self) -> str:
        return type(self).__name__


@dataclass(frozen=True)
class NeighbourCount(ExposureMapping):
    """Each number of treated neighbours is its own level."""

    def level(self, k, d):
        return np.asarray(k, dtype=np.int64)

    def n_levels(self, max_degree):
        return max_degree + 1


@dataclass(frozen=True)
class FractionTreatedNeighbours(ExposureMapping):
    """The share of treated neighbours, in ``bins`` equal-width bins on ``[0, 1]`` or at explicit ``edges``.

    Level ``j`` holds shares in ``[edges[j], edges[j+1])`` (the last bin
    includes 1). A unit with no neighbours has share 0. ``bins=None`` keeps
    every count (same as :class:`NeighbourCount`).
    """

    bins: int | None = 3
    edges: Sequence[float] | None = None

    def __post_init__(self) -> None:
        if self.edges is not None:
            e = np.asarray(self.edges, dtype=float)
            if e[0] != 0 or e[-1] != 1 or np.any(np.diff(e) <= 0):
                raise ValueError("edges rise from 0 to 1")
            object.__setattr__(self, "edges", tuple(e))
        elif self.bins is not None and int(self.bins) < 1:
            raise ValueError("bins is a positive integer")

    def _edges(self) -> np.ndarray:
        if self.edges is not None:
            return np.asarray(self.edges)
        return np.linspace(0, 1, int(self.bins) + 1)

    def level(self, k, d):
        if self.bins is None and self.edges is None:
            return np.asarray(k, dtype=np.int64)
        k, d = np.asarray(k, float), np.asarray(d, float)
        frac = np.divide(k, d, out=np.zeros_like(k), where=d > 0)
        e = self._edges()
        # 3 of 5 is on the edge 0.6, which linspace stores a hair above it
        return np.clip(np.searchsorted(e, frac + 1e-12, side="right") - 1, 0, len(e) - 2).astype(np.int64)

    def n_levels(self, max_degree):
        if self.bins is None and self.edges is None:
            return max_degree + 1
        return len(self._edges()) - 1

    def describe(self):
        if self.bins is None and self.edges is None:
            return "FractionTreatedNeighbours(every count)"
        return f"FractionTreatedNeighbours(edges={[round(x, 3) for x in self._edges()]})"


@dataclass(frozen=True)
class AnyTreatedNeighbour(ExposureMapping):
    """Level 1 if at least one neighbour is treated, else 0."""

    def level(self, k, d):
        return (np.asarray(k) > 0).astype(np.int64)

    def n_levels(self, max_degree):
        return 2
