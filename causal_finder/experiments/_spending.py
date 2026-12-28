# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Levels for a test that is looked at repeatedly: error spending (Lan and DeMets, 1983).

The error a test may make is a budget. A spending function says how much of it
may be used by the time a given share of the test is done, and
:func:`levels` turns that into the level for each look, allowing for how
strongly the looks are related. See docs/design.md, Section 10.14.3.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import norm

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_GRID = -np.cos(np.linspace(0, np.pi, 257))  # points in [-1, 1], close together at the ends, where the density is cut
_REACH = 9.0  # standard deviations beyond which a normal density counts as zero
_LEAST = 1e-13  # a smaller chance cannot be told from rounding


def careful(share: float, alpha: float) -> float:
    """One-sided budget used up at ``share`` of the test, O'Brien-Fleming type: almost nothing early."""
    return float(2 * norm.sf(norm.isf(alpha / 2) / np.sqrt(share)))


def even(share: float, alpha: float) -> float:
    """One-sided budget used up at ``share`` of the test, Pocock type: about evenly."""
    return float(alpha * np.log1p((np.e - 1) * share))


class _Unstopped:
    """The sum of the outcomes' differences, among tests that no look has stopped yet, if there is no effect.

    It starts at 0 and gains independent normal steps; its variance after a look is
    that look's ``spread``.
    """

    def __init__(self) -> None:
        self.spread = 0.0
        self.density: CubicSpline | None = None

    def above(self, spread: float, limit: float) -> float:
        """Chance of not having been stopped before, and of a sum above ``limit`` at a look with this ``spread``."""
        if self.density is None:
            return float(norm.sf(limit / np.sqrt(spread)))
        low, high = self.density.x[[0, -1]]
        step = np.sqrt(spread - self.spread)
        a, b = np.clip([limit - _REACH * step, limit + _REACH * step], low, high)
        x = (a + b) / 2 + (b - a) / 2 * _NODES
        reach = norm.sf((limit - x) / step) if step > 0 else 0.0
        return float(self.density.integrate(b, high) + (b - a) / 2 * (_WEIGHTS * reach) @ self.density(x))

    def stop_above(self, spread: float, limit: float) -> None:
        """Take a look: tests with a sum above ``limit`` stop."""
        low = -_REACH * np.sqrt(spread)
        y = (low + limit) / 2 + (limit - low) / 2 * _GRID
        if self.density is None:
            f = norm.pdf(y, scale=np.sqrt(spread))
        else:
            step = np.sqrt(spread - self.spread)
            before = self.density
            a, b = (np.clip(y + side * _REACH * step, *before.x[[0, -1]]) for side in (-1, 1))
            if step > 0:
                x = ((a + b) / 2)[:, None] + ((b - a) / 2)[:, None] * _NODES
                f = (b - a) / 2 * ((before(x) * norm.pdf(x, y[:, None], step)) @ _WEIGHTS)
            else:
                f = np.where(y >= before.x[0], before(np.maximum(y, before.x[0])), 0.0)
        self.spread, self.density = spread, CubicSpline(y, f)


def levels(
    shares: Sequence[float], spreads: Sequence[float], spend: Callable[[float, float], float], alpha: float
) -> np.ndarray:
    """One-sided level for each look, so that all looks together reject a true null in ``alpha`` of tests.

    Parameters
    ----------
    shares
        Share of the planned test that is done at each look, in (0, 1], not decreasing.
    spreads
        The spread collected at each look, in any unit: the variance of the
        sum of the outcomes' differences so far, not decreasing. The
        z-statistics of looks ``i < j`` then correlate with
        ``sqrt(spreads[i] / spreads[j])``.
    spend
        :func:`careful` or :func:`even`.
    alpha
        The one-sided budget.

    The level of a look depends on earlier looks only, not on later ones. A
    level of 0 means that the budget so far is too small to stop at all; it
    is kept for later looks.
    """
    path, spent, out = _Unstopped(), 0.0, []
    for share, spread in zip(shares, np.asarray(spreads, dtype=float) / spreads[0], strict=True):
        budget, root = spend(share, alpha) - spent, np.sqrt(spread)
        z = _REACH
        if budget > _LEAST:
            z = brentq(lambda z: path.above(spread, z * root) - budget, -_REACH, _REACH, xtol=1e-10)  # noqa: B023
            spent += budget
        path.stop_above(spread, z * root)
        out.append(norm.sf(z) if z < _REACH else 0.0)
    return np.array(out)
