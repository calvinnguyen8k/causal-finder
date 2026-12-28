# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Levels for a test that is looked at repeatedly (docs/design.md, Section 10.14.3).

With a planned end: error spending (Lan and DeMets, 1983). The error a test may
make is a budget. A spending function says how much of it may be used by the time a given share
of the test is done, and :func:`levels` turns that into the level for each look,
allowing for how strongly the looks are related. :func:`stopping` says how
such a test ends, for planning.

Without an end: :func:`open_levels`, from the one-sided normal mixture
(Robbins, 1970; Howard et al., 2021), which holds for any number of looks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy.interpolate import CubicSpline, PPoly
from scipy.optimize import brentq
from scipy.special import lambertw, ndtr
from scipy.stats import norm

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_GRID = -np.cos(np.linspace(0, np.pi, 257))  # points in [-1, 1], close together at the ends, where the density is cut
_REACH = 9.0  # standard deviations beyond which a normal density counts as zero
_LEAST = 1e-13  # a smaller chance cannot be told from rounding
_TIGHTEST = 28  # a test without an end finds effects most easily after about this many days
_FIRST_WEEK = 7  # days that show how fast customers enter, before a test without an end can stop


def careful(share: float, alpha: float) -> float:
    """One-sided budget used up at ``share`` of the test, O'Brien-Fleming type: almost nothing early."""
    return float(2 * norm.sf(norm.isf(alpha / 2) / np.sqrt(share)))


def even(share: float, alpha: float) -> float:
    """One-sided budget used up at ``share`` of the test, Pocock type: about evenly."""
    return float(alpha * np.log1p((np.e - 1) * share))


class _Unstopped:
    """The sum of the outcomes' differences, minus its mean, among tests that no look has stopped yet.

    It starts at 0 and gains independent normal steps; its variance after a look is
    that look's ``spread``.
    """

    def __init__(self) -> None:
        self.spread = 0.0
        self.density: CubicSpline | None = None
        self.mass: PPoly | None = None  # the density's integral from its lower end

    def above(self, spread: float, limit: float) -> float:
        """Chance of not having been stopped before, and of a sum above ``limit`` at a look with this ``spread``."""
        if self.density is None:
            return float(ndtr(-limit / math.sqrt(spread)))
        low, high = self.density.x[0], self.density.x[-1]
        step = math.sqrt(spread - self.spread)
        a, b = (min(max(limit + side * _REACH * step, low), high) for side in (-1, 1))
        chance = float(self.mass(high) - self.mass(b))
        if step > 0:
            x = (a + b) / 2 + (b - a) / 2 * _NODES
            chance += float((b - a) / 2 * (_WEIGHTS * ndtr((x - limit) / step)) @ self.density(x))
        return chance

    def stop(self, spread: float, high: float, low: float = -np.inf) -> None:
        """Take a look: tests with a sum above ``high`` or below ``low`` stop."""
        low, high = np.clip([low, high], *(_REACH * np.sqrt(spread) * np.array([-1, 1])))
        y = (low + high) / 2 + (high - low) / 2 * _GRID
        if self.density is None:
            f = norm.pdf(y, scale=np.sqrt(spread))
        else:
            step = np.sqrt(spread - self.spread)
            before = self.density
            a, b = (np.clip(y + side * _REACH * step, *before.x[[0, -1]]) for side in (-1, 1))
            if step > 0:
                x = ((a + b) / 2)[:, None] + ((b - a) / 2)[:, None] * _NODES
                steps = np.exp(-(((x - y[:, None]) / step) ** 2) / 2) / (step * math.sqrt(2 * math.pi))
                f = (b - a) / 2 * ((before(x) * steps) @ _WEIGHTS)
            else:
                f = np.where(y == np.clip(y, *before.x[[0, -1]]), before(y), 0.0)
        self.spread, self.density = spread, CubicSpline(y, f)
        self.mass = self.density.antiderivative()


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
        path.stop(spread, z * root)
        out.append(norm.sf(z) if z < _REACH else 0.0)
    return np.array(out)


def stopping(shares: np.ndarray, high: np.ndarray, low: np.ndarray, effect: float) -> tuple[np.ndarray, np.ndarray]:
    """Chance that a test stops at each look because its z-statistic is above ``high``, and because it is below ``low``.

    The spread grows with ``shares``; the z-statistic has mean ``effect`` at
    the end of the test. Where ``low`` is not below ``high``, every test stops.
    """
    path, left = _Unstopped(), 1.0
    above, below = np.zeros(len(shares)), np.zeros(len(shares))
    for k, share in enumerate(shares):
        up, down = (z[k] * np.sqrt(share) - effect * share for z in (high, low))
        above[k] = path.above(share, up)
        below[k] = left - (path.above(share, down) if down < up else above[k])
        left -= above[k] + below[k]
        if left < 1e-6:  # nothing but rounding errors may be left
            break
        path.stop(share, up, down)
    return above, below


def open_levels(days: Sequence[float], spreads: Sequence[float], alpha: float) -> np.ndarray:
    """One-sided level for each look, so that any number of looks rejects a true null in at most ``alpha`` of tests.

    ``days`` since the first possible look, and ``spreads`` as in :func:`levels`.
    The one tuning number is set by the pace of the first week, so that the levels are most
    generous after about four weeks if customers keep entering at that pace.
    It changes how fast an effect is found, not the error rate. Before, the level
    is 0: one day alone says little about the pace, if customers come in waves or
    the test starts small.
    """
    week = np.flatnonzero(np.asarray(days) >= _FIRST_WEEK)
    out = np.zeros(len(days))
    if not len(week):
        return out
    after = spreads[week[0]] / days[week[0]] * _TIGHTEST
    tuning = after / (-lambertw(-((2 * alpha) ** 2) / np.e, -1).real - 1)
    for k in week:
        spread = spreads[k]
        goal = np.log((spread + tuning) / tuning) / 2 - np.log(2 * alpha)
        x = brentq(lambda x: x**2 / 2 + norm.logcdf(x) - goal, 0, np.sqrt(2 * (goal + np.log(2))))  # noqa: B023
        out[k] = norm.sf(x * np.sqrt((spread + tuning) / spread))
    return out
