# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The rollout effect of a campaign test whose holdouts leaked (docs/design.md, Section 10.12).

For one arm with contact rates ``p1`` (campaign group) and ``p0`` (holdouts),
the campaign as delivered against contacting nobody is::

    rollout(r) = ITT * (1 + r * p0 / (p1 - p0))

where ``r`` is the effect of contact on the contacted holdouts, relative to
its effect on compliers. ``r`` is not identified, so intervals here span a
range of it, and of the contact rates when the contact records are
incomplete. All estimates sit in one vector ``theta`` with a joint robust
covariance ``V``; errors follow by the delta method.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from ..estimation.iv import hc2, ols

GROUPS = ("holdout", "campaign")
Rate = tuple[float, np.ndarray]  # a value and its gradient in theta


# ---------------------------------------------------------------------- settings
def _range(value: Any, what: str, low: float = -np.inf, high: float = np.inf) -> tuple[float, float]:
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is a pair (low, high)") from None
    if not (np.isfinite([lo, hi]).all() and low <= lo <= hi <= high):
        raise ValueError(f"{what} must be a pair (low, high) of finite, ordered, allowed values")
    return lo, hi


def check_response(value: Any, arms: list) -> dict:
    """``leaked_response`` as ``{arm: (low, high)}``. The range must contain 1, where the estimate is taken."""
    if isinstance(value, Mapping):
        if set(value) != set(arms):
            raise ValueError(f"leaked_response needs one range for each of the arms {arms}")
        out = {a: _range(value[a], f"leaked_response[{a!r}]") for a in arms}
    else:
        out = dict.fromkeys(arms, _range(value, "leaked_response"))
    if any(not lo <= 1 <= hi for lo, hi in out.values()):
        raise ValueError("leaked_response must contain 1 (contacted holdouts responded like the others)")
    return out


def check_contact_errors(value: Any, arms: list) -> dict:
    """``contact_errors`` as ``{arm: {group: {"missed" | "false" | "rate": (low, high)}}}``."""
    if value is None:
        return {a: {} for a in arms}
    if not isinstance(value, Mapping) or not value:
        raise ValueError("contact_errors is a mapping with 'holdout' and/or 'campaign', or one of these per arm")
    if set(value) <= set(GROUPS):
        value = dict.fromkeys(arms, value)
    elif not set(value) <= set(arms):
        raise ValueError(f"contact_errors has the keys 'holdout' and 'campaign', or arms among {arms}")
    out: dict = {a: {} for a in arms}
    for arm, groups in value.items():
        if not isinstance(groups, Mapping) or not set(groups) <= set(GROUPS):
            raise ValueError(f"contact_errors[{arm!r}] has the keys 'holdout' and/or 'campaign'")
        for group, spec in groups.items():
            if not isinstance(spec, Mapping) or not spec or not set(spec) <= {"missed", "false", "rate"}:
                raise ValueError(f"contact_errors for {group!r} holds 'missed', 'false' or 'rate' ranges")
            if "rate" in spec and len(spec) > 1:
                raise ValueError("give 'rate', or 'missed' and 'false', not both")
            ranges = {k: _range(v, f"contact_errors {k!r}", 0.0, 1.0) for k, v in spec.items()}
            if ranges.get("missed", (0.0, 0.0))[1] == 1:
                raise ValueError("'missed' must stay below 1; use 'rate' when contacts were never recorded")
            out[arm][group] = ranges
    return out


# ---------------------------------------------------------------------- estimates and their covariance
def fit(y: np.ndarray, X: np.ndarray, cov_type: str, scale: np.ndarray | None) -> dict:
    return ols(y, X, cov_type, scale=scale)


def joint_covariance(fits: list[dict], cov_type: str, groups: np.ndarray | None, arms: np.ndarray) -> np.ndarray:
    """Robust covariance of the stacked coefficients of least squares fits on the same rows.

    Its diagonal blocks equal the covariance :func:`~causal_finder.estimation.iv.ols` gives for each fit. Rows
    that a fit marks as ``"exact"`` have an error of 0, also a customer who is alone in a group.
    """
    if groups is None and cov_type == "HC2":
        weights, leverage = (
            [f["U"] @ f["B"].T for f in fits],
            [np.where(f.get("exact", False), 0.0, (f["U"] ** 2).sum(axis=1)) for f in fits],
        )
        return hc2(weights, [f["resid"] for f in fits], leverage, arms)
    scores = []
    codes = np.unique(np.asarray(groups), return_inverse=True)[1] if groups is not None else None
    for f in fits:
        U, u = f["U"], f["resid"]
        n, k = U.shape
        if codes is not None:
            u = u * (1.0 if f["scale"] is None else f["scale"])
        elif cov_type == "HC1":
            u = u * np.sqrt(n / (n - k) if n > k else np.nan)
        s = (U * u[:, None]) @ f["B"].T
        if codes is not None:
            summed = np.zeros((codes.max() + 1, k))
            np.add.at(summed, codes, s)
            s = summed
        scores.append(s)
    S = np.column_stack(scores)
    return S.T @ S


def standard_error(grad: np.ndarray, V: np.ndarray) -> float:
    if not np.isfinite(grad).all():
        return float("nan")
    used = np.flatnonzero(grad)  # V can be NaN for another arm
    variance = grad[used] @ V[np.ix_(used, used)] @ grad[used]
    return float(np.sqrt(np.maximum(variance, 0.0)))


# ---------------------------------------------------------------------- one arm
@dataclass(frozen=True)
class ArmContact:
    """Where one arm's numbers sit in ``theta``, and what is assumed about them.

    ``itt``: position of the ITT. ``rates``: per group, the positions of the
    contact rate with missing records counted as not contacted and as
    contacted. ``free``: positions of the bounds that assume nothing about
    the contacted holdouts, if computed.
    """

    itt: int
    rates: dict[str, tuple[int, int]]
    errors: dict[str, dict]
    response: tuple[float, float]
    free: tuple[int, int] | None = None

    def rate_middle(self, theta: np.ndarray, group: str) -> Rate:
        """The contact rate among recorded customers, corrected by the middle of the stated error ranges."""
        spec = self.errors.get(group, {})
        grad = np.zeros_like(theta)
        if "rate" in spec:
            return sum(spec["rate"]) / 2, grad
        i, j = self.rates[group]
        low, known = theta[i], theta[i] + 1 - theta[j]
        if not known > 1e-12:
            return float("nan"), np.full_like(theta, np.nan)
        grad[i] += (1 - theta[j]) / known**2
        grad[j] += low / known**2
        missed, false = (sum(spec.get(k, (0.0, 0.0))) / 2 for k in ("missed", "false"))
        return _corrected(low / known, grad, missed, false)

    def rate_ends(self, theta: np.ndarray, group: str) -> list[Rate]:
        """The lowest and highest contact rate the records and the stated errors allow."""
        spec = self.errors.get(group, {})
        if "rate" in spec:
            return [(p, np.zeros_like(theta)) for p in spec["rate"]]
        out = []
        for end, i in enumerate(self.rates[group]):
            grad = np.zeros_like(theta)
            grad[i] = 1.0
            missed, false = spec.get("missed", (0.0, 0.0))[end], spec.get("false", (0.0, 0.0))[1 - end]
            out.append(_corrected(theta[i], grad, missed, false))
        return out if out[0][0] != out[1][0] else out[:1]


def _corrected(rate: float, grad: np.ndarray, missed: float, false: float) -> Rate:
    a = (1 - false) / (1 - missed)
    return (a * rate, a * grad) if a * rate <= 1 else (1.0, np.zeros_like(grad))


def rollout_value(tau: Rate, p1: Rate, p0: Rate, r: float) -> Rate:
    """``ITT * (1 + r * p0 / (p1 - p0))`` and its gradient; NaN unless ``p1 > p0``."""
    d = p1[0] - p0[0]
    if not d > 1e-12:  # equal rates can differ by rounding
        return float("nan"), np.full_like(tau[1], np.nan)
    g = 1 + r * p0[0] / d
    return float(tau[0] * g), g * tau[1] + tau[0] * r * (p1[0] * p0[1] - p0[0] * p1[1]) / d**2


def cace_value(tau: Rate, p1: Rate, p0: Rate, r: float = 1.0) -> Rate:
    """``ITT / (p1 - p0)`` and its gradient (``r`` plays no part)."""
    d = p1[0] - p0[0]
    if not d > 1e-12:  # equal rates can differ by rounding
        return float("nan"), np.full_like(tau[1], np.nan)
    return float(tau[0] / d), tau[1] / d - tau[0] * (p1[1] - p0[1]) / d**2


# ---------------------------------------------------------------------- one arm, or one arm minus the reference
class RolloutFit:
    """All arms' numbers with their covariance; answers for one arm, or for one arm minus another.

    ``reach(*arms)``: how many standard errors an interval for these arms reaches.
    """

    def __init__(self, theta: np.ndarray, V: np.ndarray, arms: dict[Any, ArmContact], reach: Callable) -> None:
        self.theta, self.V, self.arms, self.reach = theta, V, arms, reach

    def _tau(self, arm: Any) -> Rate:
        grad = np.zeros_like(self.theta)
        grad[self.arms[arm].itt] = 1.0
        return float(self.theta[self.arms[arm].itt]), grad

    def _z(self, arm: Any, ref: Any) -> float:
        return self.reach(*(a for a in (arm, ref) if a is not None))

    def point(self, value: Callable, arm: Any, ref: Any = None) -> tuple[float, float]:
        """Estimate and standard error at response 1 and the middle of the record ranges."""

        def one(a):
            c = self.arms[a]
            rates = c.rate_middle(self.theta, "campaign"), c.rate_middle(self.theta, "holdout")
            return value(self._tau(a), *rates, 1.0)

        est, grad = one(arm)
        if ref is not None:
            e0, g0 = one(ref)
            est, grad = est - e0, grad - g0
        return est, standard_error(grad, self.V)

    def envelope(self, value: Callable, arm: Any, ref: Any = None) -> tuple[float, float]:
        """The lowest and highest interval limits over the ends of every stated range, each arm on its own.

        In the response, the ends are where the extremes are: the estimate is
        linear in it and its standard error convex. Unbounded if the ranges
        allow the holdouts to have been contacted as often as the campaign group.
        """

        def every(a):
            c = self.arms[a]
            ends = product(c.rate_ends(self.theta, "campaign"), c.rate_ends(self.theta, "holdout"), c.response)
            return [value(self._tau(a), p1, p0, r) for p1, p0, r in ends]

        zero = [(0.0, np.zeros_like(self.theta))]
        lo, hi, z = np.inf, -np.inf, self._z(arm, ref)
        for (e1, g1), (e0, g0) in product(every(arm), every(ref) if ref is not None else zero):
            est, se = e1 - e0, standard_error(g1 - g0, self.V)
            if np.isfinite(est) and np.isnan(z * se):
                return np.nan, np.nan
            if not np.isfinite(est):
                return -np.inf, np.inf
            lo, hi = min(lo, est - z * se), max(hi, est + z * se)
        return float(lo), float(hi)

    def break_even(self, arm: Any, ref: Any) -> float:
        """The response, the same in both arms, at which their rollout effects are equal; NaN if not above 0."""
        slope, gap = 0.0, 0.0
        for a, sign in ((arm, 1.0), (ref, -1.0)):
            p1, p0 = (self.arms[a].rate_middle(self.theta, g)[0] for g in ("campaign", "holdout"))
            tau = self._tau(a)[0]
            slope += sign * tau * (p0 / (p1 - p0) if p1 - p0 > 1e-12 else np.nan)
            gap += sign * tau
        r = -gap / slope if np.isfinite(slope) and slope != 0 else float("nan")
        return float(r) if r >= 0 else float("nan")

    def no_assumption_bounds(self, arm: Any, ref: Any = None) -> tuple[float, float]:
        """Bounds with sampling error, for a yes/no outcome, that assume nothing about the response."""
        a, b = self.arms[arm].free, self.arms[ref].free if ref is not None else None
        if a is None:
            return float("nan"), float("nan")
        limits = []
        for end, side in ((0, -1.0), (1, 1.0)):
            grad = np.zeros_like(self.theta)
            grad[a[end]] = 1.0
            if b is not None:
                grad[b[1 - end]] = -1.0
            limits.append(float(grad @ self.theta) + side * self._z(arm, ref) * standard_error(grad, self.V))
        return limits[0], limits[1]

    def first_stage_F(self, arm: Any) -> float:
        """The smallest robust F of assignment on contact over the record ranges; 0 if it can vanish."""
        c, worst = self.arms[arm], np.inf
        for p1, p0 in product(c.rate_ends(self.theta, "campaign"), c.rate_ends(self.theta, "holdout")):
            d, se = p1[0] - p0[0], standard_error(p1[1] - p0[1], self.V)
            if not d > 1e-12:
                return 0.0
            worst = min(worst, (d / se) ** 2 if se > 0 else np.inf)
        return float(worst)

    def details(self, arm: Any, ref: Any = None) -> dict:
        est, se = self.point(rollout_value, arm, ref)
        lo, hi = self.envelope(rollout_value, arm, ref)
        free = self.no_assumption_bounds(arm, ref)
        half = self._z(arm, ref) * se
        se = np.nan if np.isnan(half) else se  # too few customers to know it
        return {
            "estimate": est,
            "se": se,
            "ci_low_at_1": est - half,
            "ci_high_at_1": est + half,
            "ci_low": lo,
            "ci_high": hi,
            "break_even": self.break_even(arm, ref) if ref is not None else float("nan"),
            "no_assumption_low": free[0],
            "no_assumption_high": free[1],
            "first_stage_F": min(self.first_stage_F(a) for a in (arm, ref) if a is not None),
        }


def details_table(rows: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).T.astype(float).rename_axis("quantity")
