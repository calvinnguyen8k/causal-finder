# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Power of a Wald z-test, and its inverse (docs/design.md, Section 10.9)."""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats

ALTERNATIVES = ("two-sided", "larger", "smaller")


def check_alternative(alternative: str) -> None:
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative is one of {ALTERNATIVES}")


def z_power(x: float, alpha: float, alternative: str = "two-sided") -> float:
    """Power of a z-test whose statistic is normal with mean ``x`` (effect / SE) and variance 1."""
    if not np.isfinite(x):
        return float("nan")
    if alternative == "two-sided":
        z = stats.norm.ppf(1 - alpha / 2)
        return float(stats.norm.cdf(x - z) + stats.norm.cdf(-x - z))
    z = stats.norm.ppf(1 - alpha)
    if alternative == "larger":
        return float(stats.norm.cdf(x - z))
    return float(stats.norm.cdf(-x - z))


def z_for_power(power: float, alpha: float, alternative: str = "two-sided") -> float:
    """The standardised effect ``x >= 0`` (``x <= 0`` for ``"smaller"``) whose power is ``power``."""
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")
    if alternative != "two-sided":
        x = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
        return float(x if alternative == "larger" else -x)
    if power <= alpha:
        return 0.0
    hi = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power) + 1.0
    return float(optimize.brentq(lambda x: z_power(x, alpha) - power, 0.0, hi, xtol=1e-12))
