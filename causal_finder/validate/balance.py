# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Covariate balance: standardised mean differences between arms, raw or weighted."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..core.result import Check

#: The usual rule of thumb: an absolute standardised mean difference above 0.1 is imbalance.
SMD_THRESHOLD = 0.1


def standardized_mean_differences(
    X: np.ndarray,
    names: Sequence[str],
    in_a: np.ndarray,
    in_b: np.ndarray,
    w_a: np.ndarray | None = None,
    w_b: np.ndarray | None = None,
) -> pd.Series:
    """``(mean_a - mean_b) / sqrt((var_a + var_b) / 2)`` per column.

    Means are weighted by ``w_a`` and ``w_b`` (weights of the units in each
    arm) when given; the scale always uses the unweighted variances, so
    weighting cannot shrink a difference by inflating the denominator. A
    column that is constant in both arms at different values gives infinity.
    NaN if an arm has no units, or only units with weight 0.
    """
    X = np.asarray(X, float)
    in_a, in_b = np.asarray(in_a, bool), np.asarray(in_b, bool)
    Xa, Xb = X[in_a], X[in_b]
    ma, mb = (
        np.average(x, axis=0, weights=w) if len(x) and (w is None or np.sum(w) > 0) else np.full(X.shape[1], np.nan)
        for x, w in ((Xa, w_a), (Xb, w_b))
    )
    va = Xa.var(axis=0, ddof=1) if len(Xa) > 1 else np.zeros(X.shape[1])
    vb = Xb.var(axis=0, ddof=1) if len(Xb) > 1 else np.zeros(X.shape[1])
    scale = np.sqrt((va + vb) / 2)
    rounding = 1e-12 * np.maximum(np.abs(ma), np.abs(mb))
    with np.errstate(divide="ignore", invalid="ignore"):  # infinite: constant in both arms, at different values
        smd = np.where(np.abs(ma - mb) <= rounding, 0.0, (ma - mb) / np.where(scale > rounding, scale, 0.0))
    return pd.Series(smd, index=list(names), name="smd")


def balance_check(smd: pd.Series, name: str = "balance", weighted: bool = True) -> Check:
    """Warn when any absolute standardised mean difference exceeds :data:`SMD_THRESHOLD`."""
    if smd.isna().all():  # also when there is no column
        return Check(name, "not_run", None, message="no covariates to check, or an arm without units")
    worst = smd.abs().idxmax()
    value = float(smd.abs().max())
    what = "after weighting" if weighted else "between arms"
    bad = value > SMD_THRESHOLD
    return Check(
        name,
        "warn" if bad else "pass",
        {"max_abs_smd": value, "worst": worst, "smd": smd.round(4).to_dict()},
        threshold=SMD_THRESHOLD,
        message=(
            f"covariates are imbalanced {what} (|SMD| {value:.3f} for {worst!r})"
            if bad
            else f"covariates are balanced {what} (max |SMD| {value:.3f})"
        ),
    )
