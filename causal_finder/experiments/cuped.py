# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Variance reduction with pre-period data: CUPED, and the helpers CUPAC needs (docs/design.md, Section 10.10).

CUPED (Deng et al., 2013) subtracts ``theta (X - mean X)`` from the outcome,
with ``X`` measured before the test (often the same metric in the
pre-period) and ``theta`` one regression slope for all groups. Under random
assignment the adjusted outcome has the same expected difference between
groups and a smaller variance: ``1 - R2`` of the original, where ``R2`` is
the share of the outcome's variance that ``X`` explains.

:class:`~causal_finder.experiments.CampaignEstimator` already adjusts this
way with ``adjust="lin"`` (one slope per group, Lin 2013, never less
efficient asymptotically) and, with ``adjust="cupac"``, with a cross-fitted
machine-learning prediction of the outcome as the one covariate (Li, Tang
and Bauman, 2020; Guo et al., 2021). :func:`cuped` is the textbook
transform, for adjusted metric columns and for matching other A/B tools.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.data import CausalData
from ..core.design import centred, least_squares


@dataclass(frozen=True)
class CupedResult:
    """The CUPED-adjusted outcome and how much it reduced the variance.

    ``adjusted``: ``Y - (X - mean X) theta``, aligned with the input rows.
    ``theta``: one slope per covariate. ``variance_reduction``: ``1 -``
    (within-group variance of ``adjusted``) / (within-group variance of
    ``Y``), the in-sample R-squared of the covariates; the gain to expect in a
    new test is the out-of-sample value (``CampaignPlan.from_history``).
    ``effect``: with ``groups`` of two values, the adjusted difference in
    means (second level minus first), equal to the ANCOVA coefficient.
    """

    adjusted: pd.Series
    theta: pd.Series
    variance_reduction: float
    effect: float | None = None


def fill_missing(data: CausalData, covariates: Iterable[Hashable]) -> tuple[CausalData, list]:
    """Fill missing values of numeric covariates with their mean and add a 0/1 ``"<name> missing"`` column.

    New customers have no pre-period. Filling with the mean and adding the
    flag keeps every row and keeps the adjusted estimate unbiased under
    random assignment (the flag is measured before assignment too).
    """
    frame = data.frame
    covs, new = [], {}
    for c in covariates:
        col = frame[c]
        if col.isna().any():
            if not pd.api.types.is_numeric_dtype(col):
                raise ValueError(f"covariate {c!r} has missing values and is not numeric; impute it first")
            flag = f"{c} missing"
            new[c] = col.fillna(col.mean()).to_numpy(dtype=float)
            new[flag] = col.isna().to_numpy(dtype=float)
            covs += [c, flag]
        else:
            covs.append(c)
    if not new:
        return data, covs
    keep = [c for c in data.covariates if c not in covs]
    return data.with_columns(new, covariates=[*keep, *covs]), covs


def cuped(
    data: CausalData | pd.DataFrame,
    outcome: Hashable | None = None,
    covariates: Iterable[Hashable] | None = None,
    groups: Hashable | None = None,
    missing: str | None = None,
) -> CupedResult:
    """CUPED-adjust an outcome with pre-period covariates.

    Parameters
    ----------
    data : CausalData or DataFrame
        With a CausalData, ``outcome`` and ``covariates`` default to its roles.
    outcome, covariates : column names
        The covariates must be measured before assignment.
    groups : column, optional
        The randomised groups (for example holdout and campaign). ``theta`` is
        then the within-group slope, so the treatment effect does not leak
        into it, and with two groups the result has the adjusted ``effect``.
        Without it, ``theta`` is the slope over all rows.
    missing : None or "indicator"
        ``"indicator"`` fills missing covariate values with the mean and adds a
        missing flag; ``None`` raises on missing values.
    """
    if isinstance(data, pd.DataFrame):
        if outcome is None or covariates is None:
            raise ValueError("with a DataFrame, name the outcome and the covariates")
        data = CausalData(data, outcome=outcome, covariates=list(covariates))
    outcome = data.outcome if outcome is None else outcome
    covs = list(data.covariates if covariates is None else covariates)
    if outcome is None or not covs:
        raise ValueError("cuped needs an outcome and at least one covariate")
    if missing not in (None, "indicator"):
        raise ValueError("missing is None or 'indicator'")
    if missing == "indicator":
        data, covs = fill_missing(data, covs)
    frame = data.frame
    X = frame[covs].to_numpy(dtype=float)
    y = frame[outcome].to_numpy(dtype=float)
    if np.isnan(X).any() or np.isnan(y).any():
        raise ValueError("missing values: drop them, or pass missing='indicator' for covariates")
    g = frame[groups].to_numpy() if groups is not None else np.zeros(len(y))
    Xw, yw = X.astype(float).copy(), y.copy()
    for lv in pd.unique(g):
        rows = g == lv
        Xw[rows] = centred(X[rows])
        yw[rows] -= y[rows].mean()
    theta = least_squares(Xw, yw)
    adjusted = y - (X - X.mean(axis=0)) @ theta
    resid = yw - Xw @ theta
    vr = 1.0 - float(resid @ resid / (yw @ yw)) if yw @ yw > 0 else 0.0
    effect = None
    levels = pd.unique(g)
    if groups is not None and len(levels) == 2:
        lv = sorted(levels, key=str) if not _is_holdout_campaign(levels) else ["holdout", "campaign"]
        effect = float(adjusted[g == lv[1]].mean() - adjusted[g == lv[0]].mean())
    return CupedResult(
        adjusted=pd.Series(adjusted, index=frame.index, name=f"{outcome} (CUPED)"),
        theta=pd.Series(theta, index=[str(c) for c in covs], name="theta"),
        variance_reduction=vr,
        effect=effect,
    )


def _is_holdout_campaign(levels) -> bool:
    return set(map(str, levels)) == {"holdout", "campaign"}
