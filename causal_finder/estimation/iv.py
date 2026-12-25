# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Instrumental variables: two-stage least squares, the Wald estimator and Anderson-Rubin intervals.

An instrument ``Z`` moves the treatment ``D`` and affects the outcome only
through it. With a randomised binary instrument and binary treatment, the
estimate is the complier average causal effect (LATE): the effect of ``D``
on the units whose treatment follows the instrument (Angrist, Imbens and
Rubin, 1996). With a continuous treatment and constant effects, it is the
effect of one unit of ``D``.

Assumptions, none of which the data can fully check:

- the instrument is as good as random (given the covariates);
- exclusion: the instrument affects the outcome only through the treatment;
- monotonicity (for the LATE reading): nobody is moved against the instrument;
- relevance: the instrument changes the treatment. This one is testable, and
  the first-stage F statistic is reported. When it is weak (below
  ``weak_f``), Wald intervals under-cover, so the result's interval is the
  Anderson-Rubin confidence set, which is valid however weak the instrument.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..core.base import Estimator
from ..core.data import CausalData
from ..core.design import centred, design_matrix, least_squares, orthonormal, standardiser
from ..core.graph import Graph
from ..core.query import ATE, Query
from ..core.result import Assumption, Check, Diagnostics, EffectResult, Result, Uncertainty

MIN_CLUSTERS = 20  # below this, cluster-robust intervals can be too narrow


# --------------------------------------------------------------------------- linear algebra
def hc2(
    weights: list[np.ndarray],
    resid: list[np.ndarray],
    leverage: list[np.ndarray],
    blocks: np.ndarray | None = None,
) -> np.ndarray:
    """HC2 covariance of the coefficients of one or more least squares fits on the same rows.

    ``weights`` holds each fit's matrix (rows x coefficients) of what a unit
    of residual adds to each coefficient. A row with a coefficient to itself
    (leverage 1) has no residual, and says nothing about its own variance. It
    gets the covariance of the other rows' residuals, of its own block if
    ``blocks`` labels them. If those residuals are all 0, as in an arm without
    conversions, all rows count. If there are no other rows, or no residuals
    at all, the coefficients that the row adds to are NaN, and the others are
    not touched.
    """
    A, u, h = np.column_stack(weights), np.column_stack(resid), np.column_stack(leverage)
    fit = np.repeat(np.arange(len(weights)), [w.shape[1] for w in weights])
    own = h > 1 - 1e-10
    S = A * np.where(own, 0.0, u / np.sqrt(np.where(own, 1.0, 1 - h)))[:, fit]
    V = S.T @ S
    codes = np.zeros(len(A), dtype=int) if blocks is None else pd.factorize(blocks)[0]
    for c in np.unique(codes[own.any(axis=1)]):
        rows = codes == c
        free = np.where(own, 0.0, 1 - h)
        flat = np.abs(u[rows]).max(axis=0) <= 1e-10 * np.abs(u).max(axis=0)
        flat &= free[rows].sum(axis=0) > 0
        used_rows = rows[:, None] | flat
        dof = np.where(np.abs(u).max(axis=0) > 0, (free * used_rows).sum(axis=0), 0.0)
        spread = u * used_rows / np.sqrt(np.where(dof > 0, dof, np.nan))
        alone = (A * own[:, fit])[rows]
        alone[np.abs(alone) < 1e-10 * np.abs(A).max(axis=0)] = 0.0  # rounding
        used = alone.T @ alone
        V = V + np.where(used != 0, used * (spread.T @ spread)[np.ix_(fit, fit)], 0.0)
    return V


def sandwich(
    X: np.ndarray,
    resid: np.ndarray,
    bread: np.ndarray,
    cov_type: str = "HC1",
    groups: np.ndarray | None = None,
    leverage: np.ndarray | None = None,
) -> np.ndarray:
    """Heteroskedasticity- or cluster-robust covariance ``bread @ meat @ bread``.

    ``cov_type``: ``"HC0"``; ``"HC1"`` (times ``n / (n - k)``); ``"HC2"``
    (residuals scaled by ``1 / (1 - h_ii)``, needs ``leverage``); with
    ``groups``, cluster-robust with the ``G / (G - 1) * (n - 1) / (n - k)``
    correction (CR1) unless ``cov_type="HC0"``.
    """
    n, k = X.shape
    if groups is not None:
        g_codes = np.unique(np.asarray(groups), return_inverse=True)[1]
        G = int(g_codes.max()) + 1
        scores = np.zeros((G, k))
        np.add.at(scores, g_codes, X * resid[:, None])
        meat = scores.T @ scores
        if cov_type != "HC0":
            meat *= G / (G - 1) * (n - 1) / (n - k) if n > k else np.nan
        return bread @ meat @ bread
    if cov_type == "HC2":
        if leverage is None:
            raise ValueError("HC2 needs the leverage of each row")
        return hc2([X @ bread], [resid], [leverage])
    if cov_type not in ("HC0", "HC1"):
        raise ValueError("cov_type is 'HC0', 'HC1' or 'HC2'")
    meat = (X * resid[:, None] ** 2).T @ X
    if cov_type == "HC1":
        meat *= n / (n - k) if n > k else np.nan
    return bread @ meat @ bread


def _centred_outcome(y: np.ndarray) -> np.ndarray:
    """``y`` minus its mean, so that rounding is relative to its spread, not its size. Exactly 0 if constant."""
    yc = y - y.mean()
    return yc if np.abs(yc).max() > 8 * np.finfo(float).eps * np.abs(y).max() else np.zeros(len(y))


def ols(
    y: np.ndarray,
    X: np.ndarray,
    cov_type: str = "HC1",
    groups: np.ndarray | None = None,
    blocks: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> dict:
    """Least squares with a robust covariance; ``X`` includes the constant.

    ``scale``, with ``groups``: what to multiply each row's residual by, in
    place of the CR1 correction.
    """
    U, B = orthonormal(X)
    beta = U.T @ y
    yc = _centred_outcome(y)
    resid = yc - U @ (U.T @ yc)
    if np.abs(resid).max() <= 1e-12 * np.abs(yc).max():
        resid = np.zeros(len(y))  # an exact fit, up to rounding
    cov = _robust(U, B, resid, cov_type, groups, blocks, scale)
    return {"beta": B @ beta, "cov": cov, "resid": resid, "U": U, "B": B, "scale": scale}


def _robust(U, B, resid, cov_type, groups, blocks, scale) -> np.ndarray:
    """Robust covariance of ``B @ U.T @ y``, for orthonormal ``U``."""
    if groups is None and cov_type == "HC2":
        return hc2([U @ B.T], [resid], [(U**2).sum(axis=1)], blocks)
    if groups is not None and scale is not None:
        resid, cov_type = resid * scale, "HC0"
    return B @ sandwich(U, resid, np.eye(U.shape[1]), cov_type, groups) @ B.T


def _own_part(Z: np.ndarray, W: np.ndarray) -> np.ndarray:
    """What ``W``, with a constant, leaves of each column of ``Z``: exactly 0 if ``W`` fixes the column.

    Next to ``W`` it has the same coefficients as ``Z``, also if ``Z`` nearly
    equals a covariate, where either could be taken for the redundant one.
    """
    Zc = centred(Z)
    rounding = np.maximum(1e-10 * np.abs(Zc).max(axis=0), 1e-12 * np.abs(Z).max(axis=0))
    own = Zc - W @ least_squares(W, Zc)
    return np.where(np.abs(own).max(axis=0) > rounding, own, 0.0)


def tsls(
    y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    cov_type: str = "HC1",
    groups: np.ndarray | None = None,
    blocks: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> dict:
    """Two-stage least squares of ``y`` on endogenous ``D`` (n x p) and exogenous ``W`` (with the constant).

    Instruments are ``Z`` (n x m, m >= p) and ``W``. Returns the coefficients
    (``D`` first, then ``W``), their robust covariance and the residuals. The
    coefficient of a column of ``D`` is NaN if ``W`` fixes it, as when everyone
    is treated, or if the instruments add nothing to ``W``. ``"HC2"`` takes
    the leverage in the second stage, which with one binary instrument gives
    the delta method's error of the ratio; ``blocks`` as in :func:`hc2`,
    ``scale`` as in :func:`ols`.
    """
    D = D.reshape(len(y), -1)
    Z = Z.reshape(len(y), -1)
    if Z.shape[1] < D.shape[1]:
        raise ValueError("need at least as many instruments as endogenous variables")
    D = np.where(_own_part(D, W).any(axis=0), D, 0.0)
    X = np.column_stack([W, D])  # W first: what it explains is not credited to D
    Uz, _ = orthonormal(np.column_stack([_own_part(Z, W), W]))
    T = standardiser(X)
    Xs = X @ T
    U, B = orthonormal(Uz @ (Uz.T @ Xs), standardise=False)  # a small column here means weak instruments
    beta = B @ (U.T @ y)
    resid = y - Xs @ beta
    B = T @ B
    beta, cov = T @ beta, _robust(U, B, resid, cov_type, groups, blocks, scale)
    k = W.shape[1]
    unknown = k + np.flatnonzero((U[:, k:] == 0).all(axis=0))
    beta[unknown] = cov[unknown] = cov[:, unknown] = np.nan
    order = np.r_[k : X.shape[1], :k]
    return {"beta": beta[order], "cov": cov[np.ix_(order, order)], "resid": resid}


def first_stage(
    d: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    cov_type: str = "HC1",
    groups: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> dict:
    """Coefficients of the excluded instruments on ``d`` and their robust Wald F statistic.

    An instrument that ``W`` fixes gets a coefficient of 0 and does not count
    in F. F is 0 if there are not more rows than coefficients, or not more
    clusters than instruments.
    """
    Z = Z.reshape(len(d), -1)
    Z = _own_part(Z, W)
    own = np.flatnonzero(Z.any(axis=0))
    coef, cov = np.zeros(Z.shape[1]), np.zeros((Z.shape[1], Z.shape[1]))
    Z, m = Z[:, own], len(own)
    if len(d) <= m + W.shape[1] or (groups is not None and len(np.unique(groups)) <= m):
        coef[own] = least_squares(np.column_stack([Z, W]), d)[:m]
        return {"coef": coef, "cov": np.full_like(cov, np.nan), "F": 0.0, "m": len(coef)}
    fit = ols(d, np.column_stack([Z, W]), cov_type, groups, scale=scale)
    b, V = fit["beta"][:m], fit["cov"][:m, :m]
    rounding = max(1e-12 * np.abs(_centred_outcome(d)).max(), 8 * np.finfo(float).eps * np.abs(d).max())
    b = np.where(np.abs(b) * np.abs(Z).max(axis=0) > rounding, b, 0.0)
    coef[own], cov[np.ix_(own, own)] = b, V
    if not fit["resid"].any():  # perfect compliance: no residual, so no error
        F = np.inf if b.any() else 0.0
    else:
        u2 = fit["resid"] ** 2
        F = _Wald(fit["B"][:m], fit["U"], groups is not None)(b, V, u2.mean(), u2.max()) / max(m, 1)
    return {"coef": coef, "cov": cov, "F": F, "m": len(coef)}


def assigned_whole(moved: np.ndarray, codes: np.ndarray) -> bool:
    """Whether clusters got the instruments or the assignment as a whole, up to a few exceptions.

    So if the share of the variance between clusters is closer to 1 than to
    what chance gives if rows were assigned one by one: about half in
    clusters of 2.
    """
    moved = centred(moved.reshape(len(codes), -1))
    moved = moved[:, moved.any(axis=0)]
    G, n = len(np.unique(codes)), len(codes)
    share = _between(moved / np.sqrt((moved**2).sum(axis=0)), codes) / max(moved.shape[1], 1)
    return G == n or bool(share > (1 + (G - 1) / (n - 1)) / 2)


def between_clusters(X: np.ndarray, codes: np.ndarray) -> float:
    """How many of the coefficients on ``X`` only the clusters tell.

    A column that is constant within clusters counts as 1, a column that
    varies only within them as 0, and others as the share of their variance
    between clusters. Redundant columns count once.
    """
    return _between(orthonormal(centred(X))[0], codes) if X.shape[1] else 0.0


def _between(U: np.ndarray, codes: np.ndarray) -> float:
    """Sum over the columns (each with sum of squares 1) of the share of their variance between clusters."""
    size = np.bincount(codes)
    size = np.where(size > 0, size, 1)
    return float(sum((np.bincount(codes, u) ** 2 / size).sum() for u in U.T))


def cluster_codes(frame: pd.DataFrame, cluster: Hashable) -> np.ndarray:
    """Codes 0, 1, ... of the clusters. A missing cluster is an error: such rows are not one cluster."""
    if frame[cluster].isna().any():
        raise ValueError(f"{int(frame[cluster].isna().sum())} rows have no {cluster!r}")
    return pd.factorize(frame[cluster])[0]


def cluster_factors(codes: np.ndarray, split: bool = False) -> tuple[np.ndarray, float]:
    """What corrects the squared residuals of each row for one group's mean, and the degrees of freedom.

    A large cluster pulls the mean towards itself, so its residual is too
    small. With a cluster's share ``p`` of the rows and ``S = sum(p**2)``, the
    factor ``1 / (1 - 2 p + S)`` makes the clustered variance unbiased if
    clusters are independent and equally variable. ``1 / S`` is the number of
    equal clusters that would do as well. With equal clusters the factor is
    ``G / (G - 1)`` and the degrees of freedom are ``G - 1``.

    ``split``: clusters are split between the compared groups, so what a
    cluster's rows share cancels, and the factor is ``1 / (1 - p)``: unbiased
    for independent rows, and nearly the same in both groups.
    """
    p = np.bincount(codes) / len(codes)
    S = (p**2).sum()
    return (1 / (1 - p) if split else 1 / (1 - 2 * p + S))[codes], max(1 / S - 1, 1.0)


def _side_scale(
    Z: np.ndarray, codes: np.ndarray, whole: bool, W: np.ndarray | None = None
) -> tuple[np.ndarray, float, float] | None:
    """For one instrument with two values: :func:`cluster_factors` of each side as a scale of the residuals.

    Each side's clusters are charged for its mean and, if ``W`` is given, for
    their part of the slopes on ``W``, which both sides share: the leverage
    of the side's clusters. Also the smaller side's degrees of freedom, and
    Welch's for the difference between the sides if all clusters are equally
    variable; both are 0 if a side has no clusters left. ``None`` for other
    instruments.
    Without ``whole``, clusters are split between the sides.
    """
    sides = _sides(Z)
    if sides is None:
        return None
    leverage = np.zeros(len(codes))
    if whole and W is not None and W.shape[1] > 1:
        within = W - sum(np.outer(side, W[side].mean(axis=0)) for side in sides)
        size = np.maximum(np.bincount(codes), 1)
        for u in orthonormal(within)[0].T:
            leverage += (np.bincount(codes, u) / size)[codes] ** 2  # sums to the share between clusters
    scale, dof, var = np.empty(len(codes)), [], []
    for side in sides:
        k, used = len(np.unique(codes[side])), 1 + leverage[side].sum()
        if k - used < 1e-6:
            return np.ones(len(codes)), 0.0, 0.0
        factor, free = cluster_factors(codes[side], split=not whole)
        left = (k - used) / (k - 1)
        scale[side] = np.sqrt(factor / left)
        dof.append(max(free * left, 1.0))
        var.append(1 / (free + 1))
    welch = sum(var) ** 2 / sum(v**2 / k for v, k in zip(var, dof, strict=True))
    return scale, min(dof), welch if whole else min(welch, cluster_factors(codes)[1])  # count clusters once


def _effective_clusters(x: np.ndarray, codes: np.ndarray) -> float:
    """How many equally important clusters decide a coefficient, given its regressor ``x``.

    About the smaller side's number for a binary instrument with few clusters
    on one side, and all of them if every cluster has the same spread of ``x``.
    """
    weight = np.bincount(codes, x**2)
    return float(weight.sum() ** 2 / (weight**2).sum()) if weight.any() else float(len(weight))


def _sides(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The rows at each value of a single instrument with two values."""
    Z = Z.reshape(len(Z), -1)
    low, high = Z.min(axis=0), Z.max(axis=0)
    if Z.shape[1] != 1 or low == high or not ((Z == low) | (Z == high)).all():
        return None
    return Z[:, 0] == low, Z[:, 0] == high


class _Wald:
    """``b' V^-1 b`` for coefficients ``b = B @ U.T @ y`` of an :func:`ols` fit and their robust covariance.

    It is computed on contrasts that would be independent with equal errors,
    so neither the units of ``b`` nor the reference level of a category
    matter. A contrast that rests on fewer than about 10 customers can get far
    too small a robust variance, because they fit themselves: two customers of
    a level who both took the treatment have no residual. Its variance is at
    least ``usual``, the variance with equal errors, and what the customer
    with the most influence adds with a squared error of ``largest``. So is
    that of a contrast without any residual, however many customers it has.
    With ``clustered`` covariances such contrasts are left out instead.
    """

    def __init__(self, B: np.ndarray, U: np.ndarray, clustered: bool = False) -> None:
        self.clustered = clustered
        size = np.sqrt((B**2).sum(axis=1))
        self.own = size > 0
        P, S, R = np.linalg.svd(B[self.own] / size[self.own, None], full_matrices=False)
        r = S > 1e-10 * S.max(initial=0.0)
        self.T = (P[:, r] / S[r]).T / size[self.own]
        rows = U @ R[r].T
        reach = (rows**2).sum(axis=1)  # the most influence a row can have on any contrast
        self.top, self.heavy = reach.max(), rows[reach > 0.1]

    def __call__(self, b: np.ndarray, V: np.ndarray, usual: float, largest: float = 0.0) -> float:
        w, Q = np.linalg.eigh(self.T @ V[np.ix_(self.own, self.own)] @ self.T.T)
        empty = w <= 1e-8 * usual
        if self.clustered:
            w = np.where(empty, np.inf, w)
        else:
            influence = ((self.heavy @ Q) ** 2).max(axis=0, initial=0.0)
            w = np.where(influence > 0.1, np.maximum(w, np.maximum(usual, influence * largest)), w)
            w = np.where(empty, np.maximum(w, max(usual, self.top * largest)), w)
        return float(np.sum((Q.T @ (self.T @ b[self.own])) ** 2 / np.where(w > 0, w, np.inf)))


# --------------------------------------------------------------------------- Anderson-Rubin
@dataclass(frozen=True)
class ARSet:
    """An Anderson-Rubin confidence set for one coefficient.

    ``shape`` is ``"bounded"`` (``[lo, hi]``), ``"unbounded"`` (the whole
    line), ``"union"`` (``(-inf, lo] U [hi, inf)``, when the instrument is
    weak), ``"empty"`` (the model is rejected at this level, possible with
    several instruments) or ``"disjoint"`` (several instruments: separate
    pieces, listed in ``pieces``; ``lo`` and ``hi`` are the outer ends).
    """

    lo: float
    hi: float
    shape: str
    level: float
    pieces: tuple = ()

    def contains(self, value: float) -> bool:
        """Whether ``value`` is in the set."""
        if self.shape == "bounded":
            return self.lo <= value <= self.hi
        if self.shape == "union":
            return value <= self.lo or value >= self.hi
        if self.shape == "disjoint":
            return any(a <= value <= b for a, b in self.pieces)
        return self.shape == "unbounded"

    def as_interval(self) -> tuple[float, float]:
        """The smallest interval containing the set."""
        if self.shape in ("bounded", "disjoint"):
            return self.lo, self.hi
        if self.shape == "empty":
            return float("nan"), float("nan")
        return float("-inf"), float("inf")


def anderson_rubin(
    y: np.ndarray,
    d: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    level: float = 0.95,
    cov_type: str = "HC1",
    groups: np.ndarray | None = None,
    dof: float = np.inf,
    extra: float = 0.0,
) -> ARSet:
    """Robust Anderson-Rubin confidence set for the coefficient on one endogenous ``d``.

    For each candidate ``b0``, regress ``y - b0 d`` on the instruments and
    ``W`` and test that the instruments' coefficients are zero with a robust
    Wald test: chi-squared with ``m`` degrees of freedom, or, with ``dof``,
    Hotelling's distribution, which allows for an estimated covariance. The
    set of ``b0`` not rejected has the stated coverage whatever the
    instrument's strength. With ``groups``, ``cov_type`` and ``dof`` are not
    used. The clusters of each side of one binary instrument then have their
    own spread, and the smaller side's number gives the degrees of freedom.
    For other instruments the covariance comes from the clusters' residuals
    under the tested ``b0``, because the residuals of the regression itself
    are too small when a few clusters decide the fit. Covariates that vary
    only between clusters take a degree of freedom each. ``extra`` is
    more variance of the instruments' coefficients on ``y`` than the rows show.
    The test statistic is a ratio of quadratics in ``b0``: the set is solved
    exactly for one instrument and by root finding for several.
    """
    if cov_type not in ("HC0", "HC1", "HC2"):
        raise ValueError("cov_type is 'HC0', 'HC1' or 'HC2'")
    n = len(y)
    if groups is not None:
        codes = np.unique(np.asarray(groups), return_inverse=True)[1]
        G = int(codes.max()) + 1
        given = Z
    Z = Z.reshape(n, -1)
    Z = _own_part(Z, W)
    Z = Z[:, Z.any(axis=0)]  # an instrument that the covariates fix says nothing
    m = Z.shape[1]
    fixed = not _own_part(d.reshape(n, 1), W).any()  # everyone treated, say
    if groups is not None:
        between = assigned_whole(Z, codes)
        used = 1 + (between_clusters(W, codes) if between else 0.0)
        side = _side_scale(given, codes, between, W)
        dof = G - used if side is None else side[1]
    if m == 0 or fixed or n <= m + W.shape[1] or not dof >= m:
        return ARSet(float("-inf"), float("inf"), "unbounded", level)
    Zf = np.column_stack([Z, W])
    k = Zf.shape[1]
    Zf, B = orthonormal(Zf)
    B = B[:m]
    a, b = B @ (Zf.T @ y), B @ (Zf.T @ d)
    uy = y - Zf @ (Zf.T @ y)
    ud = d - Zf @ (Zf.T @ d)

    def meat_cov(u1, u2):
        meat = (Zf * (u1 * u2)[:, None]).T @ Zf
        if cov_type == "HC1":
            meat *= n / (n - k)
        return B @ meat @ B.T

    c = float(
        stats.chi2.ppf(level, m) if np.isinf(dof) else m * dof / (dof - m + 1) * stats.f.ppf(level, m, dof - m + 1)
    )
    if groups is not None:
        # the covariates that the clusters are not charged for take from the rows
        rest = orthonormal(W)[0].any(axis=0).sum() - used
        rows = np.sqrt((n - 1) / (n - 1 - rest))
        if side is None:
            free = dof + 1  # the clusters less what the covariates take
            # A cluster far larger than the others would draw the fit of W to itself, and the others' residuals would
            # then all contain its error. The estimate does not depend on that fit, so large clusters weigh less in it
            light = np.bincount(codes)[codes, None] ** -0.25
            fitted = W @ least_squares(light * W, light * np.column_stack([y, d]))
            u = [np.sqrt(G / free) * (v - f) for v, f in zip((y, d), fitted.T, strict=True)]
            c = free * c / (dof + c)  # the same test, for a covariance that is not centred on the estimate
        else:
            u = np.array([uy, ud]) * side[0]
        scores = np.zeros((2, G, m))
        for s, v in zip(scores, u, strict=True):
            np.add.at(s, codes, rows * (Zf @ B.T) * v[:, None])
        Vyy, Vdd, Vyd = scores[0].T @ scores[0], scores[1].T @ scores[1], scores[0].T @ scores[1]
    elif cov_type == "HC2":
        leverage = (Zf**2).sum(axis=1)
        resid = [np.where(np.abs(u).max() > 1e-12 * np.abs(v).max(), u, 0.0) for u, v in ((uy, y), (ud, d))]
        V = hc2([Zf @ B.T] * 2, resid, [np.where(u.any(), leverage, 0.0) for u in resid])
        Vyy, Vdd, Vyd = V[:m, :m], V[m:, m:], V[:m, m:]
    else:
        Vyy, Vdd = meat_cov(uy, uy), meat_cov(ud, ud)
        Vyd = meat_cov(uy, ud)
    Vyy = Vyy + extra * np.eye(m)
    Vyd = (Vyd + Vyd.T) / 2

    wald = _Wald(B, Zf, groups is not None)
    myy, myd, mdd = uy @ uy / (n - k), uy @ ud / (n - k), ud @ ud / (n - k)

    def stat(b0: float) -> float:
        g = a - b0 * b
        V = Vyy - 2 * b0 * Vyd + b0**2 * Vdd
        return wald(g, V, myy - 2 * b0 * myd + b0**2 * mdd)

    if m == 1 and (wald.clustered or not len(wald.heavy)):
        A = float(b[0] ** 2 - c * Vdd[0, 0])
        B = float(a[0] * b[0] - c * Vyd[0, 0])
        C = float(a[0] ** 2 - c * Vyy[0, 0])
        if abs(A) <= 1e-15 * b[0] ** 2:
            return ARSet(float("-inf"), float("inf"), "unbounded", level)
        disc = B * B - A * C
        if A > 0:
            if disc < 0:
                return ARSet(float("nan"), float("nan"), "empty", level)
            r = np.sqrt(disc)
            return ARSet((B - r) / A, (B + r) / A, "bounded", level)
        if disc <= 0:
            return ARSet(float("-inf"), float("inf"), "unbounded", level)
        r = np.sqrt(disc)
        lo, hi = sorted(((B - r) / A, (B + r) / A))
        return ARSet(lo, hi, "union", level)

    # several instruments, or one that rests on a few customers: no closed form, and the set can be a union of
    # pieces. Map the whole line to (-pi/2, pi/2) with b0 = centre + scale * tan(t), centred on the minimum of the
    # statistic and scaled by a rough standard error so that a narrow set is resolved; scan for sign changes and
    # refine each.
    j = int(np.argmax(np.abs(b) / np.sqrt(np.diag(Vdd) + 1e-300)))
    guess = a[j] / b[j] if b[j] != 0 else 0.0
    centre = float(optimize.minimize_scalar(stat, bracket=(guess - 1.0, guess + 1.0)).x)
    if not np.isfinite(centre):
        centre = 0.0
    V0 = np.diag(Vyy - 2 * centre * Vyd + centre**2 * Vdd)
    V0 = np.maximum(V0, (myy - 2 * centre * myd + centre**2 * mdd) * (B**2).sum(axis=1))
    scale = float(np.sqrt(np.max(V0))) / max(float(np.max(np.abs(b))), 1e-300)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    to_b = lambda x: centre + scale * np.tan(x)  # noqa: E731
    f = lambda x: stat(to_b(x)) - c  # noqa: E731
    t = np.linspace(-np.pi / 2, np.pi / 2, 4003)[1:-1]
    t = np.unique(np.append(t, np.arctan((guess - centre) / scale)))  # where the set is if it is very narrow
    inside = np.array([f(x) for x in t]) <= 0
    if not inside.any():
        if stat(guess) <= c:  # a single point: an outcome without noise
            return ARSet(float(guess), float(guess), "bounded", level)
        return ARSet(float("nan"), float("nan"), "empty", level)
    roots = [float(to_b(optimize.brentq(f, t[i], t[i + 1]))) for i in np.flatnonzero(inside[1:] != inside[:-1])]
    if inside.all():
        return ARSet(float("-inf"), float("inf"), "unbounded", level)
    # pieces of the set, as (start, end) with infinite ends where the scan's ends are inside
    edges = ([float("-inf")] if inside[0] else []) + roots + ([float("inf")] if inside[-1] else [])
    pieces = tuple((float(edges[j]), float(edges[j + 1])) for j in range(0, len(edges), 2))
    if len(pieces) == 1 and np.isfinite(pieces[0]).all():
        return ARSet(pieces[0][0], pieces[0][1], "bounded", level)
    if len(pieces) == 2 and pieces[0][0] == float("-inf") and pieces[1][1] == float("inf"):
        return ARSet(pieces[0][1], pieces[1][0], "union", level)
    lo, hi = pieces[0][0], pieces[-1][1]
    return ARSet(lo, hi, "disjoint", level, pieces)


# --------------------------------------------------------------------------- estimators
def _t_interval(estimate: float, se: float, dof: float, level: float) -> tuple[float, float]:
    if dof <= 1e-6 or np.isnan(se):  # one cluster decides: nothing shows how much clusters differ
        return float("-inf"), float("inf")
    half = stats.t.ppf(0.5 + level / 2, dof) * se
    return estimate - half, estimate + half


class TwoStageLS(Estimator):
    """Two-stage least squares with one endogenous treatment.

    Parameters
    ----------
    instrument : column or columns
        The instrument(s). Categorical instruments are one-hot encoded.
    covariates : columns, optional
        Exogenous controls (default: the data's covariates). They are not an
        adjustment set: the instrument does the identifying.
    cov_type : "HC0" or "HC1" (default)
        Robust covariance. With ``cluster``, cluster-robust (CR1; ``"HC0"``
        drops the small-sample correction).
    cluster : column, optional
        Cluster identifier, for example the customer when one appears in
        several waves. Intervals then use the t distribution. Its degrees of
        freedom are the number of clusters that decide the estimate, minus 1:
        about 3 if a binary instrument has 3 clusters at one value and 60 at
        the other. Covariates that vary only between clusters are counted
        against them, if the instrument does so too. The ``clusters`` check
        warns below 20. A large cluster pulls the fit towards itself: with a
        binary instrument the interval makes up for that, and is then wider
        than the usual clustered standard error in ``se`` says.
    weak_f : float
        First-stage F below which the instrument is called weak and the
        interval is the Anderson-Rubin set (default 10, the Staiger-Stock
        rule of thumb; it is a warning level, not a guarantee).
    interval : "auto", "wald" or "anderson-rubin"
        Which interval the result carries. ``"auto"`` uses Anderson-Rubin
        when the instrument is weak, and for one instrument with more than
        two values when few clusters decide (the ``clusters`` check warns).
    """

    _allow_covariates = True

    def __init__(
        self,
        instrument: Hashable | Iterable[Hashable],
        covariates: Iterable[Hashable] | None = None,
        cov_type: str = "HC1",
        cluster: Hashable | None = None,
        weak_f: float = 10.0,
        interval: str = "auto",
    ) -> None:
        self.instrument = instrument
        self.covariates = covariates
        self.cov_type = cov_type
        self.cluster = cluster
        self.weak_f = weak_f
        self.interval = interval

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.interval not in ("auto", "wald", "anderson-rubin"):
            raise ValueError("interval is 'auto', 'wald' or 'anderson-rubin'")
        if self.cov_type not in ("HC0", "HC1"):
            raise ValueError("cov_type is 'HC0' or 'HC1'")
        t, yname = data.treatment, data.outcome
        if t is None or yname is None:
            raise ValueError("the data needs treatment= and outcome= roles")
        single = isinstance(self.instrument, str) or not isinstance(self.instrument, Iterable)
        inst = [self.instrument] if single else list(self.instrument)
        covs = list(self.covariates) if self.covariates is not None else [c for c in data.covariates if c not in inst]
        if not self._allow_covariates and covs:
            raise ValueError(f"{type(self).__name__} takes no covariates; use TwoStageLS")
        for c in inst:
            if c not in data.specs:
                raise KeyError(f"instrument {c!r} is not in the data")
            if c in (t, yname) or c in covs:
                raise ValueError(f"instrument {c!r} cannot also be the treatment, the outcome or a covariate")
        frame = data.frame
        for c in [t, yname]:
            if not np.issubdtype(np.asarray(frame[c]).dtype, np.number) and data.specs[c].levels is None:
                raise ValueError(f"{c!r} must be numeric (encode a binary treatment as 0/1)")
        self.d_ = self._numeric(data, t)
        self.y_ = self._numeric(data, yname)
        Z, self.instrument_features_ = design_matrix(data, inst)
        if Z.shape[1] == 0:
            raise ValueError("the instrument has a single value")
        Wx, self.covariate_features_ = design_matrix(data, covs)
        n = len(self.y_)
        self.W_ = np.column_stack([np.ones(n), Wx])
        self.Z_ = Z
        self.groups_ = cluster_codes(frame, self.cluster) if self.cluster is not None else None
        self.fit_ = tsls(self.y_, self.d_, Z, self.W_, self.cov_type, self.groups_)
        self.first_ = first_stage(self.d_, Z, self.W_, self.cov_type, self.groups_)
        self.strength_ = self.first_["F"]
        self.reach_ = 1.0  # how much wider the interval is than its standard error says
        if self.groups_ is not None:
            own = _own_part(Z, self.W_)
            decides = own @ least_squares(own, self.d_)  # what the estimate is computed from
            G, whole = self.groups_.max() + 1, assigned_whole(decides, self.groups_)
            taken = between_clusters(self.W_, self.groups_) if whole else 0.0
            worth = min(_effective_clusters(decides, self.groups_), cluster_factors(self.groups_)[1] + 1)
            self.clusters_ = 1 + (worth - 1) * max(G - 1 - taken, 0.0) / max(G - 1, 1)
            if taken and self.cov_type == "HC1":  # CR1 counts coefficients against rows
                factor = (G - 1) / (G - 1 - taken) if G - 1 > taken else np.nan
                self.fit_["cov"] = self.fit_["cov"] * factor
                self.strength_ = 0.0 if np.isnan(factor) else self.first_["F"] / factor
                self.first_ |= {"cov": self.first_["cov"] * factor, "F": self.strength_}
            # clusters of unequal size: the interval of a binary instrument corrects each side's residuals by cluster
            side = _side_scale(Z, self.groups_, whole, self.W_)
            self.dof_ = self.clusters_ - 1
            if side is not None:
                self.dof_ = min(max(self.dof_, 1.0), side[2])
                fair = tsls(self.y_, self.d_, Z, self.W_, "HC1", self.groups_, scale=side[0])["cov"][0, 0]
                self.reach_ = float(np.sqrt(max(1.0, fair / self.fit_["cov"][0, 0])))
                fair = first_stage(self.d_, Z, self.W_, "HC1", self.groups_, side[0])["F"]
                self.strength_ = min(self.strength_, fair)
        self.treatment_, self.outcome_ = t, yname
        self.instruments_, self.covs_ = inst, covs

    @staticmethod
    def _numeric(data: CausalData, col) -> np.ndarray:
        spec = data.specs[col]
        v = data.frame[col].to_numpy()
        if spec.levels is not None and len(spec.levels) == 2 and not np.issubdtype(v.dtype, np.number):
            return (v == spec.levels[1]).astype(float)
        return v.astype(float)

    def _default_query(self) -> Query:
        return ATE(self.treatment_, self.outcome_, (1, 0))

    def anderson_rubin(self, level: float = 0.95) -> ARSet:
        """Anderson-Rubin confidence set for the treatment coefficient."""
        self._check_fitted()
        return anderson_rubin(self.y_, self.d_, self.Z_, self.W_, level, self.cov_type, self.groups_)

    def _ar_interval(self, delta: float, level: float) -> tuple[float, float]:
        lo, hi = (v * delta for v in self.anderson_rubin(level).as_interval())
        return (lo, hi) if np.isnan(lo) else (min(lo, hi), max(lo, hi))

    def _estimate(self, query: Query) -> Result:
        if not isinstance(query, ATE) or query.population != "all":
            raise TypeError(f"{type(self).__name__} answers ATE queries (the compliers' effect, or a constant effect)")
        if query.treatment != self.treatment_ or query.outcome != self.outcome_:
            raise ValueError(f"fitted for {self.treatment_!r} -> {self.outcome_!r}")
        try:
            delta = float(query.arm) - float(query.reference)
        except (TypeError, ValueError) as err:
            raise ValueError("the contrast must be two numbers (for a binary treatment, (1, 0))") from err
        coef = float(self.fit_["beta"][0])
        se = float(np.sqrt(self.fit_["cov"][0, 0]))
        est = coef * delta
        F = self.strength_
        weak = F < self.weak_f
        # with few or very unequal clusters, only the interval of a binary instrument is corrected for them. The set of
        # one instrument is the better choice for others; that of several can be empty, for other reasons
        few = self.groups_ is not None and round(self.clusters_, 6) < MIN_CLUSTERS
        use_ar = self.interval == "anderson-rubin" or (
            self.interval == "auto" and (weak or (few and self.Z_.shape[1] == 1 and _sides(self.Z_) is None))
        )
        checks = [
            Check(
                "first_stage",
                "warn" if weak else "pass",
                {"F": F, "coef": self.first_["coef"].tolist(), "instruments": self.instrument_features_},
                threshold=self.weak_f,
                message=f"first-stage F = {F:.1f}"
                + (
                    f" is below {self.weak_f:g}: the instrument is weak, Wald intervals under-cover"
                    + ("; the interval is the Anderson-Rubin set" if use_ar else "")
                    if weak
                    else "; the instrument moves the treatment"
                ),
            )
        ]
        ar95 = self.anderson_rubin(0.95)
        lo, hi = (v * delta for v in ar95.as_interval())
        checks.append(
            Check(
                "anderson_rubin",
                "pass" if ar95.shape == "bounded" else "warn",
                {"shape": ar95.shape, "ci95": sorted([lo, hi]) if ar95.shape == "bounded" else [lo, hi]},
                message=f"95% Anderson-Rubin set is {ar95.shape}"
                + (f": [{min(lo, hi):.4g}, {max(lo, hi):.4g}]" if ar95.shape == "bounded" else "")
                + (f" (outside [{ar95.lo * delta:.4g}, {ar95.hi * delta:.4g}])" if ar95.shape == "union" else ""),
            )
        )
        if self.groups_ is not None:
            checks.append(
                Check(
                    "clusters",
                    "warn" if few else "pass",
                    self.clusters_,
                    threshold=MIN_CLUSTERS,
                    message=f"about {max(self.clusters_, 0):.0f} of {self.groups_.max() + 1} clusters decide this"
                    + ("; with so few, intervals can be too narrow" if few else ""),
                )
            )
        if use_ar:
            interval = partial(self._ar_interval, delta)
            unc = Uncertainty(se=abs(delta) * se, kind="anderson-rubin", estimate=est, interval=interval)
        elif self.groups_ is not None:
            interval = partial(_t_interval, est, abs(delta) * se * self.reach_, self.dof_)
            unc = Uncertainty(se=abs(delta) * se, kind="analytic", estimate=est, interval=interval)
        else:
            unc = Uncertainty(se=abs(delta) * se, kind="analytic", estimate=est)
        diag = Diagnostics()
        for c in checks:
            diag.add(c)
        assumptions = (
            Assumption("the instrument is as good as randomly assigned (given the covariates)", testable=False),
            Assumption("exclusion: the instrument affects the outcome only through the treatment", testable=False),
            Assumption(
                "monotonicity: no unit takes the treatment because of the instrument's absence (no defiers)",
                testable=False,
                note="needed to read the estimate as the compliers' average effect",
            ),
            Assumption("relevance", testable=True, status=f"first-stage F = {F:.1f}"),
        )
        return EffectResult(
            query=query,
            estimate=est,
            uncertainty=unc,
            diagnostics=diag,
            assumptions=assumptions,
            provenance=self._provenance(),
        )


class Wald(TwoStageLS):
    """The Wald (ratio) estimator: effect of the instrument on the outcome over its effect on the treatment.

    ``ITT_Y / ITT_D`` for a binary instrument, without covariates. It equals
    two-stage least squares with only a constant, which gives its robust
    standard error and the Anderson-Rubin set.
    """

    _allow_covariates = False

    def __init__(
        self,
        instrument: Hashable,
        cov_type: str = "HC1",
        cluster: Hashable | None = None,
        weak_f: float = 10.0,
        interval: str = "auto",
    ) -> None:
        super().__init__(instrument, (), cov_type, cluster, weak_f, interval)

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        super()._fit(data, graph)
        if self.Z_.shape[1] != 1 or set(np.unique(self.Z_)) - {0.0, 1.0}:
            raise ValueError("the Wald estimator needs one binary instrument")

    @property
    def components(self) -> dict[str, float]:
        """The two intention-to-treat effects whose ratio is the estimate."""
        self._check_fitted()
        z = self.Z_[:, 0] == 1
        itt_y = float(self.y_[z].mean() - self.y_[~z].mean())
        itt_d = float(self.d_[z].mean() - self.d_[~z].mean())
        return {"itt_outcome": itt_y, "itt_treatment": itt_d, "ratio": itt_y / itt_d}
