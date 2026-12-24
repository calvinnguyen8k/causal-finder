# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Numeric design matrices from typed variables (shared by estimation and validation)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model

from .data import CausalData
from .variables import VarKind


def design_matrix(data: CausalData, columns: Iterable[Hashable]) -> tuple[np.ndarray, list[str]]:
    """Numeric columns as they are, binary as 0/1, categorical and ordinal one-hot (first level dropped)."""
    frame = data.frame
    parts, names = [], []
    for c in columns:
        spec = data.specs[c]
        col = frame[c]
        if col.isna().any():
            raise ValueError(f"covariate {c!r} has missing values; impute or drop it first")
        if spec.kind in (VarKind.CONTINUOUS, VarKind.COUNT):
            parts.append(col.to_numpy(dtype=float)[:, None])
            names.append(str(c))
        elif spec.kind is VarKind.BINARY:
            v = (col.to_numpy() == spec.levels[1]) if spec.levels is not None else col.to_numpy(dtype=float)
            parts.append(np.asarray(v, dtype=float)[:, None])
            names.append(str(c))
        elif spec.kind in (VarKind.CATEGORICAL, VarKind.ORDINAL):
            levels = spec.levels if spec.levels is not None else tuple(pd.unique(col))
            vals = col.to_numpy()
            for lv in levels[1:]:
                parts.append((vals == lv).astype(float)[:, None])
                names.append(f"{c}={lv}")
        else:
            raise ValueError(f"covariate {c!r} is {spec.kind.value}, which cannot be used for adjustment")
    if not parts:
        return np.zeros((len(frame), 0)), []
    return np.hstack(parts), names


#: A column whose spread is below this share of its size is constant; the rest is rounding.
_ROUNDING = 1e-12
#: A column of a standardised design of which less than this share is left after the columns before it counts as
#: collinear. A smaller share would keep columns whose squared coefficients leave no digits for the others.
_COLLINEAR = 3e-8


def _check_finite(X: np.ndarray) -> None:
    if not np.isfinite(X).all():
        raise ValueError("a covariate has missing or infinite values")


def centred(X: np.ndarray) -> np.ndarray:
    """``X`` minus its column means; a constant column becomes exactly 0, not rounding noise."""
    _check_finite(X)
    Xc = X - X.mean(axis=0)
    return np.where(np.abs(Xc).max(axis=0, initial=0) > _ROUNDING * np.abs(X).max(axis=0, initial=0), Xc, 0.0)


def standardiser(X: np.ndarray) -> np.ndarray:
    """A square ``T`` such that ``X @ T`` spans the same space with columns of the same size.

    The columns get a root mean square of 1. If one of them is constant, the
    others are centred first. Least squares on
    ``X @ T`` is accurate where on ``X`` rounding hides an ordinary column
    behind a balance of 1e8, or the spread of a date behind its size. With
    ``b`` the coefficients there and ``V`` their covariance, ``T @ b`` and
    ``T @ V @ T.T`` are those of ``X``.
    """
    _check_finite(X)
    T = np.eye(X.shape[1])
    size = np.abs(X).max(axis=0)
    constant = np.flatnonzero((size > 0) & (np.ptp(X, axis=0) <= _ROUNDING * size))
    if len(constant):
        c, mean = constant[0], X.mean(axis=0)
        T[c] = -mean / mean[c]
        T[c, c] = 1.0
    Xc = X @ T
    rms = np.sqrt(np.mean(Xc**2, axis=0))
    return T / np.where(np.abs(Xc).max(axis=0) > _ROUNDING * size, rms, np.inf)


def orthonormal(X: np.ndarray, standardise: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``U, B`` with ``U = X @ B``, whose columns are orthonormal and span those of ``X``.

    Coefficients on ``U`` are ``U.T @ y``; ``B`` turns them and their
    covariance into those of ``X``. A column that the columns before it
    determine becomes zeros and gets a coefficient of 0, as in R's ``lm``. So
    put the columns that matter first: sharing the coefficient, as a
    pseudo-inverse does, would halve an effect next to a redundant column.
    Without ``standardise``, a column that is small next to the others counts
    as zero.
    """
    T = standardiser(X) if standardise else np.eye(X.shape[1])
    Xs = X @ T
    R = np.linalg.qr(Xs, mode="r")
    cutoff = _COLLINEAR * np.sqrt((R**2).sum(axis=0)).max(initial=0.0)
    Q, kept = np.zeros((len(R), 0)), []
    for j in range(X.shape[1]):
        v = R[:, j]
        for _ in range(2):  # the second pass removes the rounding error of the first
            v = v - Q @ (Q.T @ v)
        size = np.sqrt(v @ v)
        if size > cutoff:
            Q = np.column_stack([Q, v / size])
            kept.append(j)
    A = np.zeros_like(T)
    A[np.ix_(kept, kept)] = np.linalg.inv(np.linalg.qr(R[:, kept], mode="r"))
    return Xs @ A, T @ A


def gram_inverse(X: np.ndarray) -> np.ndarray:
    """A generalised inverse of ``X.T @ X`` that does not depend on the columns' units."""
    _, B = orthonormal(X)
    return B @ B.T


def is_collinear(X: np.ndarray) -> bool:
    """Whether a column is a combination of the others, by the cutoff of :func:`orthonormal`."""
    U, _ = orthonormal(X)
    return bool((U == 0).all(axis=0).any())


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coefficients of ``y`` on ``X``, accurate next to columns with large units."""
    U, B = orthonormal(X)
    beta = B @ (U.T @ y)
    return beta + B @ (U.T @ (y - X @ beta))  # the second step repairs rounding if y or X is far from 0


def unit_of(y: np.ndarray, weight: np.ndarray | None = None) -> float:
    """The power of two nearest to the spread of ``y``: dividing by it changes no digits. 1 if ``y`` is constant."""
    if weight is None:
        sd = np.std(y, dtype=float)
    else:
        sd = np.sqrt(np.average((y - np.average(y, weights=weight)) ** 2, weights=weight))
    return float(2.0 ** np.round(np.log2(sd))) if sd > 0 else 1.0


class HistGradientBoostingRegressor(ensemble.HistGradientBoostingRegressor):
    """scikit-learn's boosting for a squared error, made independent of the outcome's units.

    Early stopping compares the loss with an absolute ``tol`` of 1e-7. For an
    outcome of 0.001, say, whose squares are about 1e-6, it stopped long
    before the model was fitted.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> HistGradientBoostingRegressor:
        y = np.asarray(y, dtype=float)
        self.unit_ = unit_of(y, sample_weight)
        return super().fit(X, y / self.unit_, sample_weight)

    def predict(self, X: Any) -> np.ndarray:
        return super().predict(X) * self.unit_

    def staged_predict(self, X: Any) -> Any:
        for stage in super().staged_predict(X):
            yield stage * self.unit_

    def _compute_partial_dependence_recursion(self, grid: Any, target_features: Any) -> np.ndarray:
        return super()._compute_partial_dependence_recursion(grid, target_features) * self.unit_


class LinearRegression(linear_model.LinearRegression):
    """scikit-learn's least squares, made independent of the columns' units.

    Recent versions drop directions below 1e-6 of the largest (``tol``), so
    next to a balance in the millions they would ignore every ordinary column.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LinearRegression:
        X = np.asarray(X, dtype=float)
        sd = centred(X).std(axis=0)
        scale = 1 / np.where(sd > 0, sd, 1.0)
        super().fit(X * scale, y, sample_weight)
        self.coef_ = self.coef_ * scale
        return self
