# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Numeric design matrices from typed variables (shared by estimation and validation)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn import linear_model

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
#: A direction of a standardised design below this share of the largest counts as collinear.
_COLLINEAR = 1e-10


def column_scale(X: np.ndarray) -> np.ndarray:
    """Factors that bring large columns down to a root mean square of 1; smaller columns keep theirs."""
    return 1 / np.maximum(1.0, np.sqrt(np.mean(X**2, axis=0)))


def centred(X: np.ndarray) -> np.ndarray:
    """``X`` minus its column means; a constant column becomes exactly 0, not rounding noise."""
    Xc = X - X.mean(axis=0)
    return np.where(np.abs(Xc).max(axis=0) > _ROUNDING * np.abs(X).max(axis=0), Xc, 0.0)


def standardiser(X: np.ndarray) -> np.ndarray:
    """A square ``T`` such that ``X @ T`` spans the same space, without columns that hide the others.

    Large columns get a root mean square of 1; smaller ones keep theirs. If
    a column is constant, the others are centred first. Least squares on
    ``X @ T`` is accurate where on ``X`` rounding hides an ordinary column
    behind a balance of 1e8, or the spread of a date behind its size. With
    ``b`` the coefficients there and ``V`` their covariance, ``T @ b`` and
    ``T @ V @ T.T`` are those of ``X``.
    """
    T = np.eye(X.shape[1])
    size = np.abs(X).max(axis=0)
    constant = np.flatnonzero((size > 0) & (np.ptp(X, axis=0) <= _ROUNDING * size))
    if len(constant):
        c, mean = constant[0], X.mean(axis=0)
        T[c] = -mean / mean[c]
        T[c, c] = 1.0
    Xc = X @ T
    noise = np.abs(Xc).max(axis=0) <= _ROUNDING * size
    return T * np.where(noise, 0.0, column_scale(Xc))


def _axes(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Singular values and right singular vectors of a standardised design."""
    return np.linalg.svd(np.linalg.qr(X, mode="r"))[1:]


def gram_inverse(X: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of ``X.T @ X`` that does not depend on large units."""
    T = standardiser(X)
    s, V = _axes(X @ T)
    keep = s > _COLLINEAR * s.max(initial=0.0)
    A = T @ V[keep].T / s[keep]
    return A @ A.T


def is_collinear(X: np.ndarray) -> bool:
    """Whether a column is a combination of the others, by the cutoff of :func:`gram_inverse`."""
    s, _ = _axes(X @ standardiser(X))
    return bool(s[-1] <= _COLLINEAR * s[0])


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coefficients of ``y`` on ``X``, accurate next to columns with large units."""
    T = standardiser(X)
    return T @ np.linalg.lstsq(X @ T, y, rcond=None)[0]


class LinearRegression(linear_model.LinearRegression):
    """scikit-learn's least squares, made independent of large units.

    Recent versions drop directions below 1e-6 of the largest (``tol``), so
    next to a balance in the millions they would ignore every ordinary column.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LinearRegression:
        X = np.asarray(X, dtype=float)
        scale = column_scale(X - X.mean(axis=0))
        super().fit(X * scale, y, sample_weight)
        self.coef_ = self.coef_ * scale
        return self
