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


#: Directions of a standardised design whose share of the largest is below this count as collinear.
_COLLINEAR = 1e-12


def column_scale(X: np.ndarray) -> np.ndarray:
    """Factors that bring large columns down to a root mean square of 1; smaller columns keep theirs."""
    return 1 / np.maximum(1.0, np.sqrt(np.mean(X**2, axis=0)))


def standardiser(X: np.ndarray) -> np.ndarray:
    """A square ``T`` such that ``X @ T`` spans the same space with columns of comparable size.

    The columns get a root mean square of 1. If one of them is constant, the
    others are centred first. Least squares on ``X @ T`` is accurate where on
    ``X`` rounding hides an ordinary column behind a balance of 1e8, or the
    spread of a date behind its size. With ``b`` the coefficients there and
    ``V`` their covariance, ``T @ b`` and ``T @ V @ T.T`` are those of ``X``.
    """
    T = np.eye(X.shape[1])
    size = np.abs(X).max(axis=0)
    constant = np.flatnonzero((size > 0) & (np.ptp(X, axis=0) <= 1e-9 * size))
    if len(constant):
        c, mean = constant[0], X.mean(axis=0)
        T[c] = -mean / mean[c]
        T[c, c] = 1.0
    rms = np.sqrt(np.mean((X @ T) ** 2, axis=0))
    return T / np.where(rms > 1e-12 * size, rms, np.inf)


def gram_inverse(X: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of ``X.T @ X`` that does not depend on the columns' units."""
    T = standardiser(X)
    Xs = X @ T
    return T @ np.linalg.pinv(Xs.T @ Xs, rcond=_COLLINEAR) @ T.T


def is_collinear(X: np.ndarray) -> bool:
    """Whether a column is a combination of the others, by the cutoff of :func:`gram_inverse`."""
    Xs = X @ standardiser(X)
    s = np.linalg.eigvalsh(Xs.T @ Xs)
    return bool(s[0] <= _COLLINEAR * s[-1])


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coefficients of ``y`` on ``X``, whatever the columns' units."""
    T = standardiser(X)
    return T @ np.linalg.lstsq(X @ T, y, rcond=None)[0]


class LinearRegression(linear_model.LinearRegression):
    """scikit-learn's least squares, made independent of the columns' units.

    Recent versions drop directions below 1e-6 of the largest (``tol``), so
    next to a balance in the millions they would ignore every ordinary column.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LinearRegression:
        X = np.asarray(X, dtype=float)
        sd = X.std(axis=0)
        scale = 1 / np.where(sd > 1e-12 * np.abs(X).max(axis=0), sd, 1.0)
        super().fit(X * scale, y, sample_weight)
        self.coef_ = self.coef_ * scale
        return self
