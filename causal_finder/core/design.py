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


def column_scale(X: np.ndarray) -> np.ndarray:
    """Factors that bring large columns down to a root mean square of 1; smaller columns keep theirs."""
    return 1 / np.maximum(1.0, np.sqrt(np.mean(X**2, axis=0)))


def gram_inverse(X: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of ``X.T @ X`` that does not depend on large units.

    ``pinv`` treats directions below about 1e-15 of the largest as empty.
    Next to a balance of 1e8 (its square is 1e16) that is the constant, so
    the columns are scaled first.
    """
    scale = column_scale(X)
    Xs = X * scale
    return np.linalg.pinv(Xs.T @ Xs) * np.outer(scale, scale)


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
