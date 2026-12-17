# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Cross-fitting: out-of-fold predictions from nuisance models cloned per fold.

Every prediction a nuisance model makes for a row comes from a copy of the
model that never saw that row, so the estimators that use them are never
evaluated on their own training data (Section 8 of docs/design.md).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.base import clone, is_classifier

from .parallel import parallel_map

Folds = Sequence[tuple[np.ndarray, np.ndarray]]


def check_folds(folds: Folds, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validate that the test parts of ``folds`` partition ``range(n)`` and never meet their train parts."""
    out = []
    seen = np.zeros(n, dtype=int)
    for train, test in folds:
        train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
        if np.intersect1d(train, test).size:
            raise ValueError("a fold's training rows overlap its test rows")
        seen[test] += 1
        out.append((train, test))
    if (seen != 1).any():
        raise ValueError("the test parts of the folds must cover every row exactly once")
    return out


def predict_out_of_fold(
    model,
    X: np.ndarray,
    y: np.ndarray,
    folds: Folds,
    fit_mask: np.ndarray | None = None,
    proba: bool | None = None,
    classes: Sequence | None = None,
) -> tuple[np.ndarray, list]:
    """Out-of-fold predictions for every row.

    For each fold, a clone of ``model`` is fitted on the fold's training rows
    (restricted to ``fit_mask`` when given, for example the rows of one
    treatment arm) and predicts the fold's test rows.

    With ``proba`` (the default for classifiers) the result holds class
    probabilities with one column per entry of ``classes``; a class missing
    from a fold's training rows gets probability 0 there. For a binary 0/1
    target and ``classes=None`` the result is the probability of 1.

    Returns ``(predictions, fitted_models)``.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(y)
    if proba is None:
        proba = is_classifier(model)
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    squeeze = proba and classes is None
    if proba:
        cls = list(classes) if classes is not None else [0, 1]
        out = np.full((n, len(cls)), np.nan)
    else:
        out = np.full(n, np.nan)
    tasks = []
    for train, test in folds:
        rows = train[mask[train]]
        if rows.size == 0:
            raise ValueError("a fold has no training rows for this model; use fewer folds")
        tasks.append((rows, test))

    def fit_fold(task):
        rows, test = task
        yt = y[rows]
        if proba:
            present = np.unique(yt)
            if present.size == 1:  # one class only: predict it with certainty
                p = np.zeros((test.size, len(cls)))
                p[:, cls.index(present[0].item())] = 1.0
                return p, None
            m = clone(model).fit(X[rows], yt)
            p = m.predict_proba(X[test])
            full = np.zeros((test.size, len(cls)))
            for j, c in enumerate(m.classes_):
                full[:, cls.index(c.item() if hasattr(c, "item") else c)] = p[:, j]
            return full, m
        m = clone(model).fit(X[rows], yt)
        return m.predict(X[test]), m

    models = []
    for (_, test), (pred, m) in zip(tasks, parallel_map(fit_fold, tasks), strict=True):
        out[test] = pred
        models.append(m)
    if np.isnan(out).any():
        raise ValueError("some rows got no out-of-fold prediction; check the folds")
    return (out[:, 1] if squeeze else out), models
