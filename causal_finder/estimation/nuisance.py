# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Default nuisance models, chosen by variable kind.

A nuisance model is any scikit-learn compatible estimator. Two shortcuts
name the defaults:

- ``"boosting"``: histogram gradient boosting (a classifier for binary
  targets, a regressor otherwise). The default for outcome models, because
  it handles non-linearity and interactions with little tuning.
- ``"linear"``: least squares for numeric targets, unpenalised logistic
  regression (multinomial for several arms) on standardised inputs for
  binary and categorical targets. The default for propensity models: they
  are often close to logistic in practice, and a simple propensity model
  gives more stable weights.

The model used is recorded on every result (``result.provenance.params``
and the ``nuisance_fit`` diagnostic).
"""

from __future__ import annotations

import inspect
from typing import Any

from sklearn.base import clone, is_classifier, is_regressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..core.design import LinearRegression

SHORTCUTS = ("boosting", "linear")

#: Settings of the "boosting" shortcut. scikit-learn's defaults overfit low-signal outcomes such as
#: churn (out-of-fold predictions worse than a constant); smaller trees, a lower learning rate,
#: larger leaves and early stopping on a held-out 10% fixed that on the synthetic worlds.
BOOSTING = {
    "learning_rate": 0.05,
    "max_leaf_nodes": 8,
    "min_samples_leaf": 50,
    "max_iter": 500,
    "early_stopping": True,
}


def make_model(spec: Any, target: str, random_state: int | None = None):
    """A fresh model for a ``target`` of kind ``"binary"``, ``"categorical"`` or ``"continuous"``.

    ``spec`` is ``"boosting"``, ``"linear"`` or a scikit-learn estimator
    (cloned, never changed). A regressor may model a binary target (a linear
    probability model); a classifier cannot model a continuous one.
    """
    if target not in ("binary", "categorical", "continuous"):
        raise ValueError(f"unknown target kind {target!r}")
    discrete = target != "continuous"
    if isinstance(spec, str):
        if spec == "boosting":
            cls = HistGradientBoostingClassifier if discrete else HistGradientBoostingRegressor
            return cls(random_state=random_state, **BOOSTING)
        if spec == "linear":
            if discrete:
                return make_pipeline(StandardScaler(), _logistic_mle())
            return LinearRegression()
        raise ValueError(f"model shortcut must be one of {SHORTCUTS}, got {spec!r}")
    if not (hasattr(spec, "fit") and hasattr(spec, "predict")):
        raise TypeError(f"a nuisance model needs fit and predict; got {type(spec).__name__}")
    model = clone(spec)
    if target == "continuous" and is_classifier(model):
        raise ValueError(f"{type(spec).__name__} is a classifier but the target is continuous")
    if target == "categorical" and not is_classifier(model):
        raise ValueError(f"{type(spec).__name__} cannot give probabilities for a treatment with several arms")
    if not (is_classifier(model) or is_regressor(model)):
        raise TypeError(f"{type(spec).__name__} is neither a scikit-learn classifier nor a regressor")
    return model


def describe(model) -> str:
    """A short name for a model, for results and diagnostics."""
    steps = getattr(model, "steps", None)
    if steps:
        return " > ".join(type(s).__name__ for _, s in steps)
    return type(model).__name__


def _logistic_mle() -> LogisticRegression:
    """Logistic regression with so little penalty that the fit is the maximum likelihood estimate in practice.

    scikit-learn 1.10 replaced ``C`` (deprecated, removed in 1.14) with ``alpha = 1 / C``; both give the same fit.
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1e-8, max_iter=5_000)
    return LogisticRegression(C=1e8, max_iter=5_000)
