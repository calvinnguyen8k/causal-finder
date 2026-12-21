# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Shared nuisance models and small helpers for the adapters."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from causal_finder.estimation.nuisance import BOOSTING

ATE_TASKS = ("ate-churn-confounded", "ate-weak-overlap", "ate-hidden-confounder")
ATO_TASKS = ("ato-weak-overlap",)
CATE_TASKS = ("cate-nbo-multiarm",)
UPLIFT_TASKS = ("uplift-random-campaign",)
CAMPAIGN_TASKS = ("campaign-2x2-contaminated",)
DISCOVERY_GAUSSIAN = ("discovery-linear-gaussian",)
DISCOVERY_NONGAUSSIAN = ("discovery-linear-nongaussian",)

Z95 = 1.959963984540054


def shared_regressor(seed: int) -> HistGradientBoostingRegressor:
    """The shared configuration's outcome model: causal-finder's "boosting" settings, fixed, stated."""
    return HistGradientBoostingRegressor(random_state=seed, **BOOSTING)


def shared_classifier(seed: int) -> HistGradientBoostingClassifier:
    """The shared configuration's propensity model."""
    return HistGradientBoostingClassifier(random_state=seed, **BOOSTING)


def oof_propensity(X: np.ndarray, t: np.ndarray, seed: int, clip: float = 0.01) -> np.ndarray:
    """Cross-fitted (5 folds) class probabilities from the shared classifier, clipped to [clip, 1 - clip]."""
    folds = KFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(shared_classifier(seed), X, t, cv=folds, method="predict_proba")
    return np.clip(p, clip, 1 - clip)


def overlap_average(effects: np.ndarray, e: np.ndarray) -> float:
    """``sum h tau / sum h`` with ``h = e (1 - e)``: a CATE model's overlap-weighted effect."""
    h = e * (1 - e)
    return float(np.sum(h * np.asarray(effects, float).ravel()) / np.sum(h))


def xty(td, rows=None):
    f = td.frame if rows is None else td.frame.iloc[rows]
    return f[td.covariates].to_numpy(float), f["t"].to_numpy(int), f["y"].to_numpy(float)


def ate_record(est, lo=None, hi=None) -> dict:
    est = float(np.asarray(est).ravel()[0])
    lo = float(np.asarray(lo).ravel()[0]) if lo is not None else float("nan")
    hi = float(np.asarray(hi).ravel()[0]) if hi is not None else float("nan")
    return {"estimate": est, "ci_low": lo, "ci_high": hi}
