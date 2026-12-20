# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""EconML's methods on the suite's tasks (reference library; ``reference`` extra)."""

from __future__ import annotations

import numpy as np
from econml.dml import CausalForestDML, LinearDML
from econml.dr import LinearDRLearner

from . import Method
from .common import ATE_TASKS, CATE_TASKS, UPLIFT_TASKS, ate_record, shared_classifier, shared_regressor, xty

LIB = "econml"


def _dml_kw(config, seed):
    if config == "shared":
        return {"model_y": shared_regressor(seed), "model_t": shared_classifier(seed), "cv": 5}
    return {}


def _dr_kw(config, seed):
    if config == "shared":
        return {"model_regression": shared_regressor(seed), "model_propensity": shared_classifier(seed), "cv": 5}
    return {}


def _linear_dml(config):
    def run(td, seed):
        X, t, y = xty(td)
        est = LinearDML(discrete_treatment=True, random_state=seed, **_dml_kw(config, seed)).fit(y, t, X=X)
        lo, hi = est.ate_interval(X, alpha=0.05)
        return ate_record(est.ate(X), lo, hi)

    return run


def _linear_dr_ate(config):
    def run(td, seed):
        X, t, y = xty(td)
        est = LinearDRLearner(random_state=seed, **_dr_kw(config, seed)).fit(y, t, X=X)
        lo, hi = est.ate_interval(X, T0=0, T1=1, alpha=0.05)
        return ate_record(est.ate(X, T0=0, T1=1), lo, hi)

    return run


def _linear_dr_cate(config):
    def run(td, seed):
        X, t, y = xty(td, td.train)
        Xt, _, _ = xty(td, td.test)
        est = LinearDRLearner(random_state=seed, **_dr_kw(config, seed)).fit(y, t, X=X)
        return {"cate": np.column_stack([est.effect(Xt, T0=0, T1=k) for k in range(1, len(td.arms))])}

    return run


def _forest_uplift(config):
    def run(td, seed):
        X, t, y = xty(td, td.train)
        Xt, _, _ = xty(td, td.test)
        est = CausalForestDML(discrete_treatment=True, random_state=seed, n_jobs=1, **_dml_kw(config, seed))
        est.fit(y, t, X=X)
        return {"uplift": np.asarray(est.effect(Xt)).ravel()}

    return run


CONFIGS = ("default", "shared")
METHODS = [
    *[Method(LIB, "LinearDML", c, ATE_TASKS, _linear_dml(c)) for c in CONFIGS],
    *[Method(LIB, "LinearDRLearner", c, ATE_TASKS, _linear_dr_ate(c)) for c in CONFIGS],
    *[Method(LIB, "LinearDRLearner", c, CATE_TASKS, _linear_dr_cate(c)) for c in CONFIGS],
    *[Method(LIB, "CausalForestDML", c, UPLIFT_TASKS, _forest_uplift(c)) for c in CONFIGS],
]
