# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""CausalML's methods on the suite's tasks (reference library; ``reference`` extra)."""

from __future__ import annotations

import numpy as np
from causalml.inference.meta import BaseDRRegressor, BaseXRegressor
from causalml.inference.tree import UpliftRandomForestClassifier

from . import Method
from .common import (
    ATE_TASKS,
    ATO_TASKS,
    ATT_TASKS,
    CATE_TASKS,
    UPLIFT_TASKS,
    ate_record,
    oof_propensity,
    overlap_average,
    shared_classifier,
    shared_regressor,
    xty,
)

LIB = "causalml"
NOTE_DEFAULT = "propensity estimated by CausalML itself (elastic-net logistic with calibration, in-sample)"
CLASSES = {"BaseXRegressor": BaseXRegressor, "BaseDRRegressor": BaseDRRegressor}


def _seed(cls, seed):
    """The DR learner draws its three cross-fitting folds at random; without a seed a rerun differs."""
    return {"seed": seed} if cls is BaseDRRegressor else {}


def _p(config, X, t, seed):
    """The shared propensity: cross-fitted, clipped; per treated arm, P(arm | arm or control)."""
    if config != "shared":
        return None
    prob = oof_propensity(X, t, seed)
    if prob.shape[1] == 2:
        return prob[:, 1]
    return {k: prob[:, k] / (prob[:, k] + prob[:, 0]) for k in range(1, prob.shape[1])}


def _ate(cls, config):
    def run(td, seed):
        X, t, y = xty(td)
        est = cls(learner=shared_regressor(seed), control_name=0)
        ate, lo, hi = est.estimate_ate(X, t, y, p=_p(config, X, t, seed), **_seed(cls, seed))
        return ate_record(ate, lo, hi)

    return run


def _ato(cls):
    """CATE on every row (in-sample, as CausalML's own estimate_ate), averaged with overlap weights from
    the shared cross-fitted propensity, which is also the propensity the learner uses."""

    def run(td, seed):
        X, t, y = xty(td)
        e = oof_propensity(X, t, seed)[:, 1]
        est = cls(learner=shared_regressor(seed), control_name=0)
        cate = est.fit_predict(X, t, y, p=e, **_seed(cls, seed))
        return ate_record(overlap_average(np.asarray(cate).ravel(), e))

    return run


def _att(cls, config):
    """CATE on every row (in-sample, as CausalML's own estimate_ate), averaged over the treated rows; no
    interval (CausalML's ATE intervals are for the average over all rows)."""

    def run(td, seed):
        X, t, y = xty(td)
        est = cls(learner=shared_regressor(seed), control_name=0)
        cate = np.asarray(est.fit_predict(X, t, y, p=_p(config, X, t, seed), **_seed(cls, seed))).ravel()
        return ate_record(cate[t == 1].mean())

    return run


ATT_NOTE = "in-sample CATE averaged over the treated rows; no interval"
ATO_NOTE = "CATE averaged with overlap weights from the shared cross-fitted propensity; no interval"


def _cate(cls, config):
    def run(td, seed):
        X, t, y = xty(td, td.train)
        Xt, _, _ = xty(td, td.test)
        est = cls(learner=shared_regressor(seed), control_name=0)
        est.fit(X, t, y, p=_p(config, X, t, seed), **_seed(cls, seed))
        kw = {}
        if config == "shared" and cls is BaseXRegressor:  # the X-learner weights by the propensity at prediction
            prob = np.clip(shared_classifier(seed).fit(X, t).predict_proba(Xt), 0.01, 0.99)
            kw["p"] = (
                prob[:, 1]
                if prob.shape[1] == 2
                else {k: prob[:, k] / (prob[:, k] + prob[:, 0]) for k in range(1, prob.shape[1])}
            )
        pred = np.asarray(est.predict(Xt, **kw))
        return {"cate": pred.reshape(len(Xt), -1)}

    return run


def _uplift_meta(cls, config):
    inner = _cate(cls, config)

    def run(td, seed):
        return {"uplift": inner(td, seed)["cate"][:, 0]}

    return run


def _uplift_forest(td, seed):
    X, t, y = xty(td, td.train)
    Xt, _, _ = xty(td, td.test)
    est = UpliftRandomForestClassifier(control_name="0", random_state=seed, n_jobs=1)
    est.fit(X, t.astype(str), y.astype(int))
    return {"uplift": np.asarray(est.predict(Xt)).reshape(len(Xt), -1)[:, 0]}


# "default": CausalML estimates the propensity itself; the outcome learner is the shared one in both
# configurations (CausalML has no default learner).
_NOTES = {"default": NOTE_DEFAULT, "shared": ""}
METHODS = [
    *[Method(LIB, n, c, ATE_TASKS, _ate(k, c), note=_NOTES[c]) for n, k in CLASSES.items() for c in _NOTES],
    *[Method(LIB, n, "shared", ATO_TASKS, _ato(k), note=ATO_NOTE) for n, k in CLASSES.items()],
    *[
        Method(LIB, n, c, ATT_TASKS, _att(k, c), note=ATT_NOTE + ("; " + _NOTES[c] if _NOTES[c] else ""))
        for n, k in CLASSES.items()
        for c in _NOTES
    ],
    *[Method(LIB, n, c, CATE_TASKS, _cate(k, c), note=_NOTES[c]) for n, k in CLASSES.items() for c in _NOTES],
    *[Method(LIB, n, c, UPLIFT_TASKS, _uplift_meta(k, c), note=_NOTES[c]) for n, k in CLASSES.items() for c in _NOTES],
    Method(LIB, "UpliftRandomForestClassifier", "default", UPLIFT_TASKS, _uplift_forest),
]
