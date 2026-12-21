# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""DoWhy's estimators on the suite's tasks (reference library; ``reference`` extra)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import Method
from .common import ATE_TASKS, ATT_TASKS, CAMPAIGN_TASKS, Z95, ate_record

LIB = "dowhy"
logging.getLogger("dowhy").setLevel(logging.ERROR)


def _model(frame, treatment, outcome, common_causes=None, instruments=None):
    import dowhy

    return dowhy.CausalModel(
        data=frame,
        treatment=treatment,
        outcome=outcome,
        common_causes=common_causes,
        instruments=instruments,
    )


def _interval(est):
    try:
        ci = np.asarray(est.get_confidence_intervals(), dtype=float).ravel()
        return float(ci[0]), float(ci[-1])
    except Exception:  # noqa: BLE001 - an estimator without an interval reports none
        return float("nan"), float("nan")


def _backdoor(method, with_ci, target_units="ate"):
    def run(td, seed):
        np.random.seed(seed)  # noqa: NPY002 - DoWhy draws from the global RNG
        f = td.frame[[*td.covariates, "t", "y"]].assign(t=lambda d: d["t"].astype(bool))
        m = _model(f, "t", "y", common_causes=list(td.covariates))
        ident = m.identify_effect(proceed_when_unidentifiable=True)
        est = m.estimate_effect(ident, method_name=method, confidence_intervals=with_ci, target_units=target_units)
        lo, hi = _interval(est) if with_ci else (None, None)
        return ate_record(est.value, lo, hi)

    return run


def _campaign(td, seed):
    """ITT per arm (regression on assignment), CACE per arm (instrumental variable), model effect from the
    two ITTs (independent arms; standard errors from the reported intervals)."""
    np.random.seed(seed)  # noqa: NPY002 - DoWhy draws from the global RNG
    rec = {}
    se = {}
    for arm in ("rule", "model"):
        f = td.frame[td.frame["arm"] == arm]
        itt_frame = pd.DataFrame({"z": f["z"].astype(bool).to_numpy(), "y": f["y"].to_numpy()})
        m = _model(itt_frame, "z", "y", common_causes=[])
        est = m.estimate_effect(
            m.identify_effect(proceed_when_unidentifiable=True),
            method_name="backdoor.linear_regression",
            confidence_intervals=True,
        )
        lo, hi = _interval(est)
        rec.update({f"est_itt_{arm}": float(est.value), f"lo_itt_{arm}": lo, f"hi_itt_{arm}": hi})
        se[arm] = (hi - lo) / (2 * Z95)
        iv_frame = pd.DataFrame({"z": f["z"].to_numpy(), "t": f["t"].to_numpy(), "y": f["y"].to_numpy()})
        m = _model(iv_frame, "t", "y", instruments=["z"])
        est = m.estimate_effect(
            m.identify_effect(proceed_when_unidentifiable=True),
            method_name="iv.instrumental_variable",
            confidence_intervals=True,
        )
        lo, hi = _interval(est)
        rec.update({f"est_cace_{arm}": float(est.value), f"lo_cace_{arm}": lo, f"hi_cace_{arm}": hi})
    me = rec["est_itt_model"] - rec["est_itt_rule"]
    s = float(np.hypot(se["rule"], se["model"]))
    rec.update(est_model_effect=me, lo_model_effect=me - Z95 * s, hi_model_effect=me + Z95 * s)
    return rec


METHODS = [
    Method(
        LIB, "propensity_score_weighting", "default", ATE_TASKS, _backdoor("backdoor.propensity_score_weighting", False)
    ),
    Method(LIB, "linear_regression", "default", ATE_TASKS, _backdoor("backdoor.linear_regression", True)),
    Method(LIB, "linear_regression+iv", "default", CAMPAIGN_TASKS, _campaign),
    # the effect on the treated (real-data track, LaLonde)
    Method(
        LIB,
        "propensity_score_weighting",
        "default",
        ATT_TASKS,
        _backdoor("backdoor.propensity_score_weighting", False, "att"),
    ),
    Method(
        LIB,
        "propensity_score_matching",
        "default",
        ATT_TASKS,
        _backdoor("backdoor.propensity_score_matching", False, "att"),
    ),
    Method(LIB, "linear_regression", "default", ATT_TASKS, _backdoor("backdoor.linear_regression", True, "att")),
]
