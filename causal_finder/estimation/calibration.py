# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Is a CATE model right on held-out data? Best linear predictor and sorted group effects.

On held-out units, doubly robust pseudo-outcomes ``phi`` (cross-fitted within
those units) have conditional mean ``tau(X)``. Regressing them on the model's
scores ``S`` (Semenova and Chernozhukov, 2021; Chernozhukov et al., 2018,
"generic ML" inference):

- best linear predictor ``phi ~ b1 + b2 (S - mean S)``: ``b1`` is the ATE;
  ``b2 = 1`` when the scores are calibrated, ``b2 > 0`` when they capture real
  heterogeneity, ``b2 = 0`` when they capture none;
- sorted group average treatment effects (GATES): the mean of ``phi`` in each
  quantile group of ``S``. A useful model gives increasing group effects.

This lives in ``estimation`` rather than ``validate`` because it needs the
cross-fitted nuisance models (``validate`` imports only ``core``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.data import CausalData
from ..core.design import centred, gram_inverse
from ..core.graph import Graph
from ..core.random import check_random_state
from ..core.result import Check, Result, check_no_leakage
from ._common import prepare
from .ate import aipw_score, crossfit_arms, model_matrix


@dataclass(frozen=True)
class CalibrationReport:
    """BLP coefficients, group effects and their checks."""

    blp: pd.DataFrame  # rows ate, heterogeneity; columns coef, se, ci_low, ci_high
    gates: pd.DataFrame  # one row per group: mean score, effect, se, n
    checks: tuple[Check, ...]
    in_sample: bool

    def summary(self) -> str:
        lines = [f"[{c.status.value}] {c.name}: {c.message}" for c in self.checks]
        return "\n".join(lines)


def cate_calibration(
    result: Result,
    data: CausalData,
    arm: Any = None,
    n_groups: int = 5,
    graph: Graph | None = None,
    covariates=None,
    outcome_model: Any = "boosting",
    propensity_model: Any = "linear",
    n_folds: int = 5,
    clip: float = 0.01,
    random_state: int | None = None,
    allow_in_sample: bool = False,
) -> CalibrationReport:
    """Check a CATE or uplift result's scores against doubly robust pseudo-outcomes on held-out ``data``.

    ``arm`` picks the column of an uplift result (default: its first arm).
    The pseudo-outcomes adjust for the set chosen from ``graph`` (when given),
    else ``covariates``, else the data's covariates, as in the estimators.
    Raises ``LeakageError`` on rows the result was fitted on, unless
    ``allow_in_sample=True``.
    """
    in_sample = check_no_leakage(result.provenance, data.index, allow_in_sample)
    query = result.query
    pred = result.predict(data)
    if isinstance(pred, pd.DataFrame):
        arm = arm if arm is not None else pred.columns[0]
        scores = pred[arm].to_numpy(dtype=float)
        control = query.control
    else:
        scores = pred.to_numpy(dtype=float)
        arm, control = query.arm, query.reference
    prep = prepare(data, graph, covariates)
    a, b = prep.arm_code(arm), prep.arm_code(control)
    seed = int(check_random_state(random_state).integers(2**31 - 1))
    rep = crossfit_arms(data, prep, model_matrix(prep), n_folds, seed, outcome_model, propensity_model)
    e = np.clip(rep["e"], clip, 1 - clip)
    mu = rep["mu"]
    ate, psi = aipw_score(prep.y, prep.t == a, prep.t == b, mu[:, a], mu[:, b], e[:, a], e[:, b], "all")
    phi = psi + ate  # the doubly robust pseudo-outcome of each unit

    # best linear predictor with heteroskedasticity-robust errors
    sc = centred(scores)
    Z = np.column_stack([np.ones(len(sc)), sc])
    bread = gram_inverse(Z)
    beta = bread @ Z.T @ phi
    r = phi - Z @ beta
    cov = bread @ (Z.T * r**2) @ Z @ bread
    se = np.sqrt(np.diag(cov))
    z = stats.norm.ppf(0.975)
    blp = pd.DataFrame(
        {"coef": beta, "se": se, "ci_low": beta - z * se, "ci_high": beta + z * se},
        index=["ate", "heterogeneity"],
    )

    # sorted group effects
    edges = np.quantile(scores, np.linspace(0, 1, n_groups + 1))
    group = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, n_groups - 1)
    rows = []
    for g in range(n_groups):
        m = group == g
        if m.sum() < 2:
            continue
        rows.append(
            {
                "group": g + 1,
                "mean_score": float(scores[m].mean()),
                "effect": float(phi[m].mean()),
                "se": float(phi[m].std(ddof=1) / np.sqrt(m.sum())),
                "n": int(m.sum()),
            }
        )
    gates = pd.DataFrame(rows).set_index("group")

    b2, b2_se = beta[1], se[1]
    p_het = float(2 * stats.norm.sf(abs(b2 / b2_se))) if b2_se > 0 else float("nan")
    detected = b2 > 0 and p_het < 0.05
    calibrated = blp.loc["heterogeneity", "ci_low"] <= 1 <= blp.loc["heterogeneity", "ci_high"]
    checks = (
        Check(
            "heterogeneity_detected",
            "pass" if detected else "warn",
            {"b2": float(b2), "se": float(b2_se), "p_value": p_het},
            threshold=0.05,
            message=(
                f"the scores track real differences in effect (slope {b2:.2f}, p = {p_het:.3g})"
                if detected
                else f"no evidence that the scores track differences in effect (slope {b2:.2f}, p = {p_het:.3g})"
            ),
        ),
        Check(
            "calibration",
            "pass" if calibrated else "warn",
            {
                "b2": float(b2),
                "ci": [float(blp.loc["heterogeneity", "ci_low"]), float(blp.loc["heterogeneity", "ci_high"])],
            },
            threshold=1.0,
            message=(
                "the slope's 95% interval contains 1: score differences match effect differences in size"
                if calibrated
                else f"the slope's 95% interval excludes 1 (slope {b2:.2f}): scores are "
                + ("too spread out" if b2 < 1 else "too compressed")
            ),
        ),
    )
    return CalibrationReport(blp, gates, checks, bool(in_sample))
