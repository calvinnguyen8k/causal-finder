#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (causalsim/uplift/__init__.py: _cumulative, _compute_qini, _compute_auuc).
# Modified for causal-finder: functions of scores rather than methods of a model, several arms,
# refusal to score rows a model was fitted on, curves as frames, uplift at k, and CATE accuracy metrics.
"""Uplift and CATE metrics: Qini and uplift curves, Qini coefficient, AUUC, uplift at k, PEHE.

The ranking metrics compare treated and control outcomes among the units a
model ranks first, so they need the observed treatment and outcome of units
the model did not see in fitting: given a result, they refuse its training
rows (``LeakageError``) unless ``allow_in_sample=True``.

With observational data, the treated-minus-control difference inside a
segment is confounded; these curves are causal only when treatment was
randomised (or with known propensities, which later versions will weight by).
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.result import Result, check_no_leakage


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def uplift_curves(scores: Any, treated: Any, outcome: Any) -> pd.DataFrame:
    """Cumulative counts and curves, taking units in order of decreasing score.

    Row ``k`` (1-based) describes the top ``k`` units: treated and control
    counts ``n_t``, ``n_c``; outcome sums ``y_t``, ``y_c``; ``lift``
    (treated mean minus control mean); ``gain`` (``lift * k``, CausalML's
    cumulative gain); ``qini`` (``y_t - y_c * n_t / n_c``, Radcliffe's
    incremental outcomes). Ties are broken by the original order.
    """
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treated, dtype=bool)
    y = np.asarray(outcome, dtype=float)
    if not (len(s) == len(t) == len(y)):
        raise ValueError("scores, treated and outcome must have the same length")
    if np.isnan(s).any() or np.isnan(y).any():
        raise ValueError("scores and outcomes must not be missing")
    order = np.argsort(-s, kind="stable")
    tt, yy = t[order].astype(float), y[order]
    n_t, n_c = np.cumsum(tt), np.cumsum(1 - tt)
    y_t, y_c = np.cumsum(yy * tt), np.cumsum(yy * (1 - tt))
    k = np.arange(1, len(s) + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where((n_t > 0) & (n_c > 0), y_t / np.maximum(n_t, 1) - y_c / np.maximum(n_c, 1), np.nan)
        qini = np.where(n_c > 0, y_t - y_c * n_t / np.maximum(n_c, 1), np.nan)
    return pd.DataFrame(
        {"n_t": n_t, "n_c": n_c, "y_t": y_t, "y_c": y_c, "lift": lift, "gain": lift * k, "qini": qini},
        index=pd.RangeIndex(1, len(s) + 1, name="k"),
    )


def qini_coefficient(scores: Any, treated: Any, outcome: Any) -> float:
    """Area between the Qini curve and random targeting, per treated unit (Radcliffe, 2007).

    The area is taken over the fraction of units targeted and divided by the
    number of treated units, so it is in units of the outcome rate. Random
    scores give about 0; a perfect ranking of a population where half the
    units have uplift ``u`` and half none gives about ``u / 8``.
    """
    c = uplift_curves(scores, treated, outcome)
    n = len(c)
    if n == 0 or c["n_t"].iloc[-1] == 0 or c["n_c"].iloc[-1] == 0:
        return 0.0
    q = np.where(c["n_c"] > 0, c["qini"], c["y_t"]).astype(float)
    frac = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    q = np.concatenate([[0.0], q])
    return _trapezoid(q - frac * q[-1], frac) / float(c["n_t"].iloc[-1])


def auuc(scores: Any, treated: Any, outcome: Any) -> float:
    """Area under the uplift-gain curve, ``phi * lift(top phi)`` over the fraction ``phi`` targeted.

    Random targeting gives about ``ATE / 2`` (see :func:`auuc_random`).
    """
    c = uplift_curves(scores, treated, outcome)
    n = len(c)
    if n == 0:
        return 0.0
    frac = np.arange(1, n + 1) / n
    gain = np.concatenate([[0.0], np.nan_to_num(c["lift"].to_numpy(), nan=0.0) * frac])
    return _trapezoid(gain, np.concatenate([[0.0], frac]))


def auuc_random(treated: Any, outcome: Any) -> float:
    """AUUC of random targeting: half the observed difference in means."""
    t = np.asarray(treated, dtype=bool)
    y = np.asarray(outcome, dtype=float)
    return float((y[t].mean() - y[~t].mean()) / 2)


def uplift_at_k(scores: Any, treated: Any, outcome: Any, k: float = 0.1) -> dict[str, float]:
    """Treated minus control mean among the top ``k`` share of units, with a Welch standard error."""
    if not 0 < k <= 1:
        raise ValueError("k is a share in (0, 1]")
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treated, dtype=bool)
    y = np.asarray(outcome, dtype=float)
    top = np.argsort(-s, kind="stable")[: max(1, int(round(k * len(s))))]
    yt, yc = y[top][t[top]], y[top][~t[top]]
    if len(yt) < 2 or len(yc) < 2:
        return {"uplift": float("nan"), "se": float("nan"), "n": len(top)}
    se = float(np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)))
    return {"uplift": float(yt.mean() - yc.mean()), "se": se, "n": len(top)}


def uplift_report(
    result: Result,
    data,
    arms: Any = None,
    control: Hashable | None = None,
    k: float = 0.1,
    allow_in_sample: bool = False,
    higher_is_better: bool = True,
) -> pd.DataFrame:
    """Qini coefficient, AUUC (and its random-targeting value) and uplift at ``k`` for each arm.

    ``result`` is a CATE or uplift result from a learner; it predicts on
    ``data`` (a ``CausalData`` with treatment and outcome roles). For each arm,
    the units in that arm or the control are ranked by the arm's predicted
    effect. Raises ``LeakageError`` if ``data`` shares rows with the rows the
    result was fitted on, unless ``allow_in_sample=True`` (then the report is
    labelled in-sample and is optimistic).

    For an outcome where lower is better (churn), pass
    ``higher_is_better=False``: units are then ranked by the largest predicted
    reduction, and the metrics count reductions as gains.
    """
    in_sample = check_no_leakage(result.provenance, data.index, allow_in_sample)
    query = result.query
    control = control if control is not None else getattr(query, "control", None)
    if control is None:
        control = query.reference
    pred = result.predict(data)
    if isinstance(pred, pd.Series):
        pred = pred.to_frame(query.arm)
    use = list(pred.columns) if arms is None else list(arms)
    frame = data.frame
    t_col, y_col = data.treatment, data.outcome
    if t_col is None or y_col is None:
        raise ValueError("the data needs treatment and outcome roles")
    rows = []
    for arm in use:
        mask = frame[t_col].isin([arm, control]).to_numpy()
        sign = 1.0 if higher_is_better else -1.0
        s = sign * pred[arm].to_numpy(dtype=float)[mask]
        tr = frame[t_col].to_numpy()[mask] == arm
        y = sign * frame[y_col].to_numpy(dtype=float)[mask]
        at_k = uplift_at_k(s, tr, y, k)
        rows.append(
            {
                "arm": arm,
                "n": int(mask.sum()),
                "qini": qini_coefficient(s, tr, y),
                "auuc": auuc(s, tr, y),
                "auuc_random": auuc_random(tr, y),
                f"uplift_top_{k:g}": at_k["uplift"],
                f"uplift_top_{k:g}_se": at_k["se"],
                "in_sample": in_sample,
            }
        )
    return pd.DataFrame(rows).set_index("arm")


# --------------------------------------------------------------------------- CATE accuracy against truth
def pehe(estimate: Any, truth: Any) -> float:
    """Precision in estimating heterogeneous effects: root mean squared error of unit-level effects."""
    e, t = np.asarray(estimate, dtype=float), np.asarray(truth, dtype=float)
    return float(np.sqrt(np.mean((e - t) ** 2)))


def rank_correlation(estimate: Any, truth: Any) -> float:
    """Spearman correlation between estimated and true unit-level effects."""
    return float(stats.spearmanr(np.asarray(estimate, float), np.asarray(truth, float)).statistic)


def policy_value(recommended: Any, potential_outcomes: pd.DataFrame) -> float:
    """True mean outcome if every unit got its recommended arm (simulation only: needs potential outcomes)."""
    rec = pd.Series(np.asarray(recommended), index=potential_outcomes.index)
    cols = {c: i for i, c in enumerate(potential_outcomes.columns)}
    missing = set(rec.unique()) - set(cols)
    if missing:
        raise ValueError(f"recommended arms {sorted(map(str, missing))} have no potential outcomes")
    idx = rec.map(cols).to_numpy()
    return float(potential_outcomes.to_numpy()[np.arange(len(rec)), idx].mean())
