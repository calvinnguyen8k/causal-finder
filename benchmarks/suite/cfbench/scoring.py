# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Scores of one method's record on one seed of one task, against the task's truth.

Every score is computed on what the method returned and the truth only; CATE
and uplift scores use the held-out rows. A record that is missing a number
the score needs gives NaN, and the runner counts it as a failure.
"""

from __future__ import annotations

import math

import numpy as np

from causal_finder.evaluate import graph_metrics
from causal_finder.evaluate.uplift_metrics import auuc, pehe, qini_coefficient, rank_correlation, uplift_at_k

from .tasks import TaskData

CAMPAIGN_QUANTITIES = ("itt_rule", "itt_model", "cace_rule", "cace_model", "model_effect")


def _finite(*xs) -> bool:
    return all(x is not None and math.isfinite(float(x)) for x in xs)


def _interval_scores(est, lo, hi, truth, prefix=""):
    out = {f"{prefix}error": est - truth, f"{prefix}abs_error": abs(est - truth)}
    if _finite(lo, hi):
        out[f"{prefix}covered"] = float(lo <= truth <= hi)
        out[f"{prefix}width"] = hi - lo
    else:
        out[f"{prefix}covered"] = math.nan
        out[f"{prefix}width"] = math.nan
    return out


def score_ate(rec: dict, td: TaskData, target: str = "ate") -> dict:
    truth = td.truth[target]
    est = float(rec["estimate"])
    if not _finite(est):
        raise ValueError("the estimate is not a finite number")
    out = _interval_scores(est, rec.get("ci_low"), rec.get("ci_high"), truth)
    if "sens_low" in rec:
        out["sens_covers_truth"] = float(rec["sens_low"] <= truth <= rec["sens_high"])
    return out


def score_ato(rec: dict, td: TaskData) -> dict:
    """As :func:`score_ate`, against the overlap-weighted effect."""
    return score_ate(rec, td, "ato")


def score_att(rec: dict, td: TaskData) -> dict:
    """As :func:`score_ate`, against the effect on the treated. On the real-data track the truth can be an
    experiment's estimate with its own standard error ``att_se``: ``error_in_se`` is the error in those units
    (NaN when the truth is exact)."""
    out = score_ate(rec, td, "att")
    se = td.truth.get("att_se", 0.0)
    out["error_in_se"] = out["error"] / se if se > 0 else math.nan
    return out


def score_cate(rec: dict, td: TaskData) -> dict:
    """PEHE (root mean squared error of each offer's CATE, averaged over offers), rank correlation, and the
    true value and regret of the policy "give each customer the arm with the highest estimated effect,
    or nothing if none is positive"."""
    rows = td.truth["rows"].iloc[td.test].reset_index(drop=True)
    arms = td.arms[1:]
    true = rows[[f"cate_{a}" for a in arms]].to_numpy(float)
    est = np.asarray(rec["cate"], dtype=float)
    if est.shape != true.shape:
        raise ValueError(f"cate has shape {est.shape}, expected {true.shape}")
    if not np.isfinite(est).all():
        raise ValueError("cate has missing or infinite values")
    per_arm = [pehe(est[:, k], true[:, k]) for k in range(true.shape[1])]
    rho = [rank_correlation(est[:, k], true[:, k]) for k in range(true.shape[1])]
    base = rows["p_none"].to_numpy(float)
    true0 = np.column_stack([np.zeros(len(rows)), true])  # effect of "none" versus none is 0
    est0 = np.column_stack([np.zeros(len(rows)), est])
    chosen = est0.argmax(axis=1)
    value = float((base + true0[np.arange(len(rows)), chosen]).mean())
    oracle = float((base + true0.max(axis=1)).mean())
    out = {"pehe": float(np.mean(per_arm)), "spearman": float(np.mean(rho))}
    out.update({f"pehe_{a}": p for a, p in zip(arms, per_arm, strict=True)})
    out.update(policy_value=value, regret=oracle - value, oracle_value=oracle)
    return out


def _gain_area(order_values: np.ndarray) -> float:
    """Area under the cumulative true-uplift curve over the share targeted (trapezoid, per unit)."""
    n = len(order_values)
    cum = np.concatenate([[0.0], np.cumsum(order_values)]) / n
    frac = np.arange(n + 1) / n
    return float(np.sum((cum[1:] + cum[:-1]) * np.diff(frac)) / 2)


def score_uplift(rec: dict, td: TaskData) -> dict:
    """Ranking quality against the true uplift on held-out rows.

    ``qini_true``: area between the cumulative true-uplift curve (customers in order of decreasing
    score) and random targeting, divided by the same area for the ranking by the true uplift: 1 is a
    perfect ranking, 0 is random. ``auuc_true``: the unnormalised area. ``uplift_top10``/``top30``:
    mean true uplift among the top 10% and 30% by score. ``spearman``: rank correlation with the true
    uplift. ``qini_observed``: Qini coefficient from the observed outcomes (what a user can compute).
    """
    true = td.truth["rows"]["uplift"].to_numpy(float)[td.test]
    s = np.asarray(rec["uplift"], dtype=float).ravel()
    if s.shape != true.shape:
        raise ValueError(f"uplift has shape {s.shape}, expected {true.shape}")
    if not np.isfinite(s).all():
        raise ValueError("uplift has missing or infinite values")
    order = np.argsort(-s, kind="stable")
    area = _gain_area(true[order])
    rand = float(true.mean()) / 2
    best = _gain_area(np.sort(true)[::-1])
    n = len(true)
    test = td.frame.iloc[td.test]
    return {
        "qini_true": (area - rand) / (best - rand),
        "auuc_true": area,
        "uplift_top10": float(true[order[: max(1, round(0.1 * n))]].mean()),
        "uplift_top30": float(true[order[: max(1, round(0.3 * n))]].mean()),
        "spearman": rank_correlation(s, true),
        "qini_observed": qini_coefficient(s, test["t"].to_numpy(), test["y"].to_numpy()),
    }


def _test_scores(rec: dict, td: TaskData, key: str) -> np.ndarray:
    s = np.asarray(rec[key], dtype=float)
    n = len(td.test)
    if s.shape[0] != n:
        raise ValueError(f"{key} has {s.shape[0]} rows, expected {n}")
    if not np.isfinite(s).all():
        raise ValueError(f"{key} has missing or infinite values")
    return s


def score_uplift_observed(rec: dict, td: TaskData) -> dict:
    """Ranking quality from observed outcomes on held-out rows of a randomised experiment (no per-row truth):
    Qini coefficient, AUUC, and the observed uplift (treated minus control mean) among the top 10% and 30%."""
    s = _test_scores(rec, td, "uplift").ravel()
    test = td.frame.iloc[td.test]
    t, y = test["t"].to_numpy(), test["y"].to_numpy(float)
    return {
        "qini_observed": qini_coefficient(s, t, y),
        "auuc_observed": auuc(s, t, y),
        "uplift_top10": uplift_at_k(s, t, y, 0.1)["uplift"],
        "uplift_top30": uplift_at_k(s, t, y, 0.3)["uplift"],
    }


def score_nbo(rec: dict, td: TaskData) -> dict:
    """Value of the policy "the arm with the highest estimated effect, or none if no effect is positive" on
    held-out rows of a randomised experiment, by inverse probability weighting with the known assignment
    probability: ``mean(1{T = policy} Y) / p``. ``gain`` is the value minus that of the best single arm for
    everyone (its observed mean on the same rows); ``share_<arm>``: how often the policy picks each arm."""
    est = _test_scores(rec, td, "cate")
    k = len(td.arms) - 1
    if est.ndim != 2 or est.shape[1] != k:
        raise ValueError(f"cate has shape {est.shape}, expected ({len(td.test)}, {k})")
    test = td.frame.iloc[td.test]
    t, y = test["t"].to_numpy(int), test["y"].to_numpy(float)
    p = td.truth["assignment_probability"]
    chosen = np.column_stack([np.zeros(len(est)), est]).argmax(axis=1)
    value = float(np.mean((t == chosen) * y) / p)
    best = max(float(y[t == a].mean()) for a in range(len(td.arms)))
    out = {"policy_value": value, "gain": value - best, "best_single_arm": best}
    out.update({f"share_{a}": float(np.mean(chosen == i)) for i, a in enumerate(td.arms)})
    return out


def score_campaign(rec: dict, td: TaskData) -> dict:
    out = {}
    for q in CAMPAIGN_QUANTITIES:
        est = float(rec[f"est_{q}"])
        if not _finite(est):
            raise ValueError(f"the estimate of {q} is not a finite number")
        s = _interval_scores(est, rec.get(f"lo_{q}"), rec.get(f"hi_{q}"), td.truth[q])
        out.update({f"{k}_{q}": v for k, v in s.items()})
    return out


def score_discovery(rec: dict, td: TaskData) -> dict:
    m = graph_metrics(rec["graph"], td.graph)
    keep = ("shd", "adjacency_f1", "arrowhead_f1", "adjacency_precision", "adjacency_recall", "n_edges_estimated")
    out = {k: float(m[k]) for k in keep}
    alt = td.truth.get("graph_alt")  # a second reference graph (real-data track, Sachs)
    if alt is not None:
        m = graph_metrics(rec["graph"], alt)
        out.update({f"{k}_alt": float(m[k]) for k in ("shd", "adjacency_f1", "arrowhead_f1")})
    return out


SCORERS = {
    "ate": score_ate,
    "ato": score_ato,
    "att": score_att,
    "uplift_obs": score_uplift_observed,
    "nbo": score_nbo,
    "cate": score_cate,
    "uplift": score_uplift,
    "campaign": score_campaign,
    "discovery": score_discovery,
}


def score(rec: dict, td: TaskData) -> dict:
    return SCORERS[td.family](rec, td)
