# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Scoring results against known truth.

Graph metrics, scalar-effect scoring, and uplift and CATE metrics; policy and
network metrics arrive with the methods that produce them.
"""

from __future__ import annotations

from typing import Any

from ..core.graph import Graph
from ..core.result import GraphResult, Result
from .graph_metrics import graph_metrics, shd
from .uplift_metrics import (
    auuc,
    auuc_random,
    pehe,
    policy_value,
    qini_coefficient,
    rank_correlation,
    uplift_at_k,
    uplift_curves,
    uplift_report,
)

__all__ = [
    "graph_metrics",
    "shd",
    "score_effect",
    "score",
    "uplift_curves",
    "qini_coefficient",
    "auuc",
    "auuc_random",
    "uplift_at_k",
    "uplift_report",
    "pehe",
    "rank_correlation",
    "policy_value",
]


def score_effect(estimate: float, truth: float, ci: tuple[float, float] | None = None) -> dict[str, Any]:
    """Error, absolute error and (with an interval) coverage and width."""
    out: dict[str, Any] = {
        "estimate": float(estimate),
        "truth": float(truth),
        "error": float(estimate - truth),
        "abs_error": abs(float(estimate - truth)),
    }
    if ci is not None:
        lo, hi = float(ci[0]), float(ci[1])
        out.update(covered=bool(lo <= truth <= hi), ci_width=hi - lo)
    return out


def score(result: Result, truth) -> dict[str, Any]:
    """Score a result against a ``Truth`` (from a SimulatedDataset)."""
    true_value = truth.answer(result.query)
    if isinstance(result, GraphResult) or isinstance(result.estimate, Graph):
        target = true_value
        represents = getattr(result, "represents", "graph")
        wants_class = represents == "cpdag" or (represents == "graph" and result.estimate.kind == "pdag")
        if wants_class and target.kind == "dag":
            target = target.to_cpdag()
        return graph_metrics(result.estimate, target)
    ci = result.ci() if result.uncertainty is not None else None
    return score_effect(result.estimate, true_value, ci)
