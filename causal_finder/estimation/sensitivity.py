# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Sensitivity to a hidden confounder for the cross-fitted estimators (AIPW, DML).

The estimators supply their score elements; the bounds themselves are in
:mod:`causal_finder.validate.sensitivity`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.base import clone

from ..core.data import CausalData
from ..core.query import Query
from ..core.result import Check
from ..validate.sensitivity import ScoreElements, Sensitivity, benchmark_strength, omitted_variable_bounds


class SensitivityMixin:
    """Adds ``sensitivity`` to an estimator that implements ``_score_elements(query)``."""

    def _score_elements(self, query: Query) -> tuple[list[ScoreElements], float, float, Query]:  # pragma: no cover
        """(elements per repetition, outcome variance, scale of the reported contrast, checked query)."""
        raise NotImplementedError

    def sensitivity(
        self,
        query: Query | None = None,
        cf_y: Any = 0.03,
        cf_d: Any = 0.03,
        rho: Any = 1.0,
        level: float = 0.95,
        null: float = 0.0,
        benchmarks: Iterable[Any] | None = None,
        data: CausalData | None = None,
    ) -> Sensitivity:
        """Bounds on the estimate under a hidden confounder of a given strength (Chernozhukov et al., 2022).

        ``cf_y`` is the share of the outcome's residual variance the confounder
        would explain, ``cf_d`` how much it would change the Riesz representer
        (roughly the share of residual treatment variation it explains), and
        ``rho`` the correlation between the two gaps (1 is the worst case).
        Sequences give several scenarios.

        ``benchmarks`` (covariate names, or tuples of names) add a scenario for
        a confounder as strong as each benchmark: the estimator is refitted on
        ``data`` (the data it was fitted on) without it, and the strengths are
        read off the change, as in DoubleML's ``sensitivity_benchmark``.
        """
        self._check_fitted()
        query = query if query is not None else self._default_query()
        elements, var_y, scale, query = self._score_elements(query)
        cys, cds, rhos = (list(np.atleast_1d(np.asarray(v, float))) for v in np.broadcast_arrays(cf_y, cf_d, rho))
        labels = [f"cf_y={a:g}, cf_d={b:g}, rho={c:g}" for a, b, c in zip(cys, cds, rhos, strict=True)]
        bench_rows: list[str] = []
        bench_stats: dict[str, dict[str, float]] = {}
        if benchmarks is not None:
            if data is None:
                raise ValueError("benchmarks refit the estimator; pass the data it was fitted on as data=")
            adj = list(self.prep_.adjustment)
            for bench in benchmarks:
                members = bench if isinstance(bench, tuple) else (bench,)
                missing = [m for m in members if m not in adj]
                if missing:
                    raise KeyError(f"benchmark {missing} is not in the adjustment set {adj}")
                short = clone(self).set_params(covariates=[c for c in adj if c not in members]).fit(data)
                short_el, _, _, _ = short._score_elements(query)
                st = benchmark_strength(elements, short_el, var_y)
                name = "+".join(map(str, members))
                bench_stats[name] = st
                cys.append(st["cf_y"])
                cds.append(min(st["cf_d"], 0.999))
                rhos.append(st["rho"])
                labels.append(f"as strong as {name}")
                bench_rows.append(labels[-1])
        res = omitted_variable_bounds(elements, cys, cds, rhos, level=level, null=null, labels=labels, scale=scale)
        checks = list(res.checks)
        if bench_rows:
            sc = res.scenarios.loc[bench_rows]
            crosses = sc[(sc["ci_lower"] <= null) & (sc["ci_upper"] >= null)]
            status = "warn" if len(crosses) else "pass"
            msg = (
                f"a hidden confounder {crosses.index[0]} could make the estimate compatible with {null:g}"
                if len(crosses)
                else f"the estimate stays away from {null:g} under confounders as strong as each benchmark"
            )
            checks.append(Check("benchmarked_confounding", status, bench_stats, message=msg))
        stats = dict(res.stats, benchmarks=bench_stats, query=repr(query))
        return Sensitivity(
            method=res.method,
            estimate=res.estimate,
            se=res.se,
            robustness_value=res.robustness_value,
            robustness_value_alpha=res.robustness_value_alpha,
            scenarios=res.scenarios,
            stats=stats,
            checks=tuple(checks),
        )
