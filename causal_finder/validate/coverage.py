# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Monte Carlo coverage studies: do the intervals cover the truth as often as they claim?

``coverage_study`` simulates fresh data ``n_reps`` times from a world with
known truth, fits an estimator to each, and records the estimate, its
standard error, its interval and whether the interval covers the truth. A
95% interval should cover in about 95% of replicates; :func:`binomial_band`
gives the range consistent with that for ``n_reps`` replicates (for 500,
about 93% to 97%).
"""

from __future__ import annotations

import dataclasses
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.query import Query


def binomial_band(n_reps: int, level: float = 0.95, confidence: float = 0.99) -> tuple[float, float]:
    """Coverage rates consistent with nominal ``level`` over ``n_reps`` replicates.

    The central ``confidence`` range of ``Binomial(n_reps, level) / n_reps``.
    """
    a = (1 - confidence) / 2
    lo = stats.binom.ppf(a, n_reps, level) / n_reps
    hi = stats.binom.ppf(1 - a, n_reps, level) / n_reps
    return float(lo), float(hi)


@dataclass
class CoverageStudy:
    """The replicates of a coverage study and their summary."""

    frame: pd.DataFrame
    level: float
    query: Query
    truth_scope: str

    @property
    def ok(self) -> pd.DataFrame:
        return self.frame[self.frame["error"].isna()]

    @property
    def n_failed(self) -> int:
        return int(self.frame["error"].notna().sum())

    @property
    def coverage(self) -> float:
        return float(self.ok["covered"].mean())

    @property
    def bias(self) -> float:
        ok = self.ok
        return float((ok["estimate"] - ok["truth"]).mean())

    @property
    def rmse(self) -> float:
        ok = self.ok
        return float(np.sqrt(((ok["estimate"] - ok["truth"]) ** 2).mean()))

    @property
    def se_ratio(self) -> float:
        """Mean reported standard error over the spread of the estimates (1 is calibrated)."""
        ok = self.ok
        return float(ok["se"].mean() / ok["estimate"].std(ddof=1))

    @property
    def band(self) -> tuple[float, float]:
        return binomial_band(len(self.ok), self.level)

    @property
    def within_band(self) -> bool:
        lo, hi = self.band
        return lo <= self.coverage <= hi

    def summary(self) -> dict[str, Any]:
        ok = self.ok
        lo, hi = self.band
        return {
            "n_reps": len(self.frame),
            "n_failed": self.n_failed,
            "coverage": self.coverage,
            "band": (lo, hi),
            "within_band": self.within_band,
            "bias": self.bias,
            "bias_se": float((ok["estimate"] - ok["truth"]).std(ddof=1) / np.sqrt(len(ok))),
            "rmse": self.rmse,
            "mean_se": float(ok["se"].mean()),
            "sd_estimate": float(ok["estimate"].std(ddof=1)),
            "se_ratio": self.se_ratio,
            "mean_width": float((ok["hi"] - ok["lo"]).mean()),
            "truth_scope": self.truth_scope,
        }


def _one(make_data, make_method, query, seed, level, truth_value, fit_kwargs):
    start = time.perf_counter()
    row: dict[str, Any] = {"seed": seed}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = make_data(seed)
            res = make_method().fit(ds.data, **fit_kwargs).estimate(query)
            lo, hi = res.ci(level)
            truth = truth_value if truth_value is not None else ds.truth.answer(query)
        row.update(
            estimate=float(res.estimate),
            se=float(res.uncertainty.se),
            lo=float(lo),
            hi=float(hi),
            truth=float(truth),
            covered=bool(lo <= truth <= hi),
            error=None,
        )
    except Exception as err:  # recorded, never silently dropped: the summary reports n_failed
        row.update(
            estimate=np.nan,
            se=np.nan,
            lo=np.nan,
            hi=np.nan,
            truth=np.nan,
            covered=np.nan,
            error=f"{type(err).__name__}: {err}",
        )
    row["seconds"] = time.perf_counter() - start
    return row


def coverage_study(
    make_data: Callable[[int], Any],
    make_method: Callable[[], Any],
    query: Query,
    n_reps: int = 500,
    seed: int = 0,
    level: float = 0.95,
    truth: str | float = "superpopulation",
    n_jobs: int = 1,
    fit_kwargs: dict | None = None,
) -> CoverageStudy:
    """Run ``n_reps`` replicates and summarise coverage.

    Parameters
    ----------
    make_data : callable
        ``make_data(seed)`` returns a fresh :class:`~causal_finder.simulate.SimulatedDataset`.
    make_method : callable
        ``make_method()`` returns a fresh, unfitted estimator.
    query : Query
        What to estimate.
    truth : "superpopulation", "sample" or a number
        Compare with the population value (computed once, by a large Monte
        Carlo draw), with each replicate's own sample value, or with a known
        analytic value. The influence-function intervals target the
        population value; against sample values they are conservative.
    n_jobs : int
        Parallel replicates (uses joblib, which ships with scikit-learn).
    """
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(n_reps)]
    truth_value = None
    scope = "analytic"
    if isinstance(truth, int | float) and not isinstance(truth, bool):
        truth_value = float(truth)
    elif truth not in ("superpopulation", "sample"):
        raise ValueError("truth is 'superpopulation', 'sample' or a number")
    else:
        scope = truth
    if truth == "superpopulation":
        q = dataclasses.replace(query, scope="superpopulation") if hasattr(query, "scope") else query
        truth_value = float(make_data(seeds[0]).truth.answer(q))
    kw = dict(fit_kwargs or {})
    if n_jobs == 1:
        rows = [_one(make_data, make_method, query, s, level, truth_value, kw) for s in seeds]
    else:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=n_jobs)(
            delayed(_one)(make_data, make_method, query, s, level, truth_value, kw) for s in seeds
        )
    return CoverageStudy(pd.DataFrame(rows), level, query, scope)
