# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Refutation tests: change the data in ways whose effect on the estimate is known, refit, compare.

- :func:`placebo_treatment`: permute the treatment. The true effect becomes
  zero, so the estimates should centre on zero.
- :func:`placebo_outcome`: permute the outcome. Same expectation.
- :func:`random_common_cause`: add an independent random covariate to the
  adjustment set. The estimate should not move.
- :func:`data_subset`: refit on random subsets. The estimates should centre
  on the original.

Passing them does not show that the estimate is causal: none of them can
detect an unmeasured confounder (that is what :mod:`.sensitivity` is for).
They catch estimators that find effects where there are none, depend on
irrelevant inputs, or hinge on a few rows. Each works on any estimator with
``fit(data, graph=)`` and ``estimate(query)`` that returns an average effect,
by refitting a clone with the same settings.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone

from ..core.data import CausalData
from ..core.graph import Graph
from ..core.parallel import parallel_map
from ..core.random import check_random_state
from ..core.result import Check


@dataclass(frozen=True)
class Refutation:
    """Original estimate, the refitted estimates, and the verdict."""

    name: str
    original: float
    original_se: float | None
    estimates: np.ndarray
    expected: str  # "zero" or "unchanged"
    check: Check

    @property
    def mean(self) -> float:
        return float(np.nanmean(self.estimates))  # refits without an estimate are left out

    @property
    def sd(self) -> float:
        return float(np.nanstd(self.estimates, ddof=1)) if len(self.estimates) > 1 else 0.0

    def summary(self) -> str:
        return f"[{self.check.status.value}] {self.name}: {self.check.message}"


def _scalar(res) -> tuple[float, float | None]:
    est = np.asarray(res.estimate)
    if est.ndim != 0:
        raise TypeError("refuters check average effects; this result holds one estimate per unit")
    se = None
    if getattr(res, "uncertainty", None) is not None and res.uncertainty.se is not None:
        se = float(np.asarray(res.uncertainty.se))
    return float(est), se


def _fit_estimate(estimator, data: CausalData, graph: Graph | None, query, **params) -> tuple[Any, float, Any]:
    est = clone(estimator)
    if params:
        est.set_params(**params)
    est.fit(data, graph=graph)
    q = query if query is not None else est._default_query()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = est.estimate(q)
    return est, _scalar(res), q


def _original(estimator, data, graph, query):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted, (orig, se), q = _fit_estimate(estimator, data, graph, query)
    if not np.isfinite(orig):
        raise ValueError("there is no valid estimate to test; see the diagnostics of estimate()")
    return fitted, orig, se, q


def _check(name: str, est: np.ndarray, compare) -> Check:
    """``compare`` the refits that gave an estimate; warn if some did not."""
    valid = est[np.isfinite(est)]
    if len(valid) == len(est):
        return compare(name, est)
    message = f"{len(est) - len(valid)} of {len(est)} refits gave no estimate"
    if len(valid) < 2:
        return Check(name, "warn", {"n": len(valid)}, message=f"{message}: too few are left to compare")
    check = compare(name, valid)
    return Check(name, "warn", check.value, threshold=check.threshold, message=f"{message}; {check.message}")


def _zero_check(name: str, est: np.ndarray, orig: float, what: str) -> Check:
    n = len(est)
    mean, sd = float(np.mean(est)), float(np.std(est, ddof=1)) if n > 1 else 0.0
    tol = 3 * sd / np.sqrt(n) if sd > 0 else 1e-12
    k = int(np.sum(np.abs(est) >= abs(orig)))
    p = float((1 + k) / (n + 1))
    ok = abs(mean) <= tol
    msg = (
        f"with the {what} permuted the estimates average {mean:.3g} (sd {sd:.3g} over {n} refits), "
        + ("consistent with zero" if ok else "not zero: the estimator finds an effect where there is none")
        + f"; {k} of {n} are at least as large as the original {orig:.3g} (permutation p = {p:.2g})"
    )
    return Check(
        name,
        "pass" if ok else "warn",
        {"mean": mean, "sd": sd, "n": n, "p_value": p},
        threshold={"abs_mean": tol},
        message=msg,
    )


def _unchanged_check(name: str, est: np.ndarray, orig: float, se: float | None, what: str, subset: bool) -> Check:
    n = len(est)
    mean, sd = float(np.mean(est)), float(np.std(est, ddof=1)) if n > 1 else 0.0
    shift = mean - orig
    if subset:
        # subset estimates vary around the full-data estimate; their mean should not drift from it
        tol = 3 * sd / np.sqrt(n) if sd > 0 else 1e-12
    else:
        # an irrelevant covariate should move the estimate by much less than its standard error
        tol = 0.5 * se if se else 0.05 * max(abs(orig), 1e-12)
    ok = abs(shift) <= tol
    msg = f"{what}: the estimates average {mean:.4g} against {orig:.4g} (shift {shift:.3g}, sd {sd:.3g})" + (
        "" if ok else "; the estimate moves when it should not"
    )
    return Check(
        name,
        "pass" if ok else "warn",
        {"mean": mean, "shift": shift, "sd": sd, "n": n},
        threshold={"abs_shift": tol},
        message=msg,
    )


def placebo_treatment(
    estimator,
    data: CausalData,
    query=None,
    graph: Graph | None = None,
    n_sims: int = 20,
    random_state: int | None = None,
) -> Refutation:
    """Refit with the treatment permuted across units; the estimates should centre on zero."""
    _, orig, se, q = _original(estimator, data, graph, query)
    rng = check_random_state(random_state)
    t = data.frame[data.treatment].to_numpy()
    draws = [rng.permutation(t) for _ in range(n_sims)]
    est = np.array(
        parallel_map(lambda d: _fit_estimate(estimator, data.with_columns({data.treatment: d}), graph, q)[1][0], draws)
    )
    return Refutation(
        "placebo_treatment",
        orig,
        se,
        est,
        "zero",
        _check("placebo_treatment", est, lambda name, e: _zero_check(name, e, orig, "treatment")),
    )


def placebo_outcome(
    estimator,
    data: CausalData,
    query=None,
    graph: Graph | None = None,
    n_sims: int = 20,
    random_state: int | None = None,
) -> Refutation:
    """Refit with the outcome permuted across units; the estimates should centre on zero."""
    _, orig, se, q = _original(estimator, data, graph, query)
    rng = check_random_state(random_state)
    y = data.frame[data.outcome].to_numpy()
    draws = [rng.permutation(y) for _ in range(n_sims)]
    est = np.array(
        parallel_map(lambda d: _fit_estimate(estimator, data.with_columns({data.outcome: d}), graph, q)[1][0], draws)
    )
    check = _check("placebo_outcome", est, lambda name, e: _zero_check(name, e, orig, "outcome"))
    return Refutation("placebo_outcome", orig, se, est, "zero", check)


def random_common_cause(
    estimator,
    data: CausalData,
    query=None,
    graph: Graph | None = None,
    n_sims: int = 10,
    random_state: int | None = None,
) -> Refutation:
    """Refit with an independent standard normal covariate added to the adjustment set; the estimate should hold.

    The added column is not in the graph, so the refits use the original fit's
    adjustment set plus the new column, without the graph. The estimator must
    take a ``covariates`` parameter.
    """
    fitted, orig, se, q = _original(estimator, data, graph, query)
    if "covariates" not in estimator.get_params():
        raise TypeError(f"{type(estimator).__name__} has no covariates parameter")
    prep = getattr(fitted, "prep_", None)
    adj = list(prep.adjustment) if prep is not None else list(data.covariates)
    name = "_random_common_cause"
    while name in data.specs:
        name += "_"
    rng = check_random_state(random_state)
    draws = [rng.standard_normal(len(data)) for _ in range(n_sims)]

    def refit(d):
        noisy = data.with_columns({name: d}, covariates=[*data.covariates, name])
        return _fit_estimate(estimator, noisy, None, q, covariates=[*adj, name])[1][0]

    est = np.array(parallel_map(refit, draws))
    what = "with a random common cause added"
    check = _check("random_common_cause", est, lambda name, e: _unchanged_check(name, e, orig, se, what, subset=False))
    return Refutation("random_common_cause", orig, se, est, "unchanged", check)


def data_subset(
    estimator,
    data: CausalData,
    query=None,
    graph: Graph | None = None,
    fraction: float = 0.8,
    n_sims: int = 20,
    random_state: int | None = None,
) -> Refutation:
    """Refit on random subsets of ``fraction`` of the units; the estimates should centre on the original."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    _, orig, se, q = _original(estimator, data, graph, query)
    rng = check_random_state(random_state)
    n = len(data)
    k = int(round(fraction * n))
    draws = [np.sort(rng.choice(n, k, replace=False)) for _ in range(n_sims)]
    est = np.array(parallel_map(lambda rows: _fit_estimate(estimator, data.subset(rows), graph, q)[1][0], draws))
    what = f"on random {fraction:.0%} subsets"
    check = _check("data_subset", est, lambda name, e: _unchanged_check(name, e, orig, se, what, subset=True))
    return Refutation("data_subset", orig, se, est, "unchanged", check)


REFUTERS = {
    "placebo_treatment": placebo_treatment,
    "placebo_outcome": placebo_outcome,
    "random_common_cause": random_common_cause,
    "data_subset": data_subset,
}


def refute(
    estimator,
    data: CausalData,
    query=None,
    graph: Graph | None = None,
    tests: Iterable[str] = tuple(REFUTERS),
    n_sims: int = 20,
    random_state: int | None = None,
) -> list[Refutation]:
    """Run several refuters; returns one :class:`Refutation` per test."""
    out = []
    rng = check_random_state(random_state)
    for name in tests:
        if name not in REFUTERS:
            raise ValueError(f"unknown refuter {name!r}; choose from {sorted(REFUTERS)}")
        seed = int(rng.integers(2**31 - 1))
        out.append(REFUTERS[name](estimator, data, query, graph, n_sims=n_sims, random_state=seed))
    return out
