# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Time-to-event effects with censoring: Kaplan-Meier, IPW and doubly robust estimators (docs/design.md, Phase 3b).

The query is :class:`~causal_finder.core.query.SurvivalEffect`: the difference
between two arms in the probability of surviving past ``horizon``
(``measure="survival"``), in the probability of the event by then
(``"risk"``), or in restricted mean survival time up to ``horizon``
(``"rmst"``). The outcome is a ``time_to_event`` variable (duration and
event columns); a customer whose follow-up ended without the event is
censored, not a non-event.

- :class:`KaplanMeierEffect`: Kaplan-Meier curves per arm, Greenwood errors.
  For randomised treatment and censoring independent of the event within
  each arm.
- :class:`SurvivalIPW`: inverse propensity and inverse probability of
  censoring weighting. For confounded treatment and censoring that depends
  on the covariates.
- :class:`SurvivalAIPW`: the doubly robust (augmented) estimator. Consistent
  if the event-hazard model is right, or the propensity and censoring models
  are; its interval is valid when all are learned well enough.

The weighting estimators model the event and censoring hazards as
piecewise constant: follow-up up to the horizon is cut into ``n_intervals``
equal intervals, and a Poisson regression of the event (or censoring) count
on the covariates and the interval, with the time at risk in the interval as
exposure, gives each customer's rate in each interval (a piecewise
exponential model, fitted per arm and cross-fitted). Survival and censoring
probabilities, and the integrals in the doubly robust correction, are then
exact in continuous time, so customers censored part-way through an
interval are handled without approximation. Restricted mean survival time
is the trapezoid rule over the interval ends.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..core.base import Estimator
from ..core.data import CausalData
from ..core.graph import Graph
from ..core.parallel import parallel_map
from ..core.query import Query, SurvivalEffect
from ..core.random import check_random_state
from ..core.result import Assumption, Check, Result
from ..core.variables import VariableSpec, VarKind
from ..validate.balance import balance_check, standardized_mean_differences
from ..validate.overlap import overlap_checks
from ._common import Prepared, base_assumptions, effect_result, interference_check, prepare
from .ate import crossfit_arms, model_matrix
from .nuisance import BOOSTING, describe, make_model


# --------------------------------------------------------------------------- Kaplan-Meier
@dataclass(frozen=True)
class SurvivalCurve:
    """A Kaplan-Meier curve: a step function, right-continuous, equal to 1 before the first event.

    ``times`` are the distinct event times; ``survival[j]`` is the estimate
    just after ``times[j]``; ``at_risk`` and ``events`` are (weighted)
    counts there. ``greenwood`` is the running Greenwood sum (unweighted
    curves only; ``NaN`` with weights).
    """

    times: np.ndarray
    survival: np.ndarray
    at_risk: np.ndarray
    events: np.ndarray
    greenwood: np.ndarray

    def _index(self, t: float) -> int:
        return int(np.searchsorted(self.times, t, side="right")) - 1

    def at(self, t: float) -> float:
        """``S(t)``, the probability of surviving past ``t``."""
        j = self._index(t)
        return 1.0 if j < 0 else float(self.survival[j])

    def variance_at(self, t: float) -> float:
        """Greenwood variance of ``S(t)``."""
        j = self._index(t)
        return 0.0 if j < 0 else float(self.survival[j] ** 2 * self.greenwood[j])

    def rmst(self, horizon: float) -> float:
        """Restricted mean survival time, the area under the curve from 0 to ``horizon``."""
        keep = self.times <= horizon
        knots = np.concatenate([[0.0], self.times[keep], [horizon]])
        levels = np.concatenate([[1.0], self.survival[keep]])
        return float(np.sum(levels * np.diff(knots)))

    def rmst_variance(self, horizon: float) -> float:
        """Variance of the restricted mean: ``sum_j A_j^2 d_j / (n_j (n_j - d_j))`` with ``A_j`` the area
        from ``t_j`` to ``horizon`` (Klein and Moeschberger, 2003, Section 4.5)."""
        keep = np.flatnonzero(self.times <= horizon)
        if not len(keep):
            return 0.0
        knots = np.concatenate([self.times[keep], [horizon]])
        pieces = self.survival[keep] * np.diff(knots)  # area of each step up to the horizon
        tail = np.cumsum(pieces[::-1])[::-1]  # A_j: area from t_j to the horizon
        n, d = self.at_risk[keep], self.events[keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(n > d, d / (n * (n - d)), 0.0)
        return float(np.sum(tail**2 * term))


def kaplan_meier(duration: Any, event: Any, weights: Any = None) -> SurvivalCurve:
    """Kaplan-Meier estimate from durations and 0/1 event indicators (1 = event, 0 = censored).

    A unit censored at an event time is at risk at that time. With
    ``weights``, the counts are weighted sums (for example inverse
    propensity weights) and no Greenwood variance is given.
    """
    t = np.asarray(duration, dtype=float)
    e = np.asarray(event, dtype=float)
    if t.shape != e.shape or t.ndim != 1:
        raise ValueError("duration and event must be 1-d arrays of the same length")
    if np.isnan(t).any() or np.isnan(e).any():
        raise ValueError("durations and events cannot be missing")
    if not set(np.unique(e)) <= {0.0, 1.0}:
        raise ValueError("events must be 0 or 1")
    w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != t.shape or (w < 0).any():
        raise ValueError("weights must be non-negative, one per unit")
    order = np.argsort(t, kind="stable")
    t, e, w = t[order], e[order], w[order]
    times = np.unique(t[e == 1])
    # at risk at time s: total weight with duration >= s
    total = np.cumsum(w[::-1])[::-1]
    first = np.searchsorted(t, times, side="left")
    at_risk = total[first] if len(times) else np.zeros(0)
    ev = np.bincount(np.searchsorted(times, t[e == 1]), weights=w[e == 1], minlength=len(times))
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(at_risk > 0, 1 - ev / at_risk, 1.0)
        surv = np.cumprod(factor)
        if weights is None:
            gw = np.cumsum(np.where(at_risk > ev, ev / (at_risk * (at_risk - ev)), 0.0))
        else:
            gw = np.full(len(times), np.nan)
    return SurvivalCurve(times, surv, at_risk, ev, gw)


# --------------------------------------------------------------------------- shared
def time_to_event_spec(data: CausalData, outcome: Hashable | None) -> VariableSpec:
    """The time-to-event variable: ``outcome`` if given, else the data's outcome if it is one, else the only one."""
    tte = {n: s for n, s in data.specs.items() if s.kind is VarKind.TIME_TO_EVENT}
    if outcome is not None:
        if outcome not in tte:
            raise ValueError(f"{outcome!r} is not a time-to-event variable in the data; have {sorted(map(str, tte))}")
        return tte[outcome]
    if data.outcome in tte:
        return tte[data.outcome]
    if len(tte) == 1:
        return next(iter(tte.values()))
    if not tte:
        raise ValueError(
            "the data has no time-to-event variable; declare one, for example types={'churn': "
            "VariableSpec('churn', 'time_to_event', duration='months', event='churned')}"
        )
    raise ValueError(f"the data has several time-to-event variables {sorted(map(str, tte))}; pass outcome=")


class _SurvivalBase(Estimator):
    """Roles, data checks and query handling shared by the survival estimators."""

    _adjust = True

    def _prepare(self, data: CausalData, graph: Graph | None) -> None:
        spec = time_to_event_spec(data, self.outcome)
        frame = data.frame
        dur = frame[spec.duration].to_numpy(dtype=float)
        ev = frame[spec.event].to_numpy(dtype=float)
        if np.isnan(dur).any() or np.isnan(ev).any():
            raise ValueError(f"{spec.name!r}: durations and events cannot be missing")
        # the estimators need the treatment and the adjustment set; the event column stands in for the outcome
        roles = data._with_frame(data._frame, data.network)
        roles.outcome = spec.event
        if spec.event not in roles.specs:  # the event column is part of the time-to-event variable only
            roles.specs = {**roles.specs, spec.event: VariableSpec(spec.event, "binary")}
        self.prep_: Prepared = prepare(roles, graph, self.covariates, adjust=self._adjust)
        self.spec_ = spec
        self.duration_, self.event_ = dur, ev.astype(int)

    def _check_query(self, query: Query) -> tuple[SurvivalEffect, int, int]:
        prep = self.prep_
        if not isinstance(query, SurvivalEffect):
            raise TypeError(f"{type(self).__name__} answers SurvivalEffect queries, not {type(query).__name__}")
        if query.treatment != prep.treatment or query.outcome != self.spec_.name:
            raise ValueError(
                f"fitted for {prep.treatment!r} -> {self.spec_.name!r}, but the query asks about "
                f"{query.treatment!r} -> {query.outcome!r}"
            )
        if query.population != "all":
            raise ValueError("only population='all' is supported for survival effects so far")
        return query, prep.arm_code(query.arm), prep.arm_code(query.reference)

    def _default_query(self) -> Query:
        prep = self.prep_
        if self.horizon is None:
            raise ValueError(
                "say which horizon you want: estimate(cf.SurvivalEffect(treatment, outcome, contrast, horizon=...)) "
                "or set horizon= on the estimator"
            )
        if len(prep.arms) > 2:
            raise ValueError(f"{prep.treatment!r} has {len(prep.arms)} arms; say which contrast you want")
        return SurvivalEffect(prep.treatment, self.spec_.name, (prep.arms[1], prep.arms[0]), horizon=self.horizon)

    def _follow_up_checks(self, a: int, b: int, h: float) -> list[Check]:
        prep, dur, ev = self.prep_, self.duration_, self.event_
        out = []
        beyond, events, censored = {}, {}, {}
        for k in (a, b):
            m = prep.t == k
            lab = str(prep.arms[k])
            beyond[lab] = int(np.sum(dur[m] > h))
            events[lab] = int(np.sum((ev[m] == 1) & (dur[m] <= h)))
            censored[lab] = float(np.mean((ev[m] == 0) & (dur[m] <= h)))
        few = [lab for lab, v in beyond.items() if v < 20]
        out.append(
            Check(
                "follow_up",
                "fail" if any(v == 0 for v in beyond.values()) else ("warn" if few else "pass"),
                beyond,
                threshold=20,
                message=f"customers followed beyond the horizon {h:g}: {beyond}"
                + ("; the horizon is beyond the follow-up, so the estimate extrapolates" if few else ""),
            )
        )
        thin = [lab for lab, v in events.items() if v < 10]
        out.append(
            Check(
                "events_before_horizon",
                "warn" if thin else "pass",
                events,
                threshold=10,
                message=f"events by the horizon: {events}" + ("; too few for a stable estimate" if thin else ""),
            )
        )
        out.append(
            Check(
                "censoring",
                "pass",
                censored,
                message="share censored before the horizon: "
                + ", ".join(f"{k} {v:.1%}" for k, v in censored.items())
                + " (treating these customers as non-events would bias the estimate)",
            )
        )
        return out

    @staticmethod
    def _contrast(measure: str, phi_a: np.ndarray, phi_b: np.ndarray, dt: float) -> np.ndarray:
        """Per-unit contributions to the contrast from per-unit survival contributions at the grid ends (n x K)."""
        if measure == "rmst":
            # trapezoid rule over the grid ends; the S(0) = 1 terms cancel in the difference
            w = np.full(phi_a.shape[1], dt)
            w[-1] = dt / 2
            return (phi_a - phi_b) @ w
        d = phi_a[:, -1] - phi_b[:, -1]
        return -d if measure == "risk" else d


# --------------------------------------------------------------------------- Kaplan-Meier contrast
class KaplanMeierEffect(_SurvivalBase):
    """Difference between the arms' Kaplan-Meier curves at a horizon, or in restricted mean survival time.

    Valid when treatment is randomised (or as good as random) and censoring
    is independent of the event within each arm. With confounding, or with
    censoring that depends on covariates related to the event, use
    :class:`SurvivalIPW` or :class:`SurvivalAIPW`.

    Parameters
    ----------
    outcome : time-to-event variable, optional
        Default: the data's outcome if it is one, else the only one.
    horizon : float, optional
        Used by the default query.
    covariates : columns, optional
        Only for the balance check (a symptom of failed randomisation).
    """

    _adjust = False

    def __init__(
        self,
        outcome: Hashable | None = None,
        horizon: float | None = None,
        covariates: Iterable[Hashable] | None = None,
    ) -> None:
        self.outcome = outcome
        self.horizon = horizon
        self.covariates = covariates

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        self._prepare(data, graph)
        prep = self.prep_
        self.curves_ = {
            arm: kaplan_meier(self.duration_[prep.t == k], self.event_[prep.t == k]) for k, arm in enumerate(prep.arms)
        }

    def _estimate(self, query: Query) -> Result:
        query, a, b = self._check_query(query)
        prep, h = self.prep_, query.horizon
        ca, cb = self.curves_[prep.arms[a]], self.curves_[prep.arms[b]]
        if query.measure == "rmst":
            est = ca.rmst(h) - cb.rmst(h)
            var = ca.rmst_variance(h) + cb.rmst_variance(h)
        else:
            est = ca.at(h) - cb.at(h)
            var = ca.variance_at(h) + cb.variance_at(h)
            if query.measure == "risk":
                est = -est
        checks: list[Check | None] = [*self._follow_up_checks(a, b, h)]
        if prep.X.shape[1]:
            in_a, in_b = prep.t == a, prep.t == b
            smd = standardized_mean_differences(prep.X, prep.feature_names, in_a, in_b)
            checks.append(balance_check(smd, "balance", weighted=False))
        checks.append(interference_check(prep))
        assumptions = base_assumptions(prep, randomized=True) + [
            Assumption(
                "censoring is independent of the event time within each arm",
                testable=False,
                note="fails if, for example, disengaged customers both churn and drop out of the data more",
            )
        ]
        return effect_result(query, est, float(np.sqrt(var)), "greenwood", checks, assumptions, self._provenance())


# --------------------------------------------------------------------------- piecewise-constant hazards
def _interval(duration: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Interval index 1..K holding each duration (``(t_{k-1}, t_k]``), K + 1 beyond the last edge."""
    k = np.searchsorted(edges, duration, side="left")
    k = np.maximum(k, 1)
    k[duration > edges[-1]] = len(edges)
    return k


def _time_features(k: np.ndarray, K: int, basis: str) -> np.ndarray:
    if basis == "numeric":
        return ((k - 0.5) / K)[:, None]
    return (k[:, None] == np.arange(2, K + 1)[None, :]).astype(float)


def _person_period(X: np.ndarray, duration: np.ndarray, delta: np.ndarray, edges: np.ndarray, basis: str):
    """Person-period rows up to the horizon: features, time at risk in the interval (exposure), and whether the
    interval ended in the event or in censoring."""
    K = len(edges) - 1
    k_i = _interval(duration, edges)
    last = np.minimum(k_i, K)
    unit = np.repeat(np.arange(len(k_i)), last)
    k = np.concatenate([np.arange(1, m + 1) for m in last]) if len(last) else np.zeros(0, dtype=int)
    exposure = np.minimum(duration[unit], edges[k]) - edges[k - 1]
    at_end = k == k_i[unit]
    events = (at_end & (delta[unit] == 1)).astype(float)
    censored = (at_end & (delta[unit] == 0)).astype(float)
    feats = np.column_stack([X[unit], _time_features(k, K, basis)])
    return feats, exposure, events, censored, k


def _rate_model(spec: Any, seed: int):
    if isinstance(spec, str):
        if spec == "linear":
            return make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-8, max_iter=2_000))
        if spec == "boosting":
            return HistGradientBoostingRegressor(loss="poisson", random_state=seed, **BOOSTING)
        raise ValueError(f"model shortcut must be 'linear' or 'boosting', got {spec!r}")
    if not (hasattr(spec, "fit") and hasattr(spec, "predict")):
        raise TypeError(f"a hazard model needs fit and predict; got {type(spec).__name__}")
    return clone(spec)


def _fit_rate(spec: Any, feats: np.ndarray, count: np.ndarray, exposure: np.ndarray, seed: int):
    """Poisson regression of the event rate on person-period rows (``count / exposure`` weighted by the
    exposure, the usual offset trick), and the time unit of its rates. ``None`` when nothing happened: the
    rate is zero. The unit makes the average rate about 1, because the solvers have absolute tolerances."""
    if count.sum() == 0:
        return None, 1.0
    unit = float(2.0 ** np.round(np.log2(exposure.sum() / count.sum())))
    exposure = exposure / unit
    keep = exposure > 0
    model = _rate_model(spec, seed)
    y, w = count[keep] / exposure[keep], exposure[keep]
    steps = getattr(model, "steps", None)
    if steps:
        model.fit(feats[keep], y, **{f"{steps[-1][0]}__sample_weight": w})
    else:
        model.fit(feats[keep], y, sample_weight=w)
    return model, unit


def _predict_rate(fitted: tuple, X: np.ndarray, K: int, basis: str) -> np.ndarray:
    model, unit = fitted
    n = len(X)
    if model is None:
        return np.zeros((n, K))
    k = np.tile(np.arange(1, K + 1), n)
    feats = np.column_stack([np.repeat(X, K, axis=0), _time_features(k, K, basis)])
    return np.maximum(np.asarray(model.predict(feats), dtype=float), 0.0).reshape(n, K) / unit


class _SurvivalCrossFitted(_SurvivalBase):
    """Cross-fitted propensities and piecewise-constant event and censoring hazards, per horizon."""

    _needs_event_model = True

    def _check_params(self) -> None:
        if not isinstance(self.n_folds, int | np.integer) or self.n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        if not isinstance(self.n_intervals, int | np.integer) or self.n_intervals < 1:
            raise ValueError("n_intervals must be a positive integer")
        if not 0 <= self.clip < 0.5:
            raise ValueError("clip must be in [0, 0.5)")
        if not 0 < self.censoring_clip <= 1:
            raise ValueError("censoring_clip must be in (0, 1]")
        if self.time_basis not in ("auto", "onehot", "numeric"):
            raise ValueError("time_basis is 'auto', 'onehot' or 'numeric'")

    def _basis(self, spec: Any) -> str:
        if self.time_basis != "auto":
            return self.time_basis
        return "numeric" if isinstance(spec, str) and spec == "boosting" else "onehot"

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        self._check_params()
        self._prepare(data, graph)
        prep = self.prep_
        self.X_ = model_matrix(prep)
        rng = check_random_state(self.random_state)
        self.seed_ = int(rng.integers(2**31 - 1))
        rep = crossfit_arms(data, prep, self.X_, self.n_folds, self.seed_, None, self.propensity_model)
        self.folds_, self.e_ = rep["folds"], rep["e"]
        self.nuisance_: dict[float, dict] = {}
        if self.horizon is not None:
            self._nuisance(float(self.horizon))

    def _nuisance(self, h: float) -> dict:
        """Out-of-fold event and censoring rates per interval under each arm, on ``n_intervals`` up to ``h``."""
        if h in self.nuisance_:
            return self.nuisance_[h]
        prep, X, K = self.prep_, self.X_, int(self.n_intervals)
        edges = np.linspace(0.0, h, K + 1)
        n, arms = len(X), len(prep.arms)
        haz = np.zeros((arms, n, K))
        cen = np.zeros((arms, n, K))
        be, bc = self._basis(self.event_model), self._basis(self.censoring_model)
        dur, ev = self.duration_, self.event_
        needs_event, cmodel, seed = self._needs_event_model, self.censoring_model, self.seed_

        def fit_cell(task):
            (train, test), a = task
            rows = train[prep.t[train] == a]
            h_out = c_out = None
            if needs_event:
                f, w, d, _, _ = _person_period(X[rows], dur[rows], ev[rows], edges, be)
                h_out = _predict_rate(_fit_rate(self.event_model, f, d, w, seed), X[test], K, be)
            if cmodel is not None:
                f, w, _, c, _ = _person_period(X[rows], dur[rows], ev[rows], edges, bc)
                c_out = _predict_rate(_fit_rate(cmodel, f, c, w, seed), X[test], K, bc)
            else:
                # censoring independent of the covariates within each arm: one rate per interval
                _, w, _, c, k = _person_period(np.zeros((len(rows), 0)), dur[rows], ev[rows], edges, "onehot")
                expo = np.bincount(k, weights=w, minlength=K + 1)[1:]
                hits = np.bincount(k, weights=c, minlength=K + 1)[1:]
                c_out = np.where(expo > 0, hits / np.maximum(expo, 1e-300), 0.0)[None, :]
            return h_out, c_out

        tasks = [(fold, a) for fold in self.folds_ for a in range(arms)]
        for ((_, test), a), (h_out, c_out) in zip(tasks, parallel_map(fit_cell, tasks), strict=True):
            if h_out is not None:
                haz[a, test] = h_out
            cen[a, test] = c_out
        out = {"edges": edges, "haz": haz, "cen": cen, "dt": h / K}
        self.nuisance_[h] = out
        return out

    def _capped_censoring(self, cen: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Censoring rates capped so that the probability of staying uncensored never drops below
        ``censoring_clip``; also the uncapped cumulative censoring hazard at the interval ends."""
        cap = -np.log(self.censoring_clip)
        raw = np.cumsum(cen * dt, axis=1)
        capped = np.minimum(raw, cap)
        rates = np.diff(np.column_stack([np.zeros(len(cen)), capped]), axis=1) / dt
        return rates, raw

    def _clipped_e(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray, int]:
        ea, eb = self.e_[:, a], self.e_[:, b]
        lo, hi = self.clip, 1 - self.clip
        n_clipped = int(np.sum((ea < lo) | (ea > hi) | (eb < lo) | (eb > hi)))
        return np.clip(ea, lo, hi), np.clip(eb, lo, hi), n_clipped

    def _censoring_check(self, G_min: float, clipped: float) -> Check:
        bad = G_min < 0.1
        return Check(
            "censoring_weights",
            "warn" if bad or clipped > 0.01 else "pass",
            {"min_uncensored_probability": G_min, "share_clipped": clipped},
            threshold=0.1,
            message=f"smallest estimated probability of staying uncensored to the horizon {G_min:.3f}; "
            f"{clipped:.1%} of the customers' censoring weights capped at 1/{self.censoring_clip:g}"
            + ("; heavy censoring makes the weights unstable" if bad else ""),
        )

    def _weights_checks(self, a: int, b: int, ea: np.ndarray, eb: np.ndarray, n_clipped: int) -> list[Check]:
        prep = self.prep_
        in_a, in_b = prep.t == a, prep.t == b
        labels = (str(prep.arms[a]), str(prep.arms[b]))
        checks = overlap_checks(ea, eb, in_a, in_b, "all", self.clip, n_clipped, labels)
        if prep.X.shape[1]:
            smd = standardized_mean_differences(prep.X, prep.feature_names, in_a, in_b, 1 / ea[in_a], 1 / eb[in_b])
            checks.append(balance_check(smd, "weighted_balance", weighted=True))
        return checks

    def _models_check(self) -> Check:
        def name(spec):
            return describe(_rate_model(spec, 0))

        value = {
            "propensity_model": describe(make_model(self.propensity_model, "binary")),
            "censoring_model": "piecewise-constant rate per arm (no covariates)"
            if self.censoring_model is None
            else name(self.censoring_model),
            "n_intervals": int(self.n_intervals),
        }
        if self._needs_event_model:
            value["event_model"] = name(self.event_model)
        return Check("nuisance_models", "pass", value, message="cross-fitted nuisance models (see value)")


class SurvivalIPW(_SurvivalCrossFitted):
    """Inverse propensity and inverse probability of censoring weighting.

    For arm ``a`` and each grid time ``t``, ``S_a(t)`` is the weighted share
    of customers observed beyond ``t``: weight ``1{A=a} / e_a(X)`` (normalised
    within the arm) times ``1 / G_a(t | X)``, the inverse probability of
    staying uncensored to ``t``. Consistent when the propensity and censoring
    models are right. The standard error treats the cross-fitted weights as
    known, which is conservative for correctly specified parametric models;
    the coverage tests check it.

    Parameters
    ----------
    outcome : time-to-event variable, optional
        Default: the data's outcome if it is one, else the only one.
    horizon : float, optional
        Fit the hazard models for this horizon at ``fit`` time (otherwise
        they are fitted, and cached, at the first query for each horizon);
        also used by the default query.
    covariates : columns, optional
        The adjustment set (also the censoring model's inputs). Default:
        from ``graph``, else the data's covariates.
    propensity_model : "linear", "boosting" or a scikit-learn classifier
        Default ``"linear"`` ((multinomial) logistic regression).
    censoring_model : "linear", "boosting", a scikit-learn regressor, or None
        Censoring rate given the covariates and the interval, per arm, fitted
        like the event model. ``None`` assumes censoring independent of the
        covariates within each arm (one rate per interval).
    n_intervals : int
        Intervals between 0 and the horizon on which the rates are constant.
    n_folds : int
        Cross-fitting folds (at least 2).
    clip : float
        Propensities are clipped to ``[clip, 1 - clip]``.
    censoring_clip : float
        Probabilities of staying uncensored are kept at or above this value
        (the censoring weights at or below its inverse).
    time_basis : "auto", "onehot" or "numeric"
        How the rate models see time: one indicator per interval (for
        linear models) or the interval's midpoint (for trees). ``"auto"``
        picks ``"numeric"`` for the ``"boosting"`` shortcut.
    random_state : int, optional
        Seeds the folds and the default models.
    """

    _needs_event_model = False

    def __init__(
        self,
        outcome: Hashable | None = None,
        horizon: float | None = None,
        covariates: Iterable[Hashable] | None = None,
        propensity_model: Any = "linear",
        censoring_model: Any = "linear",
        n_intervals: int = 12,
        n_folds: int = 5,
        clip: float = 0.01,
        censoring_clip: float = 0.05,
        time_basis: str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.outcome = outcome
        self.horizon = horizon
        self.covariates = covariates
        self.propensity_model = propensity_model
        self.censoring_model = censoring_model
        self.n_intervals = n_intervals
        self.n_folds = n_folds
        self.clip = clip
        self.censoring_clip = censoring_clip
        self.time_basis = time_basis
        self.random_state = random_state

    event_model = None

    def _phi(self, a: int, nu: dict, e_a: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Per-unit contributions to ``S_a`` at each grid end (mean = the Hajek estimate)."""
        A = (self.prep_.t == a).astype(float)
        rates, raw = self._capped_censoring(nu["cen"][a], nu["dt"])
        Gc = np.exp(-np.cumsum(rates * nu["dt"], axis=1))  # uncensored to each grid end, capped below
        observed = (self.duration_[:, None] > nu["edges"][None, 1:]).astype(float)
        w = A / e_a
        Z = observed / Gc
        S = (w[:, None] * Z).sum(axis=0) / w.sum()
        phi = S[None, :] + w[:, None] * (Z - S[None, :]) / w.mean()
        G_end = np.exp(-raw[A == 1, -1])
        return phi, float(G_end.min()), float(np.mean(G_end < self.censoring_clip))

    def _estimate(self, query: Query) -> Result:
        query, a, b = self._check_query(query)
        nu = self._nuisance(float(query.horizon))
        ea, eb, n_clipped = self._clipped_e(a, b)
        phi_a, ga, ca = self._phi(a, nu, ea)
        phi_b, gb, cb = self._phi(b, nu, eb)
        psi = self._contrast(query.measure, phi_a, phi_b, nu["dt"])
        est, se = float(psi.mean()), float(psi.std() / np.sqrt(len(psi)))
        checks: list[Check | None] = [
            *self.prep_.checks,
            self._models_check(),
            *self._weights_checks(a, b, ea, eb, n_clipped),
            self._censoring_check(min(ga, gb), max(ca, cb)),
            *self._follow_up_checks(a, b, query.horizon),
            interference_check(self.prep_),
        ]
        assumptions = base_assumptions(self.prep_) + [
            Assumption("positivity of treatment", testable=True, status="see overlap"),
            Assumption(
                "censoring is independent of the event given the covariates and the arm (non-informative), "
                "and the censoring model is right"
                if self.censoring_model is not None
                else "censoring is independent of the event and of the covariates within each arm",
                testable=False,
            ),
            Assumption(
                "positivity of follow-up: every customer could stay uncensored to the horizon",
                testable=True,
                status="see censoring_weights",
            ),
        ]
        return effect_result(query, est, se, "influence-function", checks, assumptions, self._provenance())


class SurvivalAIPW(_SurvivalCrossFitted):
    """The doubly robust (augmented) estimator of survival effects with censoring.

    For arm ``a`` and a time ``t``, each customer contributes

    ``S(t|X) [1 - 1{A=a} / e_a(X) * (D 1{Y<=t} / (S(Y|X) G(Y|X)) - int_0^{min(Y,t)} dLambda(u|X) / (S(u|X) G(u|X)))]``

    with ``Y`` the observed time, ``D`` the event indicator, ``S`` and
    ``Lambda`` the survival and cumulative hazard of the event under arm
    ``a``, and ``G`` the probability of staying uncensored (the efficient
    influence function; Bai, Tsiatis and O'Brien, 2013; Westling et al.,
    2023). With piecewise-constant hazards the integral is exact. The mean is
    the estimate and the centred contributions give the standard error.
    Consistent if the event model is right, or if the propensity and
    censoring models are.

    Parameters
    ----------
    event_model : "linear", "boosting" or a scikit-learn regressor
        Event rate given the covariates and the interval, fitted per arm by
        Poisson regression with the time at risk as weight. ``"linear"``:
        Poisson GLM with one term per interval (proportional hazards within
        the arm); ``"boosting"``: gradient boosting with Poisson loss. A
        custom regressor must accept ``sample_weight`` and fit a Poisson
        (or other non-negative rate) model.
    outcome : time-to-event variable, optional
        Default: the data's outcome if it is one, else the only one.
    horizon : float, optional
        Fit the hazard models for this horizon at ``fit`` time (otherwise
        they are fitted, and cached, at the first query for each horizon);
        also used by the default query.
    covariates : columns, optional
        The adjustment set (also the censoring model's inputs). Default:
        from ``graph``, else the data's covariates.
    propensity_model : "linear", "boosting" or a scikit-learn classifier
        Default ``"linear"`` ((multinomial) logistic regression).
    censoring_model : "linear", "boosting", a scikit-learn regressor, or None
        Censoring rate given the covariates and the interval, per arm, fitted
        like the event model. ``None`` assumes censoring independent of the
        covariates within each arm (one rate per interval).
    n_intervals : int
        Intervals between 0 and the horizon on which the rates are constant.
    n_folds : int
        Cross-fitting folds (at least 2).
    clip : float
        Propensities are clipped to ``[clip, 1 - clip]``.
    censoring_clip : float
        Probabilities of staying uncensored are kept at or above this value
        (the censoring weights at or below its inverse).
    time_basis : "auto", "onehot" or "numeric"
        How the rate models see time: one indicator per interval (for
        linear models) or the interval's midpoint (for trees). ``"auto"``
        picks ``"numeric"`` for the ``"boosting"`` shortcut.
    random_state : int, optional
        Seeds the folds and the default models.
    """

    def __init__(
        self,
        outcome: Hashable | None = None,
        horizon: float | None = None,
        covariates: Iterable[Hashable] | None = None,
        event_model: Any = "linear",
        propensity_model: Any = "linear",
        censoring_model: Any = "linear",
        n_intervals: int = 12,
        n_folds: int = 5,
        clip: float = 0.01,
        censoring_clip: float = 0.05,
        time_basis: str = "auto",
        random_state: int | None = None,
    ) -> None:
        self.outcome = outcome
        self.horizon = horizon
        self.covariates = covariates
        self.event_model = event_model
        self.propensity_model = propensity_model
        self.censoring_model = censoring_model
        self.n_intervals = n_intervals
        self.n_folds = n_folds
        self.clip = clip
        self.censoring_clip = censoring_clip
        self.time_basis = time_basis
        self.random_state = random_state

    def _phi(self, a: int, nu: dict, e_a: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Per-unit contributions to ``S_a`` at each grid end (their mean is the estimate)."""
        dt, edges = nu["dt"], nu["edges"]
        h = nu["haz"][a]
        n, K = h.shape
        g, raw = self._capped_censoring(nu["cen"][a], dt)
        A = (self.prep_.t == a).astype(float)
        dur, ev = self.duration_, self.event_
        # cumulative hazards at the interval starts and ends
        L_end = np.cumsum(h * dt, axis=1)
        C_end = np.cumsum(g * dt, axis=1)
        L0 = np.column_stack([np.zeros(n), L_end[:, :-1]])
        C0 = np.column_stack([np.zeros(n), C_end[:, :-1]])
        S = np.exp(-L_end)
        s = h + g

        def piece(length):
            # integral over [t_{k-1}, t_{k-1} + length] of h exp(Lambda + Gamma): exact for constant rates
            with np.errstate(over="ignore", invalid="ignore"):
                grow = np.where(s > 0, np.expm1(s * length) / np.where(s > 0, s, 1.0), length)
            return h * np.exp(L0 + C0) * grow

        full = piece(dt)  # n x K
        k = np.arange(1, K + 1)[None, :]
        k_i = _interval(dur, edges)[:, None]
        own = np.clip(dur[:, None] - edges[None, :-1], 0.0, dt)  # time spent in each interval
        partial = piece(own)
        # integral up to min(duration, t_m): full pieces before the customer's interval, then the partial one
        contrib = np.where(k < k_i, full, np.where(k == k_i, partial, 0.0))
        integral = np.cumsum(contrib, axis=1)
        # event term: delta 1{duration <= t_m} / (S(duration) G(duration)), at the customer's own time
        kk = np.minimum(k_i[:, 0], K) - 1
        rows = np.arange(n)
        t_in = np.clip(dur - edges[kk], 0.0, dt)
        at_event = np.exp(L0[rows, kk] + C0[rows, kk] + s[rows, kk] * t_in)
        hit = (ev == 1)[:, None] & (k >= k_i)
        bracket = np.where(hit, at_event[:, None], 0.0) - integral
        phi = S * (1 - (A / e_a)[:, None] * bracket)
        phi = np.where(np.isfinite(phi), phi, 0.0)
        G_end = np.exp(-raw[A == 1, -1])
        return phi, float(G_end.min()), float(np.mean(G_end < self.censoring_clip))

    def _estimate(self, query: Query) -> Result:
        query, a, b = self._check_query(query)
        nu = self._nuisance(float(query.horizon))
        ea, eb, n_clipped = self._clipped_e(a, b)
        phi_a, ga, ca = self._phi(a, nu, ea)
        phi_b, gb, cb = self._phi(b, nu, eb)
        psi = self._contrast(query.measure, phi_a, phi_b, nu["dt"])
        est, se = float(psi.mean()), float(psi.std() / np.sqrt(len(psi)))
        checks: list[Check | None] = [
            *self.prep_.checks,
            self._models_check(),
            *self._weights_checks(a, b, ea, eb, n_clipped),
            self._censoring_check(min(ga, gb), max(ca, cb)),
            *self._follow_up_checks(a, b, query.horizon),
            interference_check(self.prep_),
        ]
        assumptions = base_assumptions(self.prep_) + [
            Assumption("positivity of treatment", testable=True, status="see overlap"),
            Assumption(
                "censoring is independent of the event given the covariates and the arm (non-informative)",
                testable=False,
            ),
            Assumption(
                "positivity of follow-up: every customer could stay uncensored to the horizon",
                testable=True,
                status="see censoring_weights",
            ),
            Assumption(
                "the event model, or the propensity and censoring models, are right; the interval needs all "
                "learned well enough",
                testable=True,
                status="see nuisance_models and weighted_balance",
            ),
        ]
        return effect_result(query, est, se, "influence-function", checks, assumptions, self._provenance())
