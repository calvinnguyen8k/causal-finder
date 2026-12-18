# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Bounds on the probabilities of causation for a binary treatment and outcome (Tian and Pearl, 2000).

The probability of necessity and sufficiency (PNS), of necessity (PN) and
of sufficiency (PS) are unit-level counterfactual quantities: whether *this*
customer churned because of the offer, not whether offers reduce churn on
average. They are not identified from data, even from a randomised
experiment, because no unit is seen under both arms. Tian and Pearl (2000)
give sharp bounds from the interventional probabilities ``P(y_x)`` and
``P(y_x')`` together with the observational joint ``P(X, Y)``:

PNS::

    max{0, P(y_x) - P(y_x'), P(y) - P(y_x'), P(y_x) - P(y)}
    <= PNS <=
    min{P(y_x), P(y'_x'), P(x, y) + P(x', y'), P(y_x) - P(y_x') + P(x, y') + P(x', y)}

PN::

    max{0, (P(y) - P(y_x')) / P(x, y)} <= PN <= min{1, (P(y'_x') - P(x', y')) / P(x, y)}

PS::

    max{0, (P(y_x) - P(y)) / P(x', y')} <= PS <= min{1, (P(y_x) - P(x, y)) / P(x', y')}

Under **monotonicity** (the treatment never prevents the outcome:
``Y(x) >= Y(x')`` for every unit) they are identified:
``PNS = P(y_x) - P(y_x')``, ``PN = (P(y) - P(y_x')) / P(x, y)`` and
``PS = (P(y_x) - P(y)) / P(x', y')``. Monotonicity cannot be verified from
data, but it implies ``P(y_x') <= P(y) <= P(y_x)``, which is checked.

``P(y_x)`` and ``P(y_x')`` are estimated by cross-fitted AIPW under no
unmeasured confounding given the adjustment set (or from a randomised
experiment, which needs no covariates); the observational terms are sample
shares. Each bound is a maximum or minimum of smooth functionals; its
one-sided confidence limit takes the maximum (or minimum) of the
components' limits at a Bonferroni-corrected level, so the interval covers
the whole identified set, and hence the true value, with at least the
nominal probability. Tighter bounds that condition on covariates (Dawid et
al., 2017; Li and Pearl, 2022) are not implemented.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
from scipy import stats

from ..core.data import CausalData
from ..core.graph import Graph
from ..core.query import ATE, ProbabilityOfCausation, Query
from ..core.result import Assumption, Check, CounterfactualResult, Diagnostics, Uncertainty
from ..estimation._common import base_assumptions, interference_check
from ..estimation.ate import _CrossFitted, _overlap_status


class PNSBounds(_CrossFitted):
    """Tian-Pearl bounds on PNS, PN and PS (see the module docstring).

    Parameters
    ----------
    covariates : columns, optional
        The adjustment set for ``P(y_x)``. Default: from ``graph``, else the
        data's covariates. With none, the treatment is taken as randomised.
    monotone : bool
        Assert that the treatment never prevents the outcome
        (``Y(x) >= Y(x')`` for every unit). The bounds then collapse to the
        identified point, and the assumption is listed on the result.
    outcome_model, propensity_model, n_folds, clip, random_state
        As in :class:`~causal_finder.estimation.AIPW`.

    Notes
    -----
    The query is :class:`~causal_finder.core.query.ProbabilityOfCausation`.
    The result's ``bounds`` is the estimated identified set ``(lower,
    upper)``; ``result.ci(level)`` is a confidence interval for that set.
    ``estimate`` is the point value under ``monotone=True`` and ``None``
    otherwise.

    Examples
    --------
    >>> import causal_finder as cf
    >>> from causal_finder.simulate.mechanisms import Bernoulli, Threshold
    >>> scm = cf.simulate.SCM({"x": Bernoulli(0.5), "y": Threshold({"x": 2.0}, intercept=-1.0)})
    >>> ds = cf.simulate.simulate(scm, 4000, random_state=0, treatment="x", outcome="y")
    >>> res = cf.counterfactual.PNSBounds(covariates=[], random_state=0).fit(ds.data).estimate()
    >>> lo, hi = res.bounds
    >>> bool(lo - 0.05 <= ds.truth.answer(cf.ProbabilityOfCausation("x", "y")) <= hi + 0.05)
    True
    """

    n_rep = 1

    def __init__(
        self,
        covariates: Iterable[Hashable] | None = None,
        monotone: bool = False,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        n_folds: int = 5,
        clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self.covariates = covariates
        self.monotone = monotone
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.n_folds = n_folds
        self.clip = clip
        self.random_state = random_state

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        super()._fit(data, graph)
        prep = self.prep_
        if prep.outcome_kind != "binary":
            raise ValueError(f"probabilities of causation need a binary outcome; {prep.outcome!r} is not binary")
        if len(prep.arms) != 2:
            raise ValueError(
                f"probabilities of causation need a binary treatment; {prep.treatment!r} has arms {list(prep.arms)}"
            )
        self.outcome_levels_ = data.specs[prep.outcome].levels or (0, 1)

    def _default_query(self) -> Query:
        prep = self.prep_
        return ProbabilityOfCausation(prep.treatment, prep.outcome, (prep.arms[1], prep.arms[0]))

    def _estimate(self, query: Query) -> CounterfactualResult:
        if not isinstance(query, ProbabilityOfCausation):
            raise TypeError(f"PNSBounds answers ProbabilityOfCausation queries, not {type(query).__name__}")
        prep = self.prep_
        if query.treatment != prep.treatment or query.outcome != prep.outcome:
            raise ValueError(
                f"fitted for {prep.treatment!r} -> {prep.outcome!r}, but the query asks about "
                f"{query.treatment!r} -> {query.outcome!r}"
            )
        a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
        lv = self.outcome_levels_
        if _same(query.outcome_value, lv[1]):
            y = prep.y
        elif _same(query.outcome_value, lv[0]):
            y = 1 - prep.y
        else:
            raise ValueError(f"outcome_value {query.outcome_value!r} is not a value of {prep.outcome!r} ({list(lv)})")
        rep = self.reps_[0]
        ea, eb, n_clipped = self._clipped(rep["e"], a, b)
        mu = rep["mu"] if _same(query.outcome_value, lv[1]) else 1 - rep["mu"]
        A, B = (prep.t == a).astype(float), (prep.t == b).astype(float)
        n = len(y)
        phi = {
            "P(y_x)": mu[:, a] + A * (y - mu[:, a]) / ea,
            "P(y_x')": mu[:, b] + B * (y - mu[:, b]) / eb,
            "P(y)": y,
            "P(x,y)": A * y,
            "P(x,y')": A * (1 - y),
            "P(x',y)": B * y,
            "P(x',y')": B * (1 - y),
        }
        est = {k: float(v.mean()) for k, v in phi.items()}
        inf = {k: v - est[k] for k, v in phi.items()}  # influence functions
        terms = _Terms(est, inf, n)

        lower, upper, point = _components(query.measure, terms)
        level_fn = _set_interval(lower, upper, n)
        lo_hat = max(c.value for c in lower)
        hi_hat = min(c.value for c in upper)

        checks: list[Check | None] = [*prep.checks, self.nuisance_fit_]
        checks += self._weights_checks(
            a, b, ATE(prep.treatment, prep.outcome, (query.arm, query.reference)), ea, eb, n_clipped
        )
        checks.append(_consistency_check(terms))
        if self.monotone:
            checks.append(_monotonicity_check(terms))
        if lo_hat > hi_hat + 1e-12:
            checks.append(
                Check(
                    "bounds_crossed",
                    "warn",
                    {"lower": lo_hat, "upper": hi_hat},
                    message="the estimated lower bound exceeds the upper bound: the experimental and observational "
                    "terms disagree beyond sampling error, or the adjustment set is wrong",
                )
            )
        checks.append(interference_check(prep))
        diag = Diagnostics()
        for c in checks:
            if c is not None:
                diag.add(c)

        assumptions = base_assumptions(prep) + [
            Assumption("positivity", testable=True, status=_overlap_status(checks)),
        ]
        if self.monotone:
            assumptions.append(
                Assumption(
                    "monotonicity: the treatment never prevents the outcome (Y(x) >= Y(x') for every unit)",
                    testable=False,
                    status="asserted by user",
                    note="it implies P(y_x') <= P(y) <= P(y_x), which is checked (monotonicity_implications)",
                )
            )
            value = point.value
            unc = Uncertainty(se=point.se, kind="influence-function", estimate=value)
            bounds = (value, value)
        else:
            value = None
            unc = Uncertainty(kind="influence-function", interval=level_fn)
            bounds = (lo_hat, hi_hat)
        return CounterfactualResult(
            query=query,
            estimate=value,
            uncertainty=unc,
            diagnostics=diag,
            assumptions=tuple(assumptions),
            provenance=self._provenance(),
            bounds=bounds,
        )


# ---------------------------------------------------------------------- helpers
class _Component:
    """One term inside a max or min: a value with an influence function (``None`` for a constant)."""

    def __init__(self, value: float, inf: np.ndarray | None) -> None:
        self.value = float(value)
        self.inf = inf

    @property
    def constant(self) -> bool:
        return self.inf is None

    @property
    def se(self) -> float:
        return 0.0 if self.inf is None else float(np.sqrt(np.mean(self.inf**2) / len(self.inf)))


class _Terms:
    def __init__(self, est: dict, inf: dict, n: int) -> None:
        self.est, self.inf, self.n = est, inf, n

    def lin(self, coefs: dict[str, float], const: float = 0.0) -> _Component:
        """``const + sum(coef * term)``."""
        value = const + sum(c * self.est[k] for k, c in coefs.items())
        inf = sum(c * self.inf[k] for k, c in coefs.items())
        return _Component(value, inf)

    def ratio(self, num: _Component, den: str) -> _Component:
        """``num / P(den)`` by the delta method."""
        d = self.est[den]
        if d <= 0:
            return _Component(np.nan, np.full(self.n, np.nan))
        r = num.value / d
        return _Component(r, (num.inf - r * self.inf[den]) / d)


def _components(measure: str, t: _Terms) -> tuple[list[_Component], list[_Component], _Component]:
    zero, one = _Component(0.0, None), _Component(1.0, None)
    if measure == "pns":
        lower = [
            zero,
            t.lin({"P(y_x)": 1, "P(y_x')": -1}),
            t.lin({"P(y)": 1, "P(y_x')": -1}),
            t.lin({"P(y_x)": 1, "P(y)": -1}),
        ]
        upper = [
            t.lin({"P(y_x)": 1}),
            t.lin({"P(y_x')": -1}, const=1.0),
            t.lin({"P(x,y)": 1, "P(x',y')": 1}),
            t.lin({"P(y_x)": 1, "P(y_x')": -1, "P(x,y')": 1, "P(x',y)": 1}),
        ]
        point = t.lin({"P(y_x)": 1, "P(y_x')": -1})
    elif measure == "pn":
        lower = [zero, t.ratio(t.lin({"P(y)": 1, "P(y_x')": -1}), "P(x,y)")]
        upper = [one, t.ratio(t.lin({"P(y_x')": -1, "P(x',y')": -1}, const=1.0), "P(x,y)")]
        point = lower[1]
    else:
        lower = [zero, t.ratio(t.lin({"P(y_x)": 1, "P(y)": -1}), "P(x',y')")]
        upper = [one, t.ratio(t.lin({"P(y_x)": 1, "P(x,y)": -1}), "P(x',y')")]
        point = lower[1]
    for c in [*lower, *upper, point]:
        if not np.isfinite(c.value):
            raise ValueError(
                "a probability of causation divides by a share that is zero in the data (no treated units with "
                "the outcome, or no reference units without it)"
            )
    point = _Component(min(1.0, max(0.0, point.value)), point.inf)
    return lower, upper, point


def _set_interval(lower: list[_Component], upper: list[_Component], n: int):
    """``level -> (lo, hi)``: a confidence interval for the identified set ``[max(lower), min(upper)]``."""

    def interval(level: float) -> tuple[float, float]:
        alpha = 1 - level
        j_lo = max(1, sum(not c.constant for c in lower))
        j_hi = max(1, sum(not c.constant for c in upper))
        z_lo = stats.norm.ppf(1 - alpha / (2 * j_lo))
        z_hi = stats.norm.ppf(1 - alpha / (2 * j_hi))
        lo = max(c.value - z_lo * c.se for c in lower)
        hi = min(c.value + z_hi * c.se for c in upper)
        return float(np.clip(lo, 0, 1)), float(np.clip(hi, 0, 1))

    return interval


def _z(c: _Component) -> float:
    return c.value / c.se if c.se > 0 else (np.inf if c.value >= 0 else -np.inf)


def _consistency_check(t: _Terms) -> Check:
    """Every SCM satisfies ``P(x, y) <= P(y_x)`` and three similar inequalities; violations mean a wrong adjustment."""
    diffs = {
        "P(y_x) - P(x,y)": t.lin({"P(y_x)": 1, "P(x,y)": -1}),
        "P(y'_x) - P(x,y')": t.lin({"P(y_x)": -1, "P(x,y')": -1}, const=1.0),
        "P(y_x') - P(x',y)": t.lin({"P(y_x')": 1, "P(x',y)": -1}),
        "P(y'_x') - P(x',y')": t.lin({"P(y_x')": -1, "P(x',y')": -1}, const=1.0),
    }
    zs = {k: _z(c) for k, c in diffs.items()}
    crit = stats.norm.ppf(0.999)
    bad = [k for k, z in zs.items() if z < -crit]
    return Check(
        "experimental_observational_consistency",
        "warn" if bad else "pass",
        {k: c.value for k, c in diffs.items()},
        threshold=f"z > {-crit:.2f}",
        message=(
            f"{bad} are significantly negative, which no causal model allows: P(y_x) is mis-estimated (for example "
            "a wrong adjustment set or hidden confounding)"
            if bad
            else "the interventional and observational terms are compatible (P(x, y) <= P(y_x) and the like)"
        ),
    )


def _monotonicity_check(t: _Terms) -> Check:
    diffs = {
        "P(y) - P(y_x')": t.lin({"P(y)": 1, "P(y_x')": -1}),
        "P(y_x) - P(y)": t.lin({"P(y_x)": 1, "P(y)": -1}),
    }
    zs = {k: _z(c) for k, c in diffs.items()}
    crit = stats.norm.ppf(0.99)
    bad = [k for k, z in zs.items() if z < -crit]
    return Check(
        "monotonicity_implications",
        "warn" if bad else "pass",
        {k: c.value for k, c in diffs.items()},
        threshold=f"z > {-crit:.2f}",
        message=(
            f"{bad} are significantly negative, which monotonicity rules out; the asserted monotonicity is doubtful"
            if bad
            else "the data agree with what monotonicity implies (P(y_x') <= P(y) <= P(y_x))"
        ),
    )


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False
