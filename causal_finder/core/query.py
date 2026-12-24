# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Queries: what is being asked, independent of how it is answered.

Every method answers ``method.fit(data).estimate(query)``, and
``SimulatedDataset.truth`` answers the same queries exactly. See Section 3.5
of docs/design.md.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Population = Literal["all", "treated", "control", "overlap"]


@dataclass(frozen=True)
class Query:
    """Base class for all queries."""

    @property
    def query_type(self) -> str:
        return type(self).__name__


@dataclass(frozen=True)
class Structure(Query):
    """The causal graph. The default query for discoverers."""


@dataclass(frozen=True)
class _Contrast(Query):
    treatment: Hashable
    outcome: Hashable
    contrast: tuple[Any, Any] = (1, 0)

    def __post_init__(self) -> None:
        if len(self.contrast) != 2:
            raise ValueError("contrast is a pair (arm, reference arm)")
        if self.contrast[0] == self.contrast[1]:
            raise ValueError("the two arms of a contrast must differ")
        object.__setattr__(self, "contrast", tuple(self.contrast))

    @property
    def arm(self) -> Any:
        return self.contrast[0]

    @property
    def reference(self) -> Any:
        return self.contrast[1]


@dataclass(frozen=True)
class ATE(_Contrast):
    """``E[Y(arm) - Y(reference)]`` over a population.

    ``population`` restricts the average: ``"all"`` (ATE), ``"treated"``
    (units observed in ``arm``: ATT) or ``"control"`` (units observed in
    ``reference``: ATC). ``"overlap"`` weights each unit by
    ``h = e_a e_b / (e_a + e_b)`` (``e(1 - e)`` for two arms), the
    overlap-weighted effect (ATO; Li, Morgan and Zaslavsky, 2018): units that
    could have gone either way count most. It is a different question from
    the ATE, for when overlap is too thin to support the ATE (AIPW and IPW
    only). ``scope="sample"`` averages over the units at hand;
    ``scope="superpopulation"`` targets the population they were drawn from.
    """

    population: Population = "all"
    scope: Literal["sample", "superpopulation"] = "sample"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.population not in ("all", "treated", "control", "overlap"):
            raise ValueError("population is 'all', 'treated', 'control' or 'overlap'")
        if self.scope not in ("sample", "superpopulation"):
            raise ValueError("scope is 'sample' or 'superpopulation'")

    @property
    def estimand(self) -> str:
        """A readable name: ``"ATE"``, ``"ATT"``, ``"ATC"`` or ``"overlap-weighted effect (ATO)"``."""
        return {"all": "ATE", "treated": "ATT", "control": "ATC", "overlap": "overlap-weighted effect (ATO)"}[
            self.population
        ]


def ATT(treatment: Hashable, outcome: Hashable, contrast: tuple = (1, 0), **kw) -> ATE:
    """The average effect on units observed in the treated arm."""
    return ATE(treatment, outcome, contrast, population="treated", **kw)


def ATC(treatment: Hashable, outcome: Hashable, contrast: tuple = (1, 0), **kw) -> ATE:
    """The average effect on units observed in the reference arm."""
    return ATE(treatment, outcome, contrast, population="control", **kw)


@dataclass(frozen=True)
class CATE(_Contrast):
    """``E[Y(arm) - Y(reference) | X]`` for the variables ``by``."""

    by: tuple[Hashable, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        by = (self.by,) if isinstance(self.by, str) else tuple(self.by)
        if not by:
            raise ValueError("CATE needs at least one variable in by=")
        object.__setattr__(self, "by", by)


@dataclass(frozen=True)
class ITE(_Contrast):
    """Each unit's own effect ``Y_i(arm) - Y_i(reference)``."""


@dataclass(frozen=True)
class Uplift(Query):
    """CATE of every arm against a control arm, for ranking and targeting."""

    treatment: Hashable
    outcome: Hashable
    arms: tuple[Any, ...] = (1,)
    control: Any = 0
    by: tuple[Hashable, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "arms", tuple(self.arms))
        object.__setattr__(self, "by", (self.by,) if isinstance(self.by, str) else tuple(self.by))
        if self.control in self.arms:
            raise ValueError("the control arm cannot also be a treatment arm")

    def contrasts(self) -> list[tuple[Any, Any]]:
        return [(a, self.control) for a in self.arms]


@dataclass(frozen=True)
class Counterfactual(Query):
    """What ``outcome`` would have been for ``units`` under ``do``.

    ``units`` are row labels of the data (``None`` means all units).
    ``evidence`` is reserved for conditioning on facts not in the data.
    """

    do: Mapping[Hashable, Any]
    outcome: Hashable | Sequence[Hashable]
    units: tuple | None = None
    evidence: Mapping[Hashable, Any] | None = None

    def __post_init__(self) -> None:
        if not self.do:
            raise ValueError("Counterfactual needs at least one intervention in do=")
        object.__setattr__(self, "do", dict(self.do))
        if self.units is not None:
            object.__setattr__(self, "units", tuple(self.units))

    def __hash__(self) -> int:  # dict field
        return hash((tuple(sorted(map(str, self.do))), str(self.outcome), self.units))

    @property
    def outcomes(self) -> tuple:
        return (self.outcome,) if isinstance(self.outcome, str) else tuple(self.outcome)


@dataclass(frozen=True)
class ProbabilityOfCausation(_Contrast):
    """Probabilities of causation for a binary outcome (Pearl, 1999; Tian and Pearl, 2000).

    With ``x`` the arm, ``x'`` the reference, ``y`` the outcome at
    ``outcome_value`` and ``y'`` the outcome at any other value:

    - ``measure="pns"`` (necessity and sufficiency): ``P(Y(x) = y, Y(x') = y')``,
      the share of units whose outcome the treatment switches on.
    - ``measure="pn"`` (necessity): ``P(Y(x') = y' | X = x, Y = y)``, among units
      treated with ``x`` that had the outcome, the share who would not have had
      it under ``x'``.
    - ``measure="ps"`` (sufficiency): ``P(Y(x) = y | X = x', Y = y')``, among
      units with ``x'`` and without the outcome, the share who would have had it
      under ``x``.

    These are not identified from data in general; estimators return bounds.
    ``scope`` is as in :class:`ATE`: the units at hand, or the population
    they were drawn from (what influence-function intervals target).
    """

    measure: Literal["pns", "pn", "ps"] = "pns"
    outcome_value: Any = 1
    scope: Literal["sample", "superpopulation"] = "sample"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.measure not in ("pns", "pn", "ps"):
            raise ValueError("measure is 'pns', 'pn' or 'ps'")
        if self.scope not in ("sample", "superpopulation"):
            raise ValueError("scope is 'sample' or 'superpopulation'")


@dataclass(frozen=True)
class SurvivalEffect(_Contrast):
    """Effect on a time-to-event outcome up to ``horizon``.

    ``measure="survival"``: ``P(T(arm) > h) - P(T(reference) > h)``.
    ``measure="rmst"``: difference in restricted mean survival time,
    ``E[min(T(arm), h)] - E[min(T(reference), h)]``.
    """

    horizon: float = 1.0
    measure: Literal["survival", "rmst", "risk"] = "survival"
    population: Population = "all"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.measure not in ("survival", "rmst", "risk"):
            raise ValueError("measure is 'survival', 'rmst' or 'risk'")


@dataclass(frozen=True)
class NetworkEffects(Query):
    """Direct, spillover, total and overall effects under a Bernoulli design.

    With each unit treated independently with probability ``saturation``
    (Hudgens and Halloran, 2008), against ``baseline`` saturation:

    - direct: ``E[Y_i(1, T_-i) - Y_i(0, T_-i)]``, others at ``saturation``
    - spillover: ``E[Y_i(0, T_-i)]`` at ``saturation`` minus at ``baseline``
    - total: ``E[Y_i(1, T_-i)]`` at ``saturation`` minus ``E[Y_i(0, T_-i)]`` at ``baseline``
    - overall: ``E[Y_i]`` at ``saturation`` minus at ``baseline``
    """

    treatment: Hashable
    outcome: Hashable
    saturation: float = 0.5
    baseline: float = 0.0
    n_draws: int = 200

    def __post_init__(self) -> None:
        for p in (self.saturation, self.baseline):
            if not 0.0 <= p <= 1.0:
                raise ValueError("saturations are probabilities")


@dataclass(frozen=True)
class Scenario(Query):
    """A named plan of interventions over time: ``{step: {variable: value}}``.

    A value holds from its step until the variable is given another value
    (``None`` releases it back to its own mechanism). A value may be a
    :class:`Ramp`, which moves the variable linearly from where it was at the
    step before to ``to`` over ``over`` steps, then holds it there.

    >>> s = Scenario("Retention push").at(3, outreach=Ramp(0.4, over=3)).at(12, outreach=None)
    >>> s.variables()
    ['outreach']
    """

    name: str
    plan: Mapping[int, Mapping[Hashable, Any]] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.name, tuple(sorted(self.plan))))

    def at(self, t: int, **values: Any) -> Scenario:
        if not values:
            raise ValueError("at() needs at least one variable=value")
        plan = {k: dict(v) for k, v in self.plan.items()}
        plan.setdefault(int(t), {}).update(values)
        return Scenario(self.name, plan)

    def variables(self) -> list:
        return sorted({k for v in self.plan.values() for k in v}, key=str)

    def without(self, variable: Hashable, name: str | None = None) -> Scenario:
        """This scenario with one variable's interventions dropped."""
        plan = {t: {k: v for k, v in vals.items() if k != variable} for t, vals in self.plan.items()}
        return Scenario(name or f"{self.name} without {variable}", {t: v for t, v in plan.items() if v})

    def __or__(self, other: Scenario) -> Scenario:
        """Both plans; the right-hand side wins where both set a variable at the same step."""
        plan = {k: dict(v) for k, v in self.plan.items()}
        for t, vals in other.plan.items():
            plan.setdefault(t, {}).update(vals)
        return Scenario(f"{self.name} + {other.name}", plan)


@dataclass(frozen=True)
class Ramp:
    """A scenario value that moves linearly to ``to`` over ``over`` steps, then holds."""

    to: float
    over: int = 1

    def __post_init__(self) -> None:
        if int(self.over) < 1:
            raise ValueError("a ramp lasts at least one step")
        object.__setattr__(self, "over", int(self.over))

    def value(self, base: Any, k: int) -> Any:
        """The value ``k`` steps after the ramp starts (``k = 0`` is its first step), from ``base``."""
        frac = min(1.0, (k + 1) / self.over)
        return np.asarray(base, dtype=float) + (self.to - np.asarray(base, dtype=float)) * frac


@dataclass(frozen=True)
class Policy(Query):
    """The best rule for giving each unit one arm, and its value.

    The objective is the mean ``outcome`` (use a net outcome such as margin
    to trade value against cost). Constraints are per unit, so a rule learned
    on one population carries to another of any size:

    - ``cost``: cost of giving one unit each arm (arms left out cost 0);
    - ``budget_per_unit``: the most the policy may spend per unit on average;
    - ``max_share``: for some arms, the largest share of units that may get it
      (for example a capacity of 5,000 offers in a list of 100,000 is 0.05).

    ``arms`` limits the arms the policy may use (``None`` means all arms seen
    in fitting); ``control`` is the arm effects are measured against and is
    always allowed, so the constraints can always be met.

    >>> q = Policy("offer", "margin", cost={"loan": 25.0}, budget_per_unit=5.0, max_share={"loan": 0.1})
    >>> q.constrained
    True
    """

    treatment: Hashable
    outcome: Hashable
    arms: tuple[Any, ...] | None = None
    control: Any = None
    cost: Mapping[Any, float] | None = None
    budget_per_unit: float | None = None
    max_share: Mapping[Any, float] | None = None

    def __post_init__(self) -> None:
        if self.arms is not None:
            object.__setattr__(self, "arms", tuple(self.arms))
            if not self.arms:
                raise ValueError("arms= lists at least one arm (or is None for all arms)")
        cost = dict(self.cost or {})
        for arm, c in cost.items():
            if not np.isfinite(c) or c < 0:
                raise ValueError(f"cost of arm {arm!r} must be a finite non-negative number")
        object.__setattr__(self, "cost", cost)
        share = dict(self.max_share or {})
        for arm, q in share.items():
            if not 0.0 <= q <= 1.0:
                raise ValueError(f"max_share of arm {arm!r} is a share between 0 and 1")
        object.__setattr__(self, "max_share", share)
        if self.budget_per_unit is not None:
            if not np.isfinite(self.budget_per_unit) or self.budget_per_unit < 0:
                raise ValueError("budget_per_unit must be a finite non-negative number")
            if not cost:
                raise ValueError("a budget needs cost= for the arms that spend it")
        if self.control is not None and self.control in share:
            raise ValueError("the control arm is always allowed; it cannot have a max_share")

    def __hash__(self) -> int:  # dict fields
        return hash((self.treatment, self.outcome, self.arms, self.control, self.budget_per_unit))

    @property
    def constrained(self) -> bool:
        return self.budget_per_unit is not None or bool(self.max_share)


@dataclass(frozen=True)
class CampaignEffects(Query):
    """The effects a factorial campaign test answers (docs/design.md, Section 10).

    For each selection arm, the campaign effect (ITT, and CACE when contact
    is recorded); for each other arm against the reference arm, the model
    effect (the interaction); and, labelled as descriptive, the difference
    between selected populations. ``outcome`` defaults to the data's outcome.
    """

    outcome: Hashable | None = None


@dataclass(frozen=True)
class ABEffects(Query):
    """The effect of being assigned to each variant of an A/B test, on each of its metrics (docs/design.md, 10.13)."""
