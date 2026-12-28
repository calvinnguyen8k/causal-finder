# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Planning a campaign test before it runs: power, minimum detectable effect (MDE) and sample size.

See docs/design.md, Section 10.9, and docs/experiments.md. A
:class:`CampaignPlan` states the sizes and the assumptions (base rate or
standard deviation, assumed effects, holdout share, contamination,
non-delivery, variance explained by pre-period covariates); :func:`power`
answers, for each campaign effect and for the model effect
``(B4 - B3) - (B2 - B1)``, how likely the test is to detect it, the smallest
effect it can detect, and how many customers it would need.

The test planned for is the one :class:`~causal_finder.experiments.CampaignEstimator`
runs on the ITT: a Wald z-test with unpooled (HC2) variances. For arm ``a``
with ``n_a`` customers, holdout share ``h_a``, holdout mean ``mu_a0`` and ITT
``tau_a``::

    Var(tau_a) = deff * (1 - R2_a) * (v_a0 / (n_a h_a) + v_a1 / (n_a (1 - h_a)))

with ``v = mu (1 - mu)`` for a binary outcome (``mu_a1 = mu_a0 + tau_a``) and
``v = sd^2`` for a continuous one. The model effect's variance is the sum of
the two arms' variances (independent samples).

With ``estimand="rollout"`` the planned test is the estimator's interval for
the rollout effect (Section 10.12), which spans a range of responses of the
contacted holdouts. The test finds an effect when the whole interval is on
one side of zero, so its power is that of the least favourable end of the range.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..core.campaign import FactorialCampaign
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import LinearRegression, design_matrix
from ..core.random import RandomState, check_random_state, spawn
from ..core.result import Assumption, Check, Diagnostics, Status
from ._power_math import check_alternative, z_for_power, z_power
from ._rollout import check_response, rollout_value
from ._spending import careful, even, levels, stopping

_PER_ARM = ("holdout_share", "baseline", "sd", "effect", "lift", "contamination", "non_delivery", "r2")


def _per_arm(value: Any, arm: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        if arm not in value:
            raise ValueError(f"{name} has no value for arm {arm!r}")
        return value[arm]
    return value


@dataclass(frozen=True)
class CampaignPlan:
    """Sizes and assumptions of a campaign test that has not run yet.

    Every per-arm setting takes one value for all arms or a ``{arm: value}``
    mapping.

    Parameters
    ----------
    arms : mapping
        Customers per selection arm, for example ``{"rule": 20_000, "model": 20_000}``.
        One arm plans a plain A/B test (holdout versus campaign).
    holdout_share : float or mapping
        Planned share of holdouts within each arm.
    outcome : "binary" or "continuous"
    baseline : float or mapping
        Mean outcome of the holdout group (a rate for a binary outcome).
    sd : float or mapping, optional
        Standard deviation of a continuous outcome (taken as equal in
        holdout and campaign groups).
    effect : float or mapping, optional
        Assumed campaign effect per arm, as an absolute difference
        (percentage points as a fraction for a rate: 0.01 is one point).
        On the ITT scale, or on the contact scale with ``effect_scale="contact"``.
    lift : float or mapping, optional
        The assumed effect relative to ``baseline`` instead (0.2 is +20%).
        Give ``effect`` or ``lift``, not both; with neither, every effect is 0.
    effect_scale : "itt" or "contact"
        ``"contact"``: ``effect`` is the effect of actual contact on
        compliers; the ITT is that times the complier share
        ``1 - non_delivery - contamination`` (assumes exclusion and
        monotonicity, Section 10.3).
    contamination, non_delivery : float or mapping
        Expected share of holdouts contacted anyway, and of campaign
        customers never reached.
    r2 : float or mapping
        Share of the outcome's variance explained by pre-period covariates,
        out of sample (see :meth:`from_history`); the analysis must then
        adjust for them (``CampaignEstimator(adjust="lin")``).
    design_effect : float
        Variance inflation from clustering (customers in several waves,
        households): ``1 + (m - 1) * icc`` for clusters of size ``m``.
    reference_arm : optional
        The arm the model effect is measured against. Default: the first arm.
    """

    arms: Mapping[Any, float]
    holdout_share: float | Mapping = 0.1
    outcome: str = "binary"
    baseline: float | Mapping | None = None
    sd: float | Mapping | None = None
    effect: float | Mapping | None = None
    lift: float | Mapping | None = None
    effect_scale: str = "itt"
    contamination: float | Mapping = 0.0
    non_delivery: float | Mapping = 0.0
    r2: float | Mapping = 0.0
    design_effect: float = 1.0
    reference_arm: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.arms, Mapping) or not self.arms:
            raise ValueError("arms is a non-empty mapping {arm: customers}")
        object.__setattr__(self, "arms", dict(self.arms))
        for k in _PER_ARM:
            v = getattr(self, k)
            if isinstance(v, Mapping):
                object.__setattr__(self, k, dict(v))
        if self.outcome not in ("binary", "continuous"):
            raise ValueError("outcome is 'binary' or 'continuous'")
        if self.effect_scale not in ("itt", "contact"):
            raise ValueError("effect_scale is 'itt' or 'contact'")
        if self.baseline is None:
            raise ValueError("baseline (the holdout mean) is needed")
        if self.effect is not None and self.lift is not None:
            raise ValueError("give effect or lift, not both")
        if self.reference_arm is not None and self.reference_arm not in self.arms:
            raise ValueError(f"reference arm {self.reference_arm!r} is not one of the arms")
        if not self.design_effect > 0:
            raise ValueError("design_effect must be positive")
        if self.outcome == "continuous" and self.sd is None:
            raise ValueError("a continuous outcome needs sd")
        for arm, n in self.arms.items():
            if not n > 0:
                raise ValueError(f"arm {arm!r} needs a positive number of customers")
            h = self.get("holdout_share", arm)
            if not 0 < h < 1:
                raise ValueError("holdout_share must be between 0 and 1")
            mu = self.get("baseline", arm)
            if self.outcome == "binary" and not 0 < mu < 1:
                raise ValueError("a binary outcome's baseline must be between 0 and 1")
            if self.outcome == "continuous" and not self.get("sd", arm) > 0:
                raise ValueError("sd must be positive")
            c, nd = self.get("contamination", arm), self.get("non_delivery", arm)
            if not (0 <= c < 1 and 0 <= nd < 1 and c + nd < 1):
                raise ValueError("contamination and non_delivery must be in [0, 1) and sum to less than 1")
            if not 0 <= self.get("r2", arm) < 1:
                raise ValueError("r2 must be in [0, 1)")

    # ------------------------------------------------------------------ accessors
    def get(self, name: str, arm: Any) -> Any:
        """The value of a per-arm setting for one arm."""
        return _per_arm(getattr(self, name), arm, name)

    @property
    def arm_names(self) -> list:
        """The arms, reference first."""
        ref = self.reference
        return [ref] + [a for a in self.arms if a != ref]

    @property
    def reference(self) -> Any:
        return self.reference_arm if self.reference_arm is not None else next(iter(self.arms))

    @property
    def total(self) -> float:
        return float(sum(self.arms.values()))

    def complier_share(self, arm: Any) -> float:
        """``1 - non_delivery - contamination``: how much assignment moves contact."""
        return 1.0 - self.get("non_delivery", arm) - self.get("contamination", arm)

    def itt(self, arm: Any) -> float:
        """The assumed ITT (campaign minus holdout mean) of one arm."""
        if self.effect is not None:
            e = float(self.get("effect", arm))
        elif self.lift is not None:
            e = float(self.get("lift", arm)) * float(self.get("baseline", arm))
        else:
            e = 0.0
        return e * self.complier_share(arm) if self.effect_scale == "contact" else e

    def scaled(self, factor: float) -> CampaignPlan:
        """The same plan with every arm's size multiplied by ``factor``."""
        return dataclasses.replace(self, arms={a: n * factor for a, n in self.arms.items()})

    def arm_variance(self, arm: Any, itt: float | None = None) -> float:
        """Sampling variance of the arm's ITT estimate (with ITT ``itt``; default the assumed one)."""
        return sum(self._mean_variances(arm, self.itt(arm) if itt is None else itt))

    def _mean_variances(self, arm: Any, tau: float) -> tuple[float, float]:
        """Sampling variances of the holdout and the campaign mean."""
        n, h = float(self.arms[arm]), float(self.get("holdout_share", arm))
        mu0 = float(self.get("baseline", arm))
        if self.outcome == "binary":
            mu1 = mu0 + tau
            if not 0 <= mu1 <= 1:
                return float("nan"), float("nan")
            v0, v1 = mu0 * (1 - mu0), mu1 * (1 - mu1)
        else:
            v0 = v1 = float(self.get("sd", arm)) ** 2
        scale = self.design_effect * (1 - float(self.get("r2", arm)))
        return scale * v0 / (n * h), scale * v1 / (n * (1 - h))

    # ------------------------------------------------------------------ from data
    @classmethod
    def from_history(
        cls,
        history: CausalData,
        arms: Mapping[Any, float],
        design: FactorialCampaign | None = None,
        n_folds: int = 5,
        random_state: RandomState = 0,
        ratio: tuple[Hashable, Hashable] | None = None,
        **kwargs: Any,
    ) -> CampaignPlan:
        """A plan whose baseline, standard deviation and ``r2`` come from earlier data.

        ``history`` holds a comparable earlier period without the campaign
        (or an earlier test's holdouts): its ``outcome`` is the outcome to
        plan for, its ``covariates`` the pre-period covariates the analysis
        will adjust for. With a ``design`` whose ``selection`` column is in
        ``history``, each arm's numbers come from its own rows; otherwise
        all rows serve every arm.

        ``r2`` is cross-fitted (``n_folds`` folds, a linear regression as in
        ``adjust="lin"``): each customer's prediction comes from a model that
        did not see them. In-sample R-squared overstates the gain.

        ``ratio=(numerator, denominator)`` plans for the ratio of the two
        columns' totals, such as fees per transaction, instead of an
        ``outcome`` (analyse with :class:`~causal_finder.experiments.Ratio`).
        The standard deviation is that of each customer's contribution to the
        ratio, ``(numerator - ratio * denominator) / mean(denominator)``.

        Other keywords (``holdout_share``, ``effect``, ``lift``,
        ``contamination``, ...) go to the plan.
        """
        frame = history.frame
        skip = set(design.columns()) if design is not None else set()
        if ratio is not None:
            if history.unit is not None and frame[history.unit].duplicated().any():
                raise ValueError(
                    f"{history.unit!r} repeats: a ratio is planned per customer, so sum the rows of each first"
                )
            y_all, binary = frame[list(ratio)].to_numpy(dtype=float), False
            skip |= set(ratio)
        elif history.outcome is None:
            raise ValueError("history needs an outcome= role, or give ratio=")
        else:
            y_all = frame[history.outcome].to_numpy(dtype=float)
            binary = set(np.unique(y_all)) <= {0.0, 1.0}
        covs = [c for c in history.covariates if c not in skip]
        X_all, _ = design_matrix(history, covs)
        by_arm = design is not None and design.selection in frame.columns
        sel = frame[design.selection].to_numpy() if by_arm else None
        baseline, sd, r2 = {}, {}, {}
        rng = check_random_state(random_state)
        for arm in arms:
            rows = (sel == arm) if by_arm else np.ones(len(frame), dtype=bool)
            if rows.sum() < max(2 * n_folds, 10):
                raise ValueError(f"history has too few rows for arm {arm!r}")
            y, X = y_all[rows], X_all[rows]
            if ratio is not None:
                num, den = y.T
                if not den.mean() > 0:
                    raise ValueError(f"the total of {ratio[1]!r} must be positive")
                baseline[arm] = float(num.mean() / den.mean())
                y = (num - baseline[arm] * den) / den.mean()
            else:
                baseline[arm] = float(y.mean())
            sd[arm] = float(y.std(ddof=1))
            r2[arm] = _cross_fitted_r2(X, y, n_folds, rng)
        kwargs.setdefault("outcome", "binary" if binary else "continuous")
        if kwargs["outcome"] == "continuous":
            kwargs.setdefault("sd", sd)
        kwargs.setdefault("baseline", baseline)
        kwargs.setdefault("r2", r2)
        return cls(arms=arms, **kwargs)


def _cross_fitted_r2(X: np.ndarray, y: np.ndarray, n_folds: int, rng: np.random.Generator) -> float:
    if X.shape[1] == 0 or y.var() == 0:
        return 0.0
    n = len(y)
    fold_of = np.empty(n, dtype=int)
    fold_of[rng.permutation(n)] = np.arange(n) % n_folds
    folds = [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in range(n_folds)]
    pred, _ = predict_out_of_fold(LinearRegression(), X, y, folds, proba=False)
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(min(max(r2, 0.0), 0.99))


# ---------------------------------------------------------------------- the quantities
@dataclass(frozen=True)
class _Quantity:
    name: str
    kind: str  # "arm", "pooled" or "model"
    arm: Any = None

    def value(self, plan: CampaignPlan, taus: Mapping) -> tuple[float, float]:
        """(effect, variance) for given per-arm ITTs."""
        if self.kind == "arm":
            return taus[self.arm], plan.arm_variance(self.arm, taus[self.arm])
        if self.kind == "pooled":
            w = {a: n / plan.total for a, n in plan.arms.items()}
            est = sum(w[a] * taus[a] for a in plan.arms)
            var = sum(w[a] ** 2 * plan.arm_variance(a, taus[a]) for a in plan.arms)
            return est, var
        ref = plan.reference
        return taus[self.arm] - taus[ref], plan.arm_variance(self.arm, taus[self.arm]) + plan.arm_variance(
            ref, taus[ref]
        )

    def shifted(self, plan: CampaignPlan, taus: Mapping, t: float) -> dict:
        """Per-arm ITTs at which this quantity equals ``t`` (the other arms kept as assumed)."""
        out = dict(taus)
        if self.kind == "arm":
            out[self.arm] = t
        elif self.kind == "pooled":
            out = {a: t for a in plan.arms}
        else:
            out[self.arm] = taus[plan.reference] + t
        return out

    def complier_share(self, plan: CampaignPlan) -> float:
        arms = (
            [self.arm]
            if self.kind == "arm"
            else list(plan.arms)
            if self.kind == "pooled"
            else [
                self.arm,
                plan.reference,
            ]
        )
        k = {round(plan.complier_share(a), 12) for a in arms}
        return float(k.pop()) if len(k) == 1 else float("nan")


def _quantities(plan: CampaignPlan) -> list[_Quantity]:
    names = plan.arm_names
    out = [_Quantity(f"campaign effect ({a}), ITT", "arm", a) for a in names]
    if len(names) > 1:
        out.append(_Quantity("campaign effect (pooled), ITT", "pooled"))
        ref = names[0]
        out += [_Quantity(f"model effect ({a} - {ref}), ITT", "model", a) for a in names[1:]]
    return out


# ---------------------------------------------------------------------- results
@dataclass(frozen=True)
class PowerResult:
    """Power, MDE and required size of each quantity of a planned campaign test.

    ``table()`` has one row per quantity (campaign effect per arm, pooled
    over arms, model effect) with columns ``effect`` (the assumed ITT),
    ``se``, ``power``, ``mde`` (smallest ITT detectable with
    ``target_power``), ``mde_contact`` (the same on the contact scale, MDE
    divided by the complier share; empty when the arms' complier shares
    differ), ``n_required`` (customers over all arms for ``target_power``,
    arms scaled together) and ``size_factor`` (``n_required`` over the
    planned total). With ``method="simulate"`` the ``power`` column is the share of
    simulated tests that rejected, ``power_se`` its Monte Carlo error and
    ``power_analytic`` the formula's value.

    With ``estimand="rollout"`` the effects and MDEs are rollout effects, with
    the contacted holdouts responding like the others, and ``mde_floor``
    replaces ``mde_contact``: the smallest effect a test of **any** size could
    confirm at the planned leak rates, because the response of the contacted
    holdouts stays unknown. There is no pooled row.

    With ``looks`` there are five more columns, for each arm by itself:
    ``power_looks`` and ``n_required_looks`` (the chance to find the assumed
    effect at any look, and the customers it needs), ``length_if_effect`` and
    ``length_if_none`` (the average share of the planned customers whose
    outcomes are used until the test stops, if the assumed effect is true and
    if there is none) and ``length_if_none_declared`` (the latter, if the
    size of the assumed effect is declared as the metric's ``smallest_effect``).

    With a ``margin`` (a guardrail), ``power`` is the chance that the guardrail
    holds, ``margin_needed`` replaces the MDE columns: the smallest margin this
    test would show to hold with ``target_power``. There is one row per arm.
    """

    plan: CampaignPlan
    estimate: pd.DataFrame
    alpha: float
    target_power: float
    alternative: str
    method: str
    diagnostics: Diagnostics = field(default_factory=Diagnostics)
    assumptions: tuple[Assumption, ...] = ()
    estimand: str = "itt"
    leaked_response: dict | None = None
    margin: float | None = None
    better: str = "higher"
    looks: int | None = None

    def table(self) -> pd.DataFrame:
        return self.estimate

    def row(self, name: str) -> pd.Series:
        return self.estimate.loc[name]

    def summary(self) -> str:
        test = self.alternative if self.margin is None else f"guardrail with margin {self.margin:g}"
        lines = [
            f"PowerResult ({self.estimand}, {self.method}, alpha = {self.alpha}, {test}, "
            f"target {self.target_power:.0%})"
        ]
        for name, r in self.estimate.iterrows():
            needs = f"needs {r['n_required']:,.0f} customers" if np.isfinite(r["n_required"]) else "no size is enough"
            finds = f"MDE {r['mde']:.4g}" if self.margin is None else f"margin needed {r['margin_needed']:.4g}"
            lines.append(f"  {name}: effect {r['effect']:.4g}, power {r['power']:.1%}, {finds}, {needs}")
            if self.looks is not None and np.isfinite(r["power_looks"]):
                lines.append(
                    f"    with {self.looks} looks: power {r['power_looks']:.1%}, needs {r['n_required_looks']:,.0f} "
                    f"customers, uses {r['length_if_effect']:.0%} of the test on average if the effect is real"
                )
        for c in self.diagnostics:
            lines.append(f"  [{c.status.value}] {c.name}: {c.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "type": "PowerResult",
            "plan": {k: _jsonable(v) for k, v in dataclasses.asdict(self.plan).items()},
            "alpha": self.alpha,
            "target_power": self.target_power,
            "alternative": self.alternative,
            "method": self.method,
            "estimand": self.estimand,
            "leaked_response": _jsonable(self.leaked_response),
            "margin": self.margin,
            "better": self.better,
            "looks": self.looks,
            "table": _jsonable(self.estimate.reset_index().to_dict(orient="records")),
            "diagnostics": [c.to_dict() for c in self.diagnostics],
            "assumptions": [vars(a) for a in self.assumptions],
        }


def _jsonable(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


# ---------------------------------------------------------------------- solving
def _direction(effect: float, alternative: str) -> float:
    if alternative == "larger":
        return 1.0
    if alternative == "smaller":
        return -1.0
    return -1.0 if effect < 0 else 1.0


def _t_max(plan: CampaignPlan, q: _Quantity, taus: Mapping, sign: float) -> float:
    """The largest |t| at which every affected arm's campaign mean stays a valid rate."""
    if plan.outcome == "continuous":
        return float("inf")
    if q.kind == "arm":
        arms_base = {q.arm: 0.0}
    elif q.kind == "pooled":
        arms_base = {a: 0.0 for a in plan.arms}
    else:
        arms_base = {q.arm: taus[plan.reference]}
    bound = float("inf")
    for a, b in arms_base.items():
        mu0 = float(plan.get("baseline", a))
        room = (1 - mu0 - b) if sign > 0 else (mu0 + b)
        bound = min(bound, room)
    return max(bound, 0.0) * (1 - 1e-9)


def _mde(plan, q, taus, alpha, target, alternative) -> float:
    est0, _ = q.value(plan, taus)
    sign = _direction(est0, alternative)

    def gap(t):
        est, var = q.value(plan, q.shifted(plan, taus, sign * t))
        return z_power(est / math.sqrt(var), alpha, alternative) - target if var > 0 else -1.0

    hi = _t_max(plan, q, taus, sign)
    if math.isinf(hi):
        _, var0 = q.value(plan, q.shifted(plan, taus, 0.0))
        hi = (abs(z_for_power(target, alpha, alternative)) + 1) * math.sqrt(var0)
        for _ in range(60):
            if gap(hi) > 0:
                break
            hi *= 2
    if hi <= 0 or not gap(hi) > 0:
        return float("nan")
    return float(sign * optimize.brentq(gap, 0.0, hi, xtol=1e-14, rtol=1e-12))


def _scale_needed(est: float, var: float, alpha: float, target: float, alternative: str) -> float:
    """Factor k on every arm's size with power(est, var / k) = target."""
    if not est or not np.isfinite(var) or var <= 0:
        return float("inf")
    x_needed = z_for_power(target, alpha, alternative)
    if alternative != "two-sided":
        if np.sign(x_needed) != np.sign(est):
            return float("inf")
        return float((x_needed / est) ** 2 * var)
    # two-sided: power depends on |x| only, and x grows with sqrt(k)
    return float((x_needed / abs(est)) ** 2 * var)


def _table(plan: CampaignPlan, alpha: float, target: float, alternative: str) -> pd.DataFrame:
    taus = {a: plan.itt(a) for a in plan.arms}
    rows = []
    for q in _quantities(plan):
        est, var = q.value(plan, taus)
        se = math.sqrt(var) if var >= 0 else float("nan")
        pw = z_power(est / se, alpha, alternative) if se > 0 else float("nan")
        mde = _mde(plan, q, taus, alpha, target, alternative)
        k = _scale_needed(est, var, alpha, target, alternative)
        kappa = q.complier_share(plan)
        rows.append(
            {
                "quantity": q.name,
                "effect": est,
                "se": se,
                "power": pw,
                "mde": mde,
                "mde_contact": mde / kappa if kappa > 0 else float("nan"),
                "n_required": float(sum(math.ceil(n * k) for n in plan.arms.values())) if np.isfinite(k) else np.inf,
                "size_factor": k,
            }
        )
    return pd.DataFrame(rows).set_index("quantity")


def _guardrail_errors(plan: CampaignPlan, arm: Any, margin: float, better: str) -> tuple[float, float]:
    """Standard error of the arm's ITT, and the one that ``ABTest`` tests a guardrail with.

    For a 0/1 metric each group gets at least the spread it would have if the
    harm were exactly the margin, given the other group's rate.
    """
    tau, h = plan.itt(arm), float(plan.get("holdout_share", arm))
    v0, v1 = plan._mean_variances(arm, tau)
    se = math.sqrt(v0 + v1)
    if plan.outcome == "binary":
        mu0, harm = float(plan.get("baseline", arm)), margin if better == "lower" else -margin

        def campaign_variance(rate: float) -> float:
            return plan._mean_variances(arm, min(max(rate, 0.0), 1.0) - mu0)[1]

        v1 = max(v1, campaign_variance(mu0 + harm))
        v0 = max(v0, campaign_variance(mu0 + tau - harm) * (1 - h) / h)
    return se, math.sqrt(v0 + v1)


def _margin_table(plan: CampaignPlan, margin: float, better: str, alpha: float, target: float) -> pd.DataFrame:
    """The chance that each arm's guardrail holds: a one-sided test that the distance to the margin is positive."""
    sign = 1.0 if better == "higher" else -1.0
    z, z_target = stats.norm.ppf([1 - alpha / 2, target])
    rows = []
    for q in _quantities(plan):
        if q.kind != "arm":
            continue
        tau = plan.itt(q.arm)
        distance = sign * tau + margin
        se, tested = _guardrail_errors(plan, q.arm, margin, better)
        reach = z * tested + z_target * se  # the distance found with the target power
        k = (reach / distance) ** 2 if distance > 0 and reach > 0 else np.inf
        needed = reach - sign * tau
        for _ in range(200):  # a larger margin comes with a larger tested error
            needed = z * _guardrail_errors(plan, q.arm, max(needed, 0.0), better)[1] + z_target * se - sign * tau
        rows.append(
            {
                "quantity": q.name,
                "effect": tau,
                "se": se,
                "power": float(stats.norm.cdf((distance - z * tested) / se)) if se > 0 else float("nan"),
                "margin_needed": needed,
                "n_required": float(sum(math.ceil(n * k) for n in plan.arms.values())) if np.isfinite(k) else np.inf,
                "size_factor": k,
            }
        )
    return pd.DataFrame(rows).set_index("quantity")


# ---------------------------------------------------------------------- looking at a running test
@functools.lru_cache(maxsize=64)
def _look_limits(looks: int, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shares of the test at equally spaced looks, and the z-values of ``ABTest.monitor`` for good and bad news."""
    shares = np.arange(1, looks + 1) / looks
    good, bad = (stats.norm.isf(levels(shares, shares, spend, alpha / 2)) for spend in (careful, even))
    return shares, good, -bad


def _looks_power(x: float, looks: int, alpha: float) -> float:
    return min(1.0, float(stopping(*_look_limits(looks, alpha), x)[0].sum()))  # 1 + 1e-7 is a rounding error


@functools.lru_cache(maxsize=64)
def _x_needed(target: float, looks: int, alpha: float) -> float:
    """The effect in standard errors, at the end of the test, that is found with probability ``target``."""
    start = float(stats.norm.isf(alpha / 2) + stats.norm.ppf(target))  # with a single look
    return float(optimize.brentq(lambda x: _looks_power(x, looks, alpha) - target, start - 0.01, start + 5))


def _looks_table(plan: CampaignPlan, alpha: float, target: float, looks: int) -> pd.DataFrame:
    """What ``ABTest.monitor`` does to each arm's test, with one primary metric and equally spaced looks."""
    shares, good, bad = _look_limits(looks, alpha)

    def length(x: float, bad: np.ndarray) -> float:
        stops = np.sum(stopping(shares, good, bad, x), axis=0)
        return float(stops @ shares + 1 - stops.sum())

    rows = {}
    for q in _quantities(plan):
        if q.kind != "arm":
            continue
        tau = plan.itt(q.arm)
        row = dict.fromkeys(_LOOKS_COLUMNS, np.nan) | {"length_if_none": length(0.0, bad)}
        x = abs(tau) / math.sqrt(plan.arm_variance(q.arm))
        if x > 0:  # not without an assumed effect, or with one that makes the rate impossible
            k = (_x_needed(target, looks, alpha) / x) ** 2
            row["power_looks"] = _looks_power(x, looks, alpha)
            row["n_required_looks"] = float(sum(math.ceil(n * k) for n in plan.arms.values()))
            row["length_if_effect"] = length(x, bad)
            # "too small" is tested like a guardrail against an improvement by the assumed effect
            useless = dataclasses.replace(plan, effect=0.0, lift=None)
            se, tested = _guardrail_errors(useless, q.arm, abs(tau), "lower" if tau > 0 else "higher")
            too_small = (abs(tau) * np.sqrt(shares) - good * tested) / se
            row["length_if_none_declared"] = length(0.0, np.maximum(bad, too_small))
        rows[q.name] = row
    return pd.DataFrame.from_dict(rows, orient="index", columns=_LOOKS_COLUMNS)


_LOOKS_COLUMNS = ["power_looks", "n_required_looks", "length_if_effect", "length_if_none", "length_if_none_declared"]


# ---------------------------------------------------------------------- the rollout effect
class _RolloutPlan:
    """What the estimator's rollout interval should look like on data from the plan.

    Each arm is at one of the two ends of its response range; the interval
    excludes zero only if it does so at every pair of ends.
    """

    def __init__(self, plan: CampaignPlan, response: Mapping, alpha: float, target: float, alternative: str) -> None:
        self.plan, self.response, self.alternative = plan, response, alternative
        self.tail = alpha / 2 if alternative == "two-sided" else alpha
        self.x_needed = z_for_power(target, self.tail, "larger")
        self.target = target

    def factor(self, arm: Any, r: float) -> float:
        """Rollout effect over ITT, if the contacted holdouts' response is ``r``."""
        return 1 + r * float(self.plan.get("contamination", arm)) / self.plan.complier_share(arm)

    def arm(self, arm: Any, itt: float, r: float) -> tuple[float, float]:
        """Mean and variance of the arm's rollout estimate at response ``r``.

        The covariance of outcome and contact is that of customers with the
        same base rate and the same effect of contact.
        """
        plan = self.plan
        n, h = float(plan.arms[arm]), float(plan.get("holdout_share", arm))
        p0, p1 = float(plan.get("contamination", arm)), 1 - float(plan.get("non_delivery", arm))
        deff, contact_effect = plan.design_effect, itt / (p1 - p0)
        y0, y1 = plan._mean_variances(arm, itt)
        d0, d1 = deff * p0 * (1 - p0) / (n * h), deff * p1 * (1 - p1) / (n * (1 - h))
        # no covariance can exceed the two standard deviations' product, whatever effect is tried
        c0, c1 = (np.clip(d * contact_effect, -math.sqrt(d * y), math.sqrt(d * y)) for d, y in ((d0, y0), (d1, y1)))
        V = np.array([[y0 + y1, c1, -c0], [c1, d1, 0.0], [-c0, 0.0, d0]])
        est, grad = rollout_value(*zip((itt, p1, p0), np.eye(3), strict=True), r)
        return est, float(grad @ V @ grad)

    def ends(self, arm: Any, ref: Any, taus: Mapping) -> list[tuple[float, float]]:
        """Mean and standard error of the estimate at every pair of ends."""
        out = []
        for r in self.response[arm]:
            e, v = self.arm(arm, taus[arm], r)
            if ref is None:
                out.append((e, math.sqrt(v)))
                continue
            for r0 in self.response[ref]:
                e0, v0 = self.arm(ref, taus[ref], r0)
                out.append((e - e0, math.sqrt(v + v0)))
        return out

    def one_side(self, arm: Any, ref: Any, taus: Mapping, sign: float) -> float:
        """Probability that the whole interval is above (``sign=1``) or below (``-1``) zero."""
        x = [sign * e / se if se > 0 else float("nan") for e, se in self.ends(arm, ref, taus)]
        return min(z_power(v, self.tail, "larger") for v in x) if np.isfinite(x).all() else float("nan")

    def power(self, arm: Any, ref: Any, taus: Mapping) -> float:
        signs = {"larger": (1.0,), "smaller": (-1.0,), "two-sided": (1.0, -1.0)}[self.alternative]
        return sum(self.one_side(arm, ref, taus, s) for s in signs)

    def value(self, arm: Any, ref: Any, taus: Mapping) -> tuple[float, float]:
        """The rollout effect if the contacted holdouts respond like the others, and its standard error."""
        e, v = self.arm(arm, taus[arm], 1.0)
        e0, v0 = self.arm(ref, taus[ref], 1.0) if ref is not None else (0.0, 0.0)
        return e - e0, math.sqrt(v + v0)

    def floor(self, arm: Any, ref: Any, taus: Mapping, sign: float) -> tuple[float, float]:
        """The ITT of ``arm`` that a test of any size could just tell from the reference, and that rollout effect."""
        if ref is None:
            return 0.0, 0.0
        least = max(sign * taus[ref] * self.factor(ref, r) for r in self.response[ref])
        factors = [self.factor(arm, r) for r in self.response[arm]]
        if min(factors) <= 0:
            return float("nan"), float("nan")
        itt = sign * least / (min(factors) if least > 0 else max(factors))
        return itt, itt * self.factor(arm, 1.0) - taus[ref] * self.factor(ref, 1.0)

    def mde(self, arm: Any, ref: Any, taus: Mapping, sign: float) -> float:
        """The smallest rollout effect found with the target power, the reference arm as assumed."""
        start, _ = self.floor(arm, ref, taus, sign)
        mu0 = float(self.plan.get("baseline", arm))
        if not np.isfinite(start):
            return float("nan")

        def gap(itt):
            return self.one_side(arm, ref, dict(taus) | {arm: itt}, sign) - self.target

        if self.plan.outcome == "binary":
            end = (1 - mu0) * (1 - 1e-9) if sign > 0 else -mu0 * (1 - 1e-9)
        else:
            step = (abs(self.x_needed) + 1) * math.sqrt(self.plan.arm_variance(arm, 0.0))
            end = start + sign * step
            for _ in range(60):
                if gap(end) > 0:
                    break
                step *= 2
                end = start + sign * step
        if sign * (end - start) <= 0 or not gap(end) > 0:
            return float("nan")
        # at the floor one end of the range has mean zero, so its power is below any target above alpha
        itt = float(optimize.brentq(gap, start, end, xtol=1e-14, rtol=1e-12)) if gap(start) < 0 else start
        return self.value(arm, ref, dict(taus) | {arm: itt})[0]

    def scale_needed(self, arm: Any, ref: Any, taus: Mapping, sign: float) -> float:
        """Factor on every arm's size that gives the target power; infinite if no size does."""
        x = [sign * e / se for e, se in self.ends(arm, ref, taus)]
        return float((self.x_needed / min(x)) ** 2) if min(x) > 0 else float("inf")

    def table(self) -> pd.DataFrame:
        plan, taus = self.plan, {a: self.plan.itt(a) for a in self.plan.arms}
        names, rows = plan.arm_names, []
        pairs = [(f"campaign effect ({a}), rollout", a, None) for a in names]
        pairs += [(f"model effect ({a} - {names[0]}), rollout", a, names[0]) for a in names[1:]]
        for name, arm, ref in pairs:
            est, se = self.value(arm, ref, taus)
            sign = _direction(est, self.alternative)
            k = self.scale_needed(arm, ref, taus, sign)
            rows.append(
                {
                    "quantity": name,
                    "effect": est,
                    "se": se,
                    "power": self.power(arm, ref, taus),
                    "mde": self.mde(arm, ref, taus, sign),
                    "mde_floor": self.floor(arm, ref, taus, sign)[1],
                    "n_required": float(sum(math.ceil(n * k) for n in plan.arms.values()))
                    if np.isfinite(k)
                    else np.inf,
                    "size_factor": k,
                }
            )
        return pd.DataFrame(rows).set_index("quantity")


# ---------------------------------------------------------------------- public functions
def power(
    plan: CampaignPlan,
    alpha: float = 0.05,
    target_power: float = 0.8,
    alternative: str = "two-sided",
    method: str = "analytic",
    n_sims: int = 500,
    random_state: RandomState = None,
    estimand: str = "itt",
    leaked_response: Any = (0.0, 2.0),
    margin: float | None = None,
    better: str = "higher",
    looks: int | None = None,
) -> PowerResult:
    """Power, MDE and required sample size for every quantity of a planned campaign test.

    Parameters
    ----------
    plan : CampaignPlan
    alpha : float
        Significance level of each test (lower it yourself when several
        quantities are tested together).
    target_power : float
        Power at which the MDE and the required size are given.
    alternative : "two-sided", "larger" or "smaller"
        ``"smaller"`` for an outcome the campaign should lower (churn).
    method : "analytic" or "simulate"
        ``"simulate"`` draws ``n_sims`` tests from the plan (binary or normal
        outcomes, a covariate with the plan's ``r2``, contamination and
        non-delivery), runs :class:`~causal_finder.experiments.CampaignEstimator`
        on each and reports the share that rejected. Use it for rare
        outcomes or small cells, where the normal approximation is poor.
        MDE and required size stay analytic.
    estimand : "itt" or "rollout"
        ``"rollout"`` plans for the estimator's rollout interval: what the
        campaign adds, as delivered, against contacting nobody, when some
        holdouts are contacted anyway (the plan's ``contamination``). The
        assumed ``effect`` keeps its meaning (``effect_scale``).
    leaked_response : (low, high) or mapping per arm
        For ``"rollout"``: the range that the analysis will allow for the
        contacted holdouts' response, relative to the others', as in
        :class:`~causal_finder.experiments.CampaignEstimator`.
    margin : float, optional
        Plans for a guardrail of :class:`~causal_finder.experiments.ABTest`:
        the chance to show that any harm is smaller than ``margin`` (an
        absolute difference), one-sided at ``alpha / 2``. The plan's
        ``effect`` is what you expect the variant to do to the guardrail
        metric, usually nothing. A yes/no metric is taken to be a True/False
        column: with 0 and 1, ``ABTest`` cannot tell "no events" from an
        amount of zero, and says "unclear" if nobody has the event.
    better : "higher" or "lower"
        With ``margin``: which direction is good for the guardrail metric.
    looks : int, optional
        Also plans for :meth:`ABTest.monitor <causal_finder.experiments.ABTest.monitor>`
        with this many equally spaced looks, the last at the planned end, such
        as 28 for four weeks of daily looks. The assumed effect counts as an
        improvement, whatever its sign. Calculated, not simulated, for one
        variant and one primary metric. If there are more, divide ``alpha`` by
        their number for the power and the customers needed; the average
        lengths are then too short, because every metric has to be too small.
    """
    check_alternative(alternative)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if method not in ("analytic", "simulate"):
        raise ValueError("method is 'analytic' or 'simulate'")
    if not 0 < target_power < 1:
        raise ValueError("target_power must be between 0 and 1")
    if estimand not in ("itt", "rollout"):
        raise ValueError("estimand is 'itt' or 'rollout'")
    if better not in ("higher", "lower"):
        raise ValueError('better is "higher" or "lower"')
    if margin is not None:
        if not (np.isfinite(margin) and margin > 0):
            raise ValueError("margin is a positive number, the largest harm you would accept")
        if estimand != "itt" or alternative != "two-sided":
            raise ValueError("a margin has its own one-sided test on the ITT; leave out estimand and alternative")
    if looks is not None:
        if isinstance(looks, bool) or not isinstance(looks, int | np.integer) or looks < 1:
            raise ValueError("looks is a whole number, 1 or more")
        looks = int(looks)
        if estimand != "itt" or alternative != "two-sided" or margin is not None or method != "analytic":
            raise ValueError("looks= goes with the default estimand, alternative, margin and method only")
    response = check_response(leaked_response, list(plan.arms)) if estimand == "rollout" else None
    if margin is not None:
        table = _margin_table(plan, margin, better, alpha, target_power)
    elif response is None:
        table = _table(plan, alpha, target_power, alternative)
    else:
        table = _RolloutPlan(plan, response, alpha, target_power, alternative).table()
    if looks is not None:
        table = table.join(_looks_table(plan, alpha, target_power, looks))
    if method == "simulate":
        sim = _simulate_power(plan, alpha, alternative, n_sims, random_state, response, margin, better)
        table.insert(table.columns.get_loc("power") + 1, "power_se", sim["power_se"])
        table.insert(table.columns.get_loc("power_se") + 1, "power_analytic", table["power"])
        table["power"] = sim["power"]
    diag = Diagnostics()
    for name, r in table.iterrows():
        if r["effect"] == 0 and margin is None:
            diag.add(Check(f"power[{name}]", Status.NOT_RUN, 0.0, target_power, "no effect assumed"), warn=False)
            continue
        low = r["power"] < target_power
        msg = f"power {r['power']:.0%} for an assumed effect of {r['effect']:.4g}"
        if low and not np.isfinite(r["size_factor"]) and response is not None:
            msg += (
                f"; no number of customers is enough: with these leak rates the smallest effect any test could "
                f"confirm is {r['mde_floor']:.4g}. Prevent holdout contacts, or narrow leaked_response with evidence"
            )
        elif low and margin is not None:
            needs = f"about {r['n_required']:,.0f} customers" if np.isfinite(r["size_factor"]) else "a smaller harm"
            msg += f"; below {target_power:.0%}: the guardrail needs {needs}, or a margin of {r['margin_needed']:.4g}"
        elif low:
            msg += (
                f"; below {target_power:.0%}: the test needs about {r['n_required']:,.0f} customers "
                f"({r['size_factor']:.1f} times the plan), or can only detect {r['mde']:.4g}"
            )
        diag.add(Check(f"power[{name}]", "warn" if low else "pass", float(r["power"]), target_power, msg), warn=False)
        if looks is not None and np.isfinite(r["power_looks"]):
            low = r["power_looks"] < target_power
            msg = f"power {r['power_looks']:.0%} with {looks} looks"
            if low:
                msg += f"; below {target_power:.0%}: the test needs about {r['n_required_looks']:,.0f} customers"
            check = Check(f"power_looks[{name}]", "warn" if low else "pass", float(r["power_looks"]), target_power, msg)
            diag.add(check, warn=False)
    diag.add(_small_cells(plan))
    assumptions = (
        Assumption("holdout assigned at random within each arm (A1)", testable=True, status="checked after the test"),
        Assumption("customers independent, or design_effect set", testable=False),
        Assumption("arms are independent samples (A2)", testable=False),
        Assumption(
            "one analysis at the end of the test (no peeking)"
            if looks is None
            else f"{looks} equally spaced looks until a planned end, analysed with ABTest.monitor",
            testable=False,
        ),
        Assumption(
            "the assumed effects, base rates and r2 hold", testable=False, note="use from_history and power_curve"
        ),
    )
    if response is not None:
        assumptions += (
            Assumption(
                "the contacted holdouts' response lies in the stated range, and contact is recorded correctly",
                testable=False,
            ),
        )
    if plan.effect_scale == "contact":
        assumptions += (
            Assumption(
                "exclusion and monotonicity (the effect of contact acts through contact only)",
                testable=False,
                note="needed to turn a contact effect into an ITT",
            ),
        )
    return PowerResult(
        plan,
        table,
        alpha,
        target_power,
        alternative,
        method,
        diag,
        assumptions,
        estimand,
        response,
        margin,
        better,
        looks,
    )


def _small_cells(plan: CampaignPlan) -> Check:
    fewest = min(n * min(h := plan.get("holdout_share", a), 1 - h) for a, n in plan.arms.items())
    few = Check(
        "small_cells",
        "warn" if fewest < 50 else "pass",
        fewest,
        50,
        f"the smallest group has {fewest:.0f} customers"
        + ("; the estimator's t test needs more than this formula says, use method='simulate'" if fewest < 50 else ""),
    )
    if plan.outcome != "binary":
        return few
    smallest = float("inf")
    for a, n in plan.arms.items():
        h, mu0 = plan.get("holdout_share", a), plan.get("baseline", a)
        mu1 = min(max(mu0 + plan.itt(a), 0.0), 1.0)
        cells = [n * h * mu0, n * h * (1 - mu0), n * (1 - h) * mu1, n * (1 - h) * (1 - mu1)]
        smallest = min(smallest, *cells)
    from .campaign import MIN_EVENTS  # here, to keep the module import order simple

    if smallest >= MIN_EVENTS and fewest < 50:
        return few
    bad = smallest < MIN_EVENTS
    return Check(
        "small_cells",
        "warn" if bad else "pass",
        smallest,
        MIN_EVENTS,
        f"the smallest expected count of events or non-events in a group is {smallest:.1f}"
        + ("; the estimator needs more customers than this formula says, use method='simulate'" if bad else ""),
    )


def power_curve(plan: CampaignPlan, vary: str, values: Iterable[Any], **kwargs: Any) -> pd.DataFrame:
    """:func:`power` over a range of one setting, as a long table for plotting.

    ``vary`` is a :class:`CampaignPlan` field (``"holdout_share"``,
    ``"effect"``, ``"r2"``, ``"contamination"``, ...), ``"n_per_arm"`` (every
    arm set to the value) or ``"scale"`` (every arm multiplied by it). Other
    keywords go to :func:`power`.
    """
    frames = []
    names = {f.name for f in dataclasses.fields(CampaignPlan)}
    for v in values:
        if vary == "n_per_arm":
            p = dataclasses.replace(plan, arms={a: v for a in plan.arms})
        elif vary == "scale":
            p = plan.scaled(v)
        elif vary in names:
            p = dataclasses.replace(plan, **{vary: v})
        else:
            raise ValueError(f"vary is a CampaignPlan field, 'n_per_arm' or 'scale', not {vary!r}")
        t = power(p, **kwargs).table().reset_index()
        t.insert(0, vary, [v] * len(t))
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------- simulation
def simulate_plan(plan: CampaignPlan, random_state: RandomState = None) -> tuple[CausalData, FactorialCampaign]:
    """One test drawn from the plan, with the design :class:`~causal_finder.experiments.CampaignEstimator` needs.

    Each arm has ``round(n * holdout_share)`` holdouts. Outcomes are
    Bernoulli (binary) or normal (continuous) with the plan's means; when
    ``r2 > 0`` a covariate ``x`` explains that share of the holdouts'
    variance (for a binary outcome, ``x`` is 0/1 with mean ``mu`` and moves
    the rate to ``mu (1 - b)`` or ``mu + b (1 - mu)``, ``b = sqrt(r2)``). Contact follows contamination and
    non-delivery; with ``effect_scale="contact"`` the campaign group's mean
    still matches the plan's ITT.
    """
    rng = check_random_state(random_state)
    parts = []
    for arm in plan.arm_names:
        n = int(round(plan.arms[arm]))
        n0 = int(round(n * plan.get("holdout_share", arm)))
        if n0 < 2 or n - n0 < 2:
            raise ValueError(f"arm {arm!r} is too small to simulate")
        z = np.r_[np.zeros(n0, dtype=int), np.ones(n - n0, dtype=int)]
        mu0, tau, r2 = float(plan.get("baseline", arm)), plan.itt(arm), float(plan.get("r2", arm))
        if plan.outcome == "binary":
            # x ~ Bernoulli(mu0) moves the rate to mu0 (1 - b) or mu0 + b (1 - mu0), b = sqrt(r2):
            # the holdouts' rate stays mu0 and x explains r2 of their variance
            b = math.sqrt(r2)
            x = (rng.random(n) < mu0).astype(float) if r2 > 0 else np.zeros(n)
            p = mu0 + b * (x - mu0) + tau * z
            if (p < 0).any() or (p > 1).any():
                raise ValueError("the effect is too large for this base rate and r2 to simulate a binary outcome")
            y = (rng.random(n) < p).astype(float)
        else:
            sd = float(plan.get("sd", arm))
            x = rng.standard_normal(n)
            y = mu0 + tau * z + sd * (math.sqrt(r2) * x + math.sqrt(1 - r2) * rng.standard_normal(n))
        c, nd = plan.get("contamination", arm), plan.get("non_delivery", arm)
        contact = np.where(z == 1, rng.random(n) >= nd, rng.random(n) < c).astype(int)
        parts.append(
            pd.DataFrame(
                {
                    "selection_arm": arm,
                    "group": np.where(z == 1, "campaign", "holdout"),
                    "contacted": contact,
                    "y": y,
                    "x": x,
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    covs = ["x"] if any(float(plan.get("r2", a)) > 0 for a in plan.arms) else []
    data = CausalData(frame, treatment="contacted", outcome="y", covariates=covs)
    design = FactorialCampaign(
        selection="selection_arm", assigned="group", contacted="contacted", reference_arm=plan.reference
    )
    return data, design


def _simulate_power(
    plan, alpha, alternative, n_sims, random_state, response=None, margin=None, better="higher"
) -> pd.DataFrame:
    import warnings

    from .campaign import CampaignEstimator  # here, to keep the module import order simple

    if plan.design_effect != 1:
        raise ValueError("method='simulate' does not model clustering; use design_effect=1")
    if n_sims < 10:
        raise ValueError("n_sims must be at least 10")
    rngs = spawn(check_random_state(random_state), n_sims)
    adjust = "lin" if any(float(plan.get("r2", a)) > 0 for a in plan.arms) else None
    if response is not None:
        return _simulate_rollout_power(plan, alpha, alternative, rngs, adjust, response)
    if margin is not None:
        return _simulate_guardrail_power(plan, alpha, rngs, adjust, margin, better)
    qs = _quantities(plan)
    w = {a: n / plan.total for a, n in plan.arms.items()}
    hits = np.zeros(len(qs))
    level = 1 - alpha if alternative == "two-sided" else 1 - 2 * alpha
    for rng in rngs:
        data, design = simulate_plan(plan, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = CampaignEstimator(design, estimands=("itt",), adjust=adjust, level=level)
            res = est.fit(data).estimate()
        tab, dof = res.table(), res.dof
        for j, q in enumerate(qs):
            if q.kind == "pooled":
                rows = [tab.loc[f"campaign effect ({a}), ITT"] for a in plan.arms]
                est = sum(w[a] * r["estimate"] for a, r in zip(plan.arms, rows, strict=True))
                parts = np.array([w[a] ** 2 * r["se"] ** 2 for a, r in zip(plan.arms, rows, strict=True)])
                se = math.sqrt(parts.sum())
                own = np.array([dof[r.name] for r in rows])
                k = parts.sum() ** 2 / (parts**2 / own).sum() if se > 0 else np.inf  # Welch-Satterthwaite
            else:
                r = tab.loc[q.name]
                est, se, k = r["estimate"], r["se"], dof[q.name]
            reach = stats.t.ppf(0.5 + level / 2, k)
            above, below = est > reach * se, est < -reach * se
            hits[j] += {"larger": above, "smaller": below, "two-sided": above or below}[alternative]
    return _rejection_rates(pd.Series(hits / n_sims, index=[q.name for q in qs]), n_sims)


def _simulate_guardrail_power(plan, alpha, rngs, adjust, margin, better) -> pd.DataFrame:
    """How often :class:`~causal_finder.experiments.ABTest` says that the guardrail holds."""
    import warnings

    from .ab import ABTest, Metric  # here, to keep the module import order simple

    metric = Metric("y", better=better, margin=margin)
    test = ABTest("group", "holdout", [Metric("primary")], guardrails=[metric], adjust=adjust, level=1 - alpha)
    qs = [q for q in _quantities(plan) if q.kind == "arm"]
    holds = np.zeros(len(qs))
    for rng in rngs:
        data = simulate_plan(plan, rng)[0]
        frame = data.frame.assign(primary=0.0)
        if plan.outcome == "binary":
            frame["y"] = frame["y"].astype(bool)
        for j, q in enumerate(qs):
            arm = CausalData(frame[frame["selection_arm"] == q.arm], covariates=data.covariates)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                holds[j] += test.fit(arm).estimate().guardrails["finding"].item() == "holds"
    return _rejection_rates(pd.Series(holds / len(rngs), index=[q.name for q in qs]), len(rngs))


def _simulate_rollout_power(plan, alpha, alternative, rngs, adjust, response) -> pd.DataFrame:
    """How often the estimator's rollout interval lies on one side of zero."""
    import warnings

    from .campaign import CampaignEstimator

    level = 1 - alpha if alternative == "two-sided" else 1 - 2 * alpha
    hits = 0.0
    for rng in rngs:
        data, design = simulate_plan(plan, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = CampaignEstimator(design, ("itt", "rollout"), adjust, level=level, leaked_response=response)
            tab = est.fit(data).estimate().table()
        tab = tab[tab.index.str.endswith(", rollout")]
        above, below = tab["ci_low"] > 0, tab["ci_high"] < 0
        hits = hits + {"larger": above, "smaller": below, "two-sided": above | below}[alternative].astype(float)
    return _rejection_rates(hits / len(rngs), len(rngs))


def _rejection_rates(p: pd.Series, n_sims: int) -> pd.DataFrame:
    return pd.DataFrame({"power": p, "power_se": np.sqrt(p * (1 - p) / n_sims)}).rename_axis("quantity")
