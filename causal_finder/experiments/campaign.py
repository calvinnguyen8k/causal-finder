# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Campaign effect per selection arm and the model effect, from a factorial campaign test.

See docs/design.md, Section 10, and docs/experiments.md. For each selection
arm (for example rule and model), customers were split at random into
holdout and campaign groups:

- **ITT** (campaign effect as executed): campaign minus holdout, valid under
  random assignment whatever the contamination, with heteroskedasticity-robust
  (HC2) errors, or Lin (2013) covariate adjustment.
- **CACE** (effect of contact on compliers): two-stage least squares with the
  assignment as the instrument for contact; Anderson-Rubin intervals when the
  first stage is weak. Needs exclusion and monotonicity on top.
- **Rollout effect** (the campaign as delivered, against contacting nobody):
  the ITT corrected for holdouts who were contacted anyway. How strongly those
  holdouts responded is not identified, so the interval spans a stated range
  (docs/design.md, Section 10.12). Same assumptions as the CACE.
- **Model effect**: the interaction, (B4 - B3) - (B2 - B1), the difference
  between arms' campaign effects. Not B4 - B2, and not B3 - B1, which are
  reported but labelled descriptive.

Per-protocol and as-treated comparisons are biased whenever contamination is
not random; they are reported only with ``naive=True`` and labelled.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.base import Estimator
from ..core.campaign import FactorialCampaign
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import HistGradientBoostingRegressor, centred, design_matrix, orthonormal
from ..core.graph import Graph
from ..core.query import CampaignEffects, Query
from ..core.result import Assumption, Check, Diagnostics, Result, Status
from ..estimation.iv import (
    anderson_rubin,
    assigned_whole,
    between_clusters,
    cluster_codes,
    cluster_factors,
    first_stage,
    ols,
    tsls,
)
from ..validate.balance import SMD_THRESHOLD, balance_check, standardized_mean_differences
from ._power_math import check_alternative, z_for_power
from ._rollout import (
    ArmContact,
    RolloutFit,
    cace_value,
    check_contact_errors,
    check_response,
    details_table,
    fit,
    joint_covariance,
)
from .cuped import fill_missing

MIN_CLUSTERS = 20  # per group; below this, cluster-robust intervals can be too narrow
MIN_EVENTS = 30  # per group; below this, a group's own spread is not trusted for rare outcomes


@dataclass(frozen=True)
class CampaignResult(Result):
    """A table of campaign effects (one row per quantity) with the design's diagnostics.

    ``estimate`` is the table: ``estimate``, ``se``, ``ci_low``, ``ci_high``,
    ``estimand`` (ITT, CACE, rollout, descriptive or naive), ``causal`` (whether the row
    is a causal effect under the stated assumptions) and ``note``. ``arms``:
    one row per selection arm with its customers (``n``, ``n_holdout``,
    ``n_campaign``), the achieved and planned holdout share, the holdout
    mean, and, where recorded, contamination, non-delivery and first-stage F.
    ``rollout``: details of the rollout rows, one row each: the interval at
    response 1 (``ci_low_at_1``, ``ci_high_at_1``) and over the stated ranges
    (``ci_low``, ``ci_high``); ``break_even``, the contacted holdouts'
    response at which a model effect changes sign; bounds that assume nothing
    about that response (``no_assumption_low``, ``no_assumption_high``, yes/no
    outcomes only, sampling error included); and ``first_stage_F``.
    ``dof``: the degrees of freedom of each row's t distribution.
    """

    arms: pd.DataFrame | None = None
    rollout: pd.DataFrame | None = None
    weak_f: float = 10.0
    dof: pd.Series | None = None

    def table(self) -> pd.DataFrame:
        return self.estimate

    def row(self, name: str) -> pd.Series:
        return self.estimate.loc[name]

    def mde(self, power: float = 0.8, alpha: float = 0.05, alternative: str = "two-sided") -> pd.DataFrame:
        """The smallest effect each causal row could have detected, from this test's own standard errors.

        ``mde = x * se``, with ``x`` the standardised effect a t test at level
        ``alpha`` detects with probability ``power`` (2.80 for 80% power at
        5%, two-sided, with many customers). This is the sensitivity of the finished test. Power at
        the estimated effect ("observed power") is not given: it is a
        function of the p-value and says nothing new (docs/design.md, 10.9).
        Rollout rows are left out: their interval also spans a range of
        assumptions, which a standard error does not describe.
        """
        check_alternative(alternative)
        x = abs(z_for_power(power, alpha, alternative))
        keep = self.estimate["causal"].astype(bool) & (self.estimate["estimand"] != "rollout")
        t = self.estimate.loc[keep, ["estimate", "se", "estimand"]].copy()
        if self.dof is not None:
            tail = 1 - alpha / 2 if alternative == "two-sided" else 1 - alpha
            dof = self.dof.to_numpy()[keep.to_numpy()]
            wider = stats.t.ppf(tail, dof) + stats.t.ppf(power, dof)
            x = x * wider / (stats.norm.ppf(tail) + stats.norm.ppf(power))
        t["mde"] = x * t["se"]
        return t

    def verdict(self, better: str = "higher") -> pd.DataFrame:
        """One plain answer for each arm and each model effect, by fixed rules (docs/design.md, 10.12.4).

        ``verdict`` is one of

        - ``"adds"`` or ``"reduces"``: the whole interval is above or below
          zero (for the rollout effect, over the whole stated range);
        - ``"cannot say: too few customers"``: the interval includes zero
          even when contacted holdouts are taken to have responded like the
          others, or a group is too small for an interval;
        - ``"cannot say: depends on the contacted holdouts"``: it includes
          zero only for some of the stated responses or record errors;
        - ``"do not use"``: the holdout share differs from the plan, holdout
          and campaign customers differed before the campaign, contacts are
          dated outside the test, or, for the rollout effect, assignment
          barely changed who was contacted or the records cannot tell.

        ``basis`` is the effect that was read: the rollout effect if it was
        estimated, otherwise the ITT. ``favourable`` says whether the
        direction found is the good one, given ``better`` (``"higher"`` or
        ``"lower"``); it is None without a direction.
        """
        if better not in ("higher", "lower"):
            raise ValueError('better is "higher" or "lower"')
        if self.arms is None:
            raise ValueError("this result does not record its arms")
        names = list(self.arms.index)
        problems = {a: self._problems(a) for a in names}
        targets = [(f"campaign effect ({a})", (a,)) for a in names]
        targets += [(f"model effect ({a} - {names[0]})", (names[0], a)) for a in names[1:]]
        rows = []
        for name, arms in targets:
            why = list(dict.fromkeys(p for a in arms for p in problems[a]))
            rolled = self.rollout is not None
            r = self.rollout.loc[f"{name}, rollout"] if rolled else self.estimate.loc[f"{name}, ITT"]
            lo, hi = float(r["ci_low"]), float(r["ci_high"])
            at_1 = (float(r["ci_low_at_1"]), float(r["ci_high_at_1"])) if rolled else (lo, hi)
            if rolled and np.isinf([lo, hi]).any():
                why.append("as far as the contact records tell, holdouts may have been contacted as often as the rest")
            elif rolled and r["first_stage_F"] < self.weak_f:
                why.append("assignment barely changed who was contacted")
            favourable = None
            if why:
                verdict, reason = "do not use", "; ".join(why)
            elif lo > 0 or hi < 0:
                verdict = "adds" if lo > 0 else "reduces"
                reason = f"the whole interval is {'above' if lo > 0 else 'below'} zero"
                favourable = (lo > 0) == (better == "higher")
                if "clusters" in self.diagnostics and self.diagnostics["clusters"].status == Status.WARN:
                    reason += "; there are few clusters, see the clusters check"
            elif np.isnan([lo, hi]).any():
                verdict, reason = "cannot say: too few customers", "too few to know how uncertain the estimate is"
            elif at_1[0] <= 0 <= at_1[1]:
                verdict, reason = "cannot say: too few customers", "the interval includes zero"
            else:
                verdict = "cannot say: depends on the contacted holdouts"
                reason = "the sign depends on how strongly contacted holdouts responded, or on the contact records"
                if np.isfinite(r["break_even"]):
                    reason += f"; it changes at {r['break_even']:.2f} times the others' response"
            rows.append((name, verdict, favourable, reason, "rollout" if rolled else "ITT", r["estimate"], lo, hi))
        cols = ["quantity", "verdict", "favourable", "reason", "basis", "estimate", "ci_low", "ci_high"]
        return pd.DataFrame(rows, columns=cols).set_index("quantity")

    def _problems(self, arm: Any) -> list[str]:
        """Reasons not to use an arm at all. Balance needs both a large and a statistically clear difference,
        so a small test is not refused for a chance imbalance."""
        d, out = self.diagnostics, []
        if f"sample_ratio[{arm}]" in d and d[f"sample_ratio[{arm}]"].status == Status.WARN:
            out.append(f"the holdout share in arm {arm!r} differs from the plan")
        name = f"holdout_balance[{arm}]"
        if name in d and d[name].status == Status.WARN and d[name].value["clear_smd"] > SMD_THRESHOLD:
            out.append(f"holdout and campaign customers in arm {arm!r} differed before the campaign")
        if "timing" in d and d["timing"].status == Status.WARN:
            out.append("some contacts are dated outside the test")
        return out


def _wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


class CampaignEstimator(Estimator):
    """Estimate campaign and model effects from a :class:`~causal_finder.core.campaign.FactorialCampaign` test.

    Parameters
    ----------
    design : FactorialCampaign
        Which columns hold selection, assignment and contact.
    estimands : "itt", and optionally "cace" and "rollout"
        CACE and rollout need the design's ``contacted`` column. It may hold
        missing values; their intervals then cover both "all of these
        customers were contacted" and "none were" (with about 20 customers in
        a group, those for cases in between can stick out by a few percent).
    adjust : None, "lin" or "cupac"
        ``"lin"``: regression adjustment on the data's (pre-period) covariates
        with treatment-by-covariate interactions (Lin, 2013) for the ITT, and
        the covariates as controls in the two-stage least squares. With the
        pre-period value of the outcome as covariate this is CUPED with one
        slope per group. ``"cupac"``: the same adjustment on one covariate, a
        cross-fitted prediction of the outcome from the covariates by
        ``adjust_learner`` (CUPAC, docs/design.md 10.10); for non-linear
        signal and many covariates. The learner never sees assignment or
        contact, and each customer's prediction comes from a model fitted
        without them.
    adjust_learner : scikit-learn regressor, optional
        For ``"cupac"``. Default ``HistGradientBoostingRegressor``.
    n_folds : int
        Cross-fitting folds for ``"cupac"``.
    missing : None or "indicator"
        ``"indicator"``: fill missing covariate values with the mean and add
        a missing flag (new customers have no pre-period). ``None`` raises.
    random_state : optional
        Seeds the ``"cupac"`` folds and learner.
    naive : bool
        Also report per-protocol and as-treated comparisons, labelled as
        biased sensitivity analyses.
    cov_type : "HC2" (default), "HC1" or "HC0"
        Robust errors. Intervals use the t distribution with the customers of
        the smallest group a row compares, minus the fitted coefficients, as
        degrees of freedom: with 5 holdouts there is little to go on, whatever
        the size of the campaign group.
    cluster : column, optional
        Cluster-robust errors (for example by customer across waves). The
        degrees of freedom then count clusters, unequal ones as fewer, and
        the ``clusters`` check warns below 20 in a group.
    contamination_threshold, non_delivery_threshold : float
        Rates above which the contamination and non-delivery checks warn.
    weak_f : float
        First-stage F below which the CACE uses the Anderson-Rubin interval.
    srm_alpha : float
        P-value below which the sample ratio check warns (default 0.001).
    level : float
        Confidence level of the table's intervals.
    leaked_response : (low, high) or {arm: (low, high)}
        For the rollout effect: how strongly the holdouts who were contacted
        anyway responded, relative to the customers whose contact followed
        their assignment. The data cannot tell. 0: not at all, which makes
        the rollout effect the ITT; 1: equally. The interval covers the range,
        each arm on its own; the estimate is at 1.
    contact_errors : mapping, optional
        How wrong the contact records may be. ``"holdout"`` and
        ``"campaign"`` (or ``{arm: {"holdout": ...}}``) hold ranges for
        ``"missed"`` (share of real contacts that were not recorded) and
        ``"false"`` (share of recorded contacts that did not happen), or for
        ``"rate"`` (the contact rate itself, if contacts were never recorded).
        For example ``{"holdout": {"missed": (0.0, 0.3)}}``. The CACE and
        rollout intervals cover the ranges; their estimates use the middles.
    """

    def __init__(
        self,
        design: FactorialCampaign,
        estimands: Iterable[str] = ("itt", "cace", "rollout"),
        adjust: str | None = None,
        naive: bool = False,
        cov_type: str = "HC2",
        cluster: Hashable | None = None,
        contamination_threshold: float = 0.02,
        non_delivery_threshold: float = 0.3,
        weak_f: float = 10.0,
        srm_alpha: float = 0.001,
        level: float = 0.95,
        adjust_learner: Any = None,
        n_folds: int = 5,
        missing: str | None = None,
        random_state: Any = None,
        leaked_response: Any = (0.0, 2.0),
        contact_errors: Any = None,
    ) -> None:
        self.design = design
        self.estimands = estimands
        self.adjust = adjust
        self.naive = naive
        self.cov_type = cov_type
        self.cluster = cluster
        self.contamination_threshold = contamination_threshold
        self.non_delivery_threshold = non_delivery_threshold
        self.weak_f = weak_f
        self.srm_alpha = srm_alpha
        self.level = level
        self.adjust_learner = adjust_learner
        self.n_folds = n_folds
        self.missing = missing
        self.random_state = random_state
        self.leaked_response = leaked_response
        self.contact_errors = contact_errors

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        est = tuple(self.estimands)
        if not set(est) <= {"itt", "cace", "rollout"} or "itt" not in est:
            raise ValueError("estimands are 'itt', and optionally 'cace' and 'rollout'")
        if self.adjust not in (None, "lin", "cupac"):
            raise ValueError("adjust is None, 'lin' or 'cupac'")
        if self.missing not in (None, "indicator"):
            raise ValueError("missing is None or 'indicator'")
        dz = self.design
        if set(est) & {"cace", "rollout"} and dz.contacted is None:
            raise ValueError(
                "the CACE and rollout effect need the design's contacted column; or use estimands=('itt',)"
            )
        if data.outcome is None:
            raise ValueError("the data needs an outcome= role")
        covs = [c for c in data.covariates if c not in dz.columns()]
        if self.missing == "indicator":
            data, covs = fill_missing(data, covs)
        frame = data.frame
        dz.validate(frame, [data.outcome])
        self.y_ = frame[data.outcome].to_numpy(dtype=float)
        self.z_ = dz.z(frame)
        self.d_ = frame[dz.contacted].to_numpy(dtype=float) if dz.contacted is not None else None
        if self.d_ is not None and set(np.unique(self.d_[~np.isnan(self.d_)])) - {0.0, 1.0}:
            raise ValueError(f"{dz.contacted!r} must be 0/1 (or missing)")
        self.s_ = frame[dz.selection].to_numpy()
        self.arms_ = dz.arms(frame)
        self.response_ = check_response(self.leaked_response, self.arms_)
        self.errors_ = check_contact_errors(self.contact_errors, self.arms_)
        # records are exact when none is missing and no error range is stated: the CACE is then plain 2SLS
        self.exact_records_ = self.d_ is not None and not np.isnan(self.d_).any() and not any(self.errors_.values())
        X, self.cov_names_ = design_matrix(data, covs)
        self.X_ = X  # the covariates as given: balance checks
        self.Xadj_ = X if self.adjust == "lin" else np.zeros((len(X), 0))  # what the adjustment uses
        if self.adjust == "cupac" and X.shape[1]:
            learner = self.adjust_learner
            if learner is None:
                learner = HistGradientBoostingRegressor(max_iter=200, random_state=self.random_state)
            folds = list(data.folds(self.n_folds, random_state=self.random_state))
            pred, _ = predict_out_of_fold(learner, X, self.y_, folds, proba=False)
            self.Xadj_ = pred[:, None]
            self.cupac_prediction_ = pred
        self.covariates_ = covs
        self.groups_ = cluster_codes(frame, self.cluster) if self.cluster is not None else None
        cells = [(arm, g, (self.s_ == arm) & (self.z_ == g)) for arm in self.arms_ for g in (0, 1)]
        self.units_ = {(a, g): int(c.sum()) for a, g, c in cells}
        self.free_ = {cell: k - 1 for cell, k in self.units_.items()}
        if self.groups_ is not None:
            self.units_ = {(a, g): len(np.unique(self.groups_[c])) for a, g, c in cells}
            for (arm, g), k in self.units_.items():
                if k == 1:
                    group = "campaign" if g else "holdout"
                    raise ValueError(
                        f"the {group} group of arm {arm!r} is one {self.cluster!r} cluster: need 2 or more"
                    )
        # the slopes that take degrees of freedom from each group, if it has its own (the Lin adjustment)
        cells = [cell for cell in cells if cell[2].any()]
        self.slopes_ = {(a, g): float(orthonormal(centred(self.Xadj_[c]))[0].any(axis=0).sum()) for a, g, c in cells}
        # with clusters: what corrects the squared residuals, and what makes up for those that the other slopes absorb
        self.factors_, self.absorbed_ = {}, {}
        if self.groups_ is not None:
            for arm, g, c in cells:
                rows = self.s_ == arm
                whole = assigned_whole(self.z_[rows].astype(float), self.groups_[rows])
                q = between_clusters(self.Xadj_[c], self.groups_[c]) if whole else 0.0
                k, others, free = self.units_[arm, g], self.slopes_[arm, g] - q, c.sum() - 1
                if others and free - others < 1e-6:
                    raise ValueError(f"a group of arm {arm!r} has {c.sum()} rows, too few to adjust for the covariates")
                self.absorbed_[arm, g] = free / (free - others) if others else 1.0
                self.slopes_[arm, g] = q
                codes = pd.factorize(self.groups_[c])[0]
                self.factors_[arm, g], self.free_[arm, g] = cluster_factors(codes, split=not whole)
                self.free_[arm, g] = min(self.free_[arm, g], free - others)  # with few rows, these count
                if q and k - 1 - q < 1e-6:
                    raise ValueError(
                        f"a group of arm {arm!r} has {k} clusters, too few to adjust for {q:.3g} covariates that vary "
                        "between clusters"
                    )
        self.outcome_ = data.outcome
        self.binary_ = set(np.unique(self.y_)) <= {0.0, 1.0}
        self.frame_ = frame
        self.score_ = frame[dz.score].to_numpy(dtype=float) if dz.score is not None else None

    def _default_query(self) -> Query:
        return CampaignEffects(self.outcome_)

    # ------------------------------------------------------------------ pieces
    def _arm_blocks(self, adjusted: bool = True) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Per arm: indicator, and adjustment covariates centred within the arm (zero outside it)."""
        ind, cov = [], []
        lin = adjusted and self.Xadj_.shape[1] > 0
        for arm in self.arms_:
            r = (self.s_ == arm).astype(float)
            ind.append(r)
            if lin:
                rows = r == 1
                Xc = np.zeros_like(self.Xadj_)
                Xc[rows] = centred(self.Xadj_[rows])
                cov.append(Xc)
            else:
                cov.append(np.zeros((len(r), 0)))
        return ind, cov

    def _stacked_itt(self, adjusted: bool = True) -> dict:
        """One regression for all arms: per arm a constant, the assignment and (Lin) centred covariates
        and their interactions with assignment. Equivalent to the saturated ``Y ~ S * Z`` (plus covariates
        within each arm), so the arms' effects and their contrasts share one robust covariance, also when
        clusters span arms."""
        z = self.z_.astype(float)
        ind, cov = self._arm_blocks(adjusted)
        cols, base_idx, z_idx = [], [], []
        for r, Xc in zip(ind, cov, strict=True):
            base_idx.append(len(cols))
            cols.append(r)
            z_idx.append(len(cols))
            cols.append(r * z)
            for j in range(Xc.shape[1]):
                cols += [Xc[:, j], z * Xc[:, j]]
        X = np.column_stack(cols)
        res = ols(self.y_, X, self.cov_type, self.groups_, self.s_, self._scale(slopes=adjusted))
        few, V = {}, res["cov"].copy()
        for arm, i, j in zip(self.arms_, base_idx, z_idx, strict=True):
            block = np.ix_([i, j], [i, j])
            few[arm] = self._few_events(arm, self.y_, res["resid"], V[block])
            V[block] += few[arm][0]
        return {**res, "cov": V, "few": few, "X": X, "base": base_idx, "z": z_idx}

    def _dof(self, *arms: Any, slopes: bool = False) -> float:
        """Degrees of freedom of a comparison within or between ``arms``: those of the smallest group.

        ``slopes``: each group also has its own slopes, the Lin adjustment. A
        group with no more customers than coefficients then has no residuals:
        it borrows the other group's spread (see ``hc2``) and does not count.
        With clusters, only covariates that vary between them count, and
        clusters of unequal size count as fewer. NaN if an arm has no group that counts.
        """
        slopes = slopes or self.groups_ is not None
        dof = {arm: np.nan for arm in arms}
        for cell, k in self.units_.items():
            if cell[0] in arms and k > 1 and (left := 1 - self.slopes_[cell] * slopes / (k - 1)) > 0:
                dof[cell[0]] = np.fmin(dof[cell[0]], max(self.free_[cell] * left, 1.0))
        return float(np.min(list(dof.values())))

    def _scale(self, slopes: bool) -> np.ndarray | None:
        """With clusters: what makes each residual count its group's clusters, less the coefficients they tell."""
        if self.groups_ is None or self.cov_type == "HC0":
            return None
        out = np.empty(len(self.y_))
        for (arm, g), k in self.units_.items():
            more = (k - 1) / (k - 1 - self.slopes_[arm, g]) * self.absorbed_[arm, g] if slopes else 1.0
            out[(self.s_ == arm) & (self.z_ == g)] = np.sqrt(self.factors_[arm, g] * more)
        return out

    def _reach(self, *arms: Any) -> float:
        """How many standard errors an interval that needs both the ITT and the contact rates reaches."""
        return self._t(self._joint_dof(*arms))

    def _few_events(self, arm: Any, y: np.ndarray, resid: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, Check | None]:
        """What to add to ``V`` if few customers in a group have a ``y`` other than its most common one, and a check.

        ``V`` is the covariance of the holdouts' mean and the ITT, ``resid``
        what the regression leaves of ``y``. By luck a small group can show
        too few such customers, or none, and its own spread is then far too
        small. The ITT's error is therefore at least the one with the same
        spread in both groups (Student's), as for a p-value, and what that
        adds goes to the group whose mean seems too exact. NaN if ``y`` never
        varies. With clusters, those with such a ``y`` count, unless most have
        one, and the spread is also at least that of independent rows: clusters
        split between the groups can have far fewer rows in the smaller one.
        """
        none = np.zeros((2, 2))
        rows = self.s_ == arm
        groups = [rows & (self.z_ == g) for g in (0, 1)]
        other, rare = np.zeros(len(y), dtype=bool), []
        for g in groups:
            values, counts = np.unique(y[g], return_counts=True)
            other[g] = y[g] != values[counts.argmax()]
            rare.append(counts.max() > g.sum() / 2)
        events, what = [int(other[g].sum()) for g in groups], "customers"
        if self.groups_ is not None:
            ids = self.groups_
            if len(np.unique(ids[other & rows])) <= len(np.unique(ids[rows])) / 2:
                events, what = [len(np.unique(ids[other & g])) for g in groups], "clusters"
        if not any(r and n < MIN_EVENTS for r, n in zip(rare, events, strict=True)):
            return none, None
        k0, k1, v0, v1, cov = self._spread(resid, *groups)
        extra, wider = none, 1.0
        if np.ptp(y[rows]) == 0:
            extra, wider = none + np.nan, np.nan
        elif V[1, 1] > 0 and k0 + k1 > 2:
            alike = (resid[rows] ** 2).sum() / (rows.sum() - 2) / np.array([g.sum() for g in groups])
            alike = np.maximum(alike, self._pooled(k0, k1, v0, v1) / np.array([k0, k1]))  # variances of the means
            more = max(alike.sum() - 2 * np.nan_to_num(cov) - V[1, 1], 0.0)
            lacks = np.maximum(alike - [V[0, 0], V[0, 0] + V[1, 1] + 2 * V[0, 1]], 0.0)
            if more > 0 and lacks.sum() > 0:
                hold, camp = more * lacks / lacks.sum()
                extra = np.array([[hold, -hold], [-hold, hold + camp]])
                wider = float(np.sqrt(1 + more / V[1, 1]))
        return extra, Check(
            f"few_events[{arm}]",
            "pass" if wider < 1.005 else "warn",
            {"campaign": events[1], "holdout": events[0], "wider": wider},
            threshold=MIN_EVENTS,
            message=f"{events[0]} holdout and {events[1]} campaign {what} have an outcome unlike most of their group"
            + ("; too few to know how uncertain the effect is" if np.isnan(wider) else "")
            + (f"; the ITT's error is {wider:.2f} times as large, from both groups' spread" if wider >= 1.005 else ""),
        )

    def _joint_dof(self, *arms: Any) -> float:
        return float(np.minimum(self._dof(*arms), self._dof(*arms, slopes=True)))

    def _t(self, dof: float) -> float:
        return float(stats.t.ppf(0.5 + self.level / 2, dof))

    def _rollout_fit(self, itt_fit: dict) -> RolloutFit:
        """The ITTs, contact rates and (yes/no outcomes) no-assumption bounds of all arms, jointly."""
        z, d, y = self.z_, self.d_, self.y_
        cells = np.column_stack([(self.s_ == arm) & (z == g) for arm in self.arms_ for g in (0, 1)]).astype(float)
        low, high = np.nan_to_num(d, nan=0.0), np.nan_to_num(d, nan=1.0)
        # contact rates per group, missing records counted as not contacted and as contacted
        scale = self._scale(slopes=False)
        fits = [itt_fit, fit(low, cells, self.cov_type, scale), fit(high, cells, self.cov_type, scale)]
        for f in fits[1:]:
            f["exact"] = np.zeros(len(y), dtype=bool)
            for arm in self.arms_:
                rows = self.s_ == arm
                f["exact"][rows] = np.abs(f["resid"][rows]).max() <= 1e-12  # everyone did as assigned
        bounded = self.binary_ and not any(self.errors_.values())
        if bounded:
            # what a holdout would have done without contact: seen if not contacted, else anything from 0 to 1
            worst = [np.where((z == 0) & (high == 1), contacted, y) for contacted in (1.0, 0.0)]
            fits += [fit(v, cells, self.cov_type, scale) for v in worst]
        theta = np.concatenate([f["beta"] for f in fits])
        V = joint_covariance(fits, self.cov_type, self.groups_, self.s_)
        start = np.cumsum([0] + [len(f["beta"]) for f in fits])
        if bounded:  # replace each arm's (holdout, campaign) means by (holdout mean, difference)
            for b in (3, 4):
                low_, high_ = start[b] + 2 * np.arange(len(self.arms_)), start[b] + 2 * np.arange(len(self.arms_)) + 1
                theta[high_] -= theta[low_]
                V[high_] -= V[low_]
                V[:, high_] -= V[:, low_]
        for k, arm in enumerate(self.arms_):  # few events say nothing about the contact rates
            i = [itt_fit["base"][k], itt_fit["z"][k]]
            V[np.ix_(i, i)] += itt_fit["few"][arm][0]
            for b, v in zip((3, 4), worst if bounded else (), strict=False):
                block = np.ix_(*[[start[b] + 2 * k, start[b] + 2 * k + 1]] * 2)
                V[block] += self._few_events(arm, v, fits[b]["resid"], V[block])[0]
        arms = {}
        for k, arm in enumerate(self.arms_):
            arms[arm] = ArmContact(
                itt=itt_fit["z"][k],
                rates={g: (start[1] + 2 * k + j, start[2] + 2 * k + j) for j, g in enumerate(("holdout", "campaign"))},
                errors=self.errors_[arm],
                response=self.response_[arm],
                free=(start[3] + 2 * k + 1, start[4] + 2 * k + 1) if bounded else None,
            )
        return RolloutFit(theta, V, arms, self._reach)

    def _stacked_cace(self) -> dict:
        """Two-stage least squares for all arms at once: per arm, contact instrumented by assignment."""
        z = self.z_.astype(float)
        ind, cov = self._arm_blocks()
        D = np.column_stack([r * self.d_ for r in ind])
        Z = np.column_stack([r * z for r in ind])
        W = np.column_stack([*ind, *[Xc for Xc in cov if Xc.shape[1]]])
        fit = tsls(self.y_, D, Z, W, self.cov_type, self.groups_, self.s_, self._scale(slopes=True))
        k = len(ind)
        return {"beta": fit["beta"][:k], "cov": fit["cov"][:k, :k]}

    def _arm_iv(self, arm: Any, rows: np.ndarray) -> dict:
        """First stage and Anderson-Rubin set within one arm, on the customers with a contact record."""
        rows = rows & ~np.isnan(self.d_)
        y, z, d = self.y_[rows], self.z_[rows].astype(float), self.d_[rows]
        g = self.groups_[rows] if self.groups_ is not None else None
        W = np.ones((len(y), 1))
        if self.Xadj_.shape[1]:
            W = np.column_stack([W, centred(self.Xadj_[rows])])
        scale = self._scale(slopes=True)
        fs = first_stage(d, z, W, self.cov_type, g, scale[rows] if scale is not None else None)
        out = {"first_stage_F": fs["F"], "itt_contact": float(fs["coef"][0]), "ar": None}
        if abs(fs["coef"][0]) >= 1e-12:
            extra = np.nan_to_num(self.extra_[arm])
            out["ar"] = anderson_rubin(y, d, z, W, self.level, self.cov_type, g, self._dof(arm), extra)
        return out

    # ------------------------------------------------------------------ estimate
    def _estimate(self, query: Query) -> Result:
        if not isinstance(query, CampaignEffects):
            raise TypeError("CampaignEstimator answers CampaignEffects queries")
        if query.outcome is not None and query.outcome != self.outcome_:
            raise ValueError(f"fitted for outcome {self.outcome_!r}")
        rows_out: list[dict] = []
        checks: list[Check] = []
        per_arm: dict[Any, dict] = {}
        cace_on, rollout_on = "cace" in tuple(self.estimands), "rollout" in tuple(self.estimands)

        def add(name, est, se, dof, estimand, causal, note="", ci=None):
            if np.isnan(dof):  # an arm without two customers in any group tells nothing about its spread
                se = np.nan
            half = self._t(dof) * se
            lo, hi = ci if ci is not None else (est - half, est + half)
            rows_out.append(
                {
                    "quantity": name,
                    "estimate": est,
                    "se": se,
                    "ci_low": lo,
                    "ci_high": hi,
                    "dof": dof,
                    "estimand": estimand,
                    "causal": causal,
                    "note": note,
                }
            )

        for arm in self.arms_:
            rows = self.s_ == arm
            n_c = int((self.z_[rows] == 1).sum())
            if n_c in (0, int(rows.sum())):
                raise ValueError(f"arm {arm!r} has no {'holdout' if n_c else 'campaign'} customers")
        itt_fit = self._stacked_itt()
        self.extra_ = {arm: float(extra[1, 1]) for arm, (extra, _) in itt_fit["few"].items()}  # variance of the ITT
        checks += [check for _, check in itt_fit["few"].values() if check is not None]
        raw_fit = self._stacked_itt(adjusted=False) if self.Xadj_.shape[1] else None
        cace_fit = self._stacked_cace() if cace_on and self.exact_records_ else None
        leak = self._rollout_fit(itt_fit) if rollout_on or (cace_on and not self.exact_records_) else None
        rollout: dict[str, dict] = {}
        bI, VI = itt_fit["beta"], itt_fit["cov"]
        for k, arm in enumerate(self.arms_):
            rows = self.s_ == arm
            info: dict[str, Any] = {"n": int(rows.sum()), "n_campaign": int((self.z_[rows] == 1).sum())}
            i0, i1 = itt_fit["base"][k], itt_fit["z"][k]
            itt, base = float(bI[i1]), float(bI[i0])  # base: holdout mean (at the arm's covariate mean, with Lin)
            base = 0.0 if abs(base) <= 1e-12 * np.abs(self.y_).max() else base  # nobody converted, up to rounding
            Vb = VI[np.ix_([i0, i1], [i0, i1])]
            grad = np.array([-itt / base**2, 1 / base]) if base != 0 else np.zeros(2)
            # at a lift of -100%, the delta method would say that nobody can ever convert
            known = base != 0 and self.y_[rows & (self.z_ == 1)].any()
            info.update(
                itt=itt,
                se=float(np.sqrt(VI[i1, i1])),
                holdout_mean=base,
                lift=itt / base if base != 0 else float("nan"),
                lift_se=float(np.sqrt(grad @ Vb @ grad)) if known else float("nan"),
                itt_index=i1,
                arm_index=k,
            )
            if raw_fit is not None:
                checks.append(self._variance_reduction_check(arm, info["se"], raw_fit, k))
            itt_dof, both = self._dof(arm, slopes=True), self._joint_dof(arm)
            add(
                f"campaign effect ({arm}), ITT",
                info["itt"],
                info["se"],
                itt_dof,
                "ITT",
                True,
                "campaign as executed, contamination and non-delivery included",
            )
            if self.binary_:
                add(
                    f"relative lift ({arm}), ITT",
                    info["lift"],
                    info["lift_se"],
                    itt_dof,
                    "ITT",
                    True,
                    "ITT / holdout rate (delta method)",
                )
            add(
                f"incremental total ({arm}), ITT",
                info["itt"] * info["n_campaign"],
                info["se"] * info["n_campaign"],
                itt_dof,
                "ITT",
                True,
                "ITT x customers in the campaign group",
            )
            if self.d_ is not None:
                known = rows & ~np.isnan(self.d_)
                z, d = self.z_[known], self.d_[known]
                k0, n0 = int(d[z == 0].sum()), int((z == 0).sum())
                k1, n1 = int((1 - d[z == 1]).sum()), int((z == 1).sum())
                info["contamination"] = k0 / n0 if n0 else float("nan")
                info["non_delivery"] = k1 / n1 if n1 else float("nan")
                info["n_holdout"] = n0
                info["k_contaminated"] = k0
                if known.sum() < rows.sum():
                    checks.append(self._records_check(arm, rows))
                if n0 and n1:
                    checks += self._compliance_checks(arm, known, k0, n0, k1, n1)
            if cace_on and cace_fit is None:
                est, se = leak.point(cace_value, arm)
                info.update(cace=est, cace_se=se, first_stage_F=leak.first_stage_F(arm))
                note = "effect of contact on compliers; the interval covers the missing or doubtful contact records"
                add(f"campaign effect ({arm}), CACE", est, se, both, "CACE", True, note, leak.envelope(cace_value, arm))
                weak = info["first_stage_F"] < self.weak_f
                checks.append(
                    Check(
                        f"first_stage[{arm}]",
                        "warn" if weak else "pass",
                        {"F": info["first_stage_F"]},
                        threshold=self.weak_f,
                        message=f"smallest first-stage F over the possible contact records: {info['first_stage_F']:.1f}"
                        + ("; too weak for the CACE or the rollout effect" if weak else ""),
                    )
                )
            elif cace_on:
                info.update(self._arm_iv(arm, rows))
                if info["ar"] is None:
                    info.update(cace=float("nan"), cace_se=float("nan"))
                else:
                    cace_fit["cov"][k, k] += self.extra_[arm] / info["itt_contact"] ** 2
                    info.update(cace=float(cace_fit["beta"][k]), cace_se=float(np.sqrt(cace_fit["cov"][k, k])))
                ar = info["ar"]
                weak = info["first_stage_F"] < self.weak_f
                if ar is not None and weak:
                    ci = ar.as_interval() if np.isfinite(self.extra_[arm]) else (np.nan, np.nan)
                    note = f"weak first stage (F = {info['first_stage_F']:.1f}); Anderson-Rubin set ({ar.shape})"
                else:
                    ci, note = None, "effect of contact on compliers"
                add(
                    f"campaign effect ({arm}), CACE",
                    info["cace"],
                    info["cace_se"],
                    self._dof(arm),
                    "CACE",
                    True,
                    note,
                    ci,
                )
                checks.append(
                    Check(
                        f"first_stage[{arm}]",
                        "warn" if weak else "pass",
                        {"F": info["first_stage_F"], "itt_contact": info["itt_contact"]},
                        threshold=self.weak_f,
                        message=f"assignment raises the contact rate by {info['itt_contact']:.3f} "
                        f"(F = {info['first_stage_F']:.1f})"
                        + ("; weak, so the CACE interval is the Anderson-Rubin set" if weak else ""),
                    )
                )
            if rollout_on:
                name = f"campaign effect ({arm}), rollout"
                rollout[name] = det = leak.details(arm)
                ci = det["ci_low"], det["ci_high"]
                add(name, det["estimate"], det["se"], both, "rollout", True, self._rollout_note(), ci)
            checks += self._design_checks(arm, rows)
            if self.naive and self.d_ is not None:
                add(
                    f"per-protocol ({arm})",
                    *self._naive(rows, "per_protocol"),
                    "naive",
                    False,
                    "drops contaminated holdouts and non-delivered customers; biased unless that is random",
                )
                add(
                    f"as-treated ({arm})",
                    *self._naive(rows, "as_treated"),
                    "naive",
                    False,
                    "compares by actual contact; biased unless contact is as good as random",
                )
            per_arm[arm] = info

        ref = self.arms_[0]
        r = per_arm[ref]
        for arm in self.arms_[1:]:
            a = per_arm[arm]
            ia, ir = a["itt_index"], r["itt_index"]
            both = self._joint_dof(arm, ref)
            add(
                f"model effect ({arm} - {ref}), ITT",
                a["itt"] - r["itt"],
                float(np.sqrt(VI[ia, ia] + VI[ir, ir] - 2 * VI[ia, ir])),
                self._dof(arm, ref, slopes=True),
                "ITT",
                True,
                "difference in campaign effects between arms: the policies as executed",
            )
            if cace_on and cace_fit is None:
                note = "difference in complier effects; the interval covers the missing or doubtful contact records"
                ci = leak.envelope(cace_value, arm, ref)
                add(
                    f"model effect ({arm} - {ref}), CACE",
                    *leak.point(cace_value, arm, ref),
                    both,
                    "CACE",
                    True,
                    note,
                    ci,
                )
            elif cace_on and np.isfinite(a.get("cace", np.nan)) and np.isfinite(r.get("cace", np.nan)):
                Vc, ka, kr = cace_fit["cov"], a["arm_index"], r["arm_index"]
                add(
                    f"model effect ({arm} - {ref}), CACE",
                    a["cace"] - r["cace"],
                    float(np.sqrt(max(Vc[ka, ka] + Vc[kr, kr] - 2 * Vc[ka, kr], 0.0))),
                    self._dof(arm, ref),
                    "CACE",
                    True,
                    "difference in complier effects; complier populations may differ between arms"
                    + (
                        "; a first stage is weak, so this Wald interval may under-cover"
                        if min(a["first_stage_F"], r["first_stage_F"]) < self.weak_f
                        else ""
                    ),
                )
                checks.append(self._complier_gap_check(arm, ref, a, r))
            if rollout_on:
                name = f"model effect ({arm} - {ref}), rollout"
                rollout[name] = det = leak.details(arm, ref)
                ci = det["ci_low"], det["ci_high"]
                add(name, det["estimate"], det["se"], both, "rollout", True, self._rollout_note(), ci)
            if self.d_ is not None and a["n_holdout"] and r["n_holdout"]:
                checks.append(self._contamination_gap_check(arm, ref, a, r))
            hold = self._holdout_difference(arm, ref)
            add(
                f"selection difference ({arm} - {ref}), holdouts",
                *hold,
                "descriptive",
                False,
                "who each method picked (outcome without the campaign); nothing was done to cause it",
            )
            camp = self._group_difference(arm, ref, 1)
            add(
                f"campaign groups ({arm} - {ref})",
                *camp,
                "descriptive",
                False,
                "mixes the baseline difference and the uplift difference; not the model effect",
            )
        checks += self._overlap_and_timing_checks()
        if self.groups_ is not None:
            fewest, most = min(self.units_.values()), max(self.units_.values())
            worth = min(self.free_.values()) + 1  # equal clusters that would do as well as the group's
            few = round(worth, 6) < MIN_CLUSTERS
            checks.append(
                Check(
                    "clusters",
                    "warn" if few else "pass",
                    {"fewest": fewest, "most": most, "effective": worth},
                    threshold=MIN_CLUSTERS,
                    message=f"{fewest} to {most} clusters per group"
                    + (f"; their sizes differ, so a group is worth about {worth:.0f}" if worth < 0.9 * fewest else "")
                    + ("; with so few in a group, intervals can be too narrow" if few else ""),
                )
            )

        table = pd.DataFrame(rows_out).set_index("quantity")
        dof = table.pop("dof")
        diag = Diagnostics()
        for c in checks:
            diag.add(c)
        dz = self.design
        assumptions = [
            Assumption(
                "A1: holdout assigned at random within each selection arm",
                testable=True,
                status="see holdout_balance and sample_ratio",
            ),
            Assumption(
                "A2: selection arms drawn from the same base over the same period",
                testable=False,
                status="see arm_overlap" if dz.selected_by_both is not None else "assumed",
            ),
            Assumption("A3: same outcome definition and window in every group", testable=False),
        ]
        if cace_on or rollout_on:
            assumptions += [
                Assumption(
                    "exclusion: assignment affects the outcome only through contact",
                    testable=False,
                    note="fails if the holdout flag also changes other communications",
                ),
                Assumption("monotonicity: nobody is contacted because they were put in holdout", testable=False),
            ]
        if rollout_on:
            assumptions.append(
                Assumption(
                    "rollout: contacted holdouts responded within the stated range (leaked_response), "
                    "to the same contact as the campaign's",
                    testable=False,
                    note=", ".join(f"{a}: {lo:g} to {hi:g} times the others" for a, (lo, hi) in self.response_.items()),
                )
            )
        self.per_arm_ = per_arm
        arms = pd.DataFrame(
            [
                {
                    "arm": arm,
                    "n": info["n"],
                    "n_holdout": info["n"] - info["n_campaign"],
                    "n_campaign": info["n_campaign"],
                    "holdout_share": 1 - info["n_campaign"] / info["n"],
                    "planned_holdout_share": dz.planned_share(arm),
                    "holdout_mean": info["holdout_mean"],
                    "contamination": info.get("contamination", np.nan),
                    "non_delivery": info.get("non_delivery", np.nan),
                    "first_stage_F": info.get("first_stage_F", np.nan),
                }
                for arm, info in per_arm.items()
            ]
        ).set_index("arm")
        return CampaignResult(
            arms=arms,
            rollout=details_table(rollout) if rollout_on else None,
            weak_f=self.weak_f,
            dof=dof,
            query=query,
            estimate=table,
            uncertainty=None,
            diagnostics=diag,
            assumptions=tuple(assumptions),
            provenance=self._provenance(),
        )

    def _rollout_note(self) -> str:
        note = (
            "the campaign as delivered against contacting nobody; estimate if contacted holdouts responded like "
            "the others, interval over the stated range of their response"
        )
        return note if self.exact_records_ else note + " and the missing or doubtful contact records"

    # ------------------------------------------------------------------ comparisons
    def _spread(self, v: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float, float]:
        """Of the means of ``v`` among rows ``a`` and ``b``: independent units, variances and covariance.

        The units are customers or clusters, of which unequal ones count as
        fewer (see ``cluster_factors``). One unit does not show how much
        units differ: its variance is NaN.
        """
        counts, sums = [], []
        both = a | b
        split = self.groups_ is not None and not assigned_whole(a[both].astype(float), self.groups_[both])
        for side in (a, b):
            dev = (v[side] - v[side].mean()) / side.sum()
            k = len(dev) if self.groups_ is None else len(np.unique(self.groups_[side]))
            factor = k / (k - 1) if k > 1 else np.nan
            if self.groups_ is not None and k > 1:
                factor, free = cluster_factors(pd.factorize(self.groups_[side])[0], split)
                k = 1 + (free / 2 if split else free)  # the two sides have the same clusters: count them once
            dev = dev * np.sqrt(factor)
            if self.groups_ is not None:
                dev = np.bincount(self.groups_[side], dev, self.groups_.max() + 1)
            counts.append(k)
            sums.append(dev)
        cov = 0.0 if self.groups_ is None else float(sums[0] @ sums[1])
        return *counts, float(sums[0] @ sums[0]), float(sums[1] @ sums[1]), cov

    def _difference(self, v: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        """Mean of ``v`` among rows ``a`` minus among rows ``b``, its error and Welch's degrees of freedom."""
        if not (a.any() and b.any()):
            return float("nan"), float("nan"), float("nan")
        se, dof = self._welch(*self._spread(v, a, b))
        # without any variation, nothing shows how much customers differ
        return float(v[a].mean() - v[b].mean()), se if np.ptp(v[a | b]) > 0 else float("nan"), dof

    @staticmethod
    def _welch(ka: float, kb: float, va: float, vb: float, cov: float) -> tuple[float, float]:
        """Error of the difference and degrees of freedom."""
        dof = (va + vb) ** 2 / (va**2 / (ka - 1) + vb**2 / (kb - 1)) if va + vb > 0 else np.inf
        return float(np.sqrt(max(va + vb - 2 * cov, 0.0))), float(dof)

    @staticmethod
    def _pooled(ka: float, kb: float, va: float, vb: float) -> float:
        """The spread of both sides together."""
        return float(np.nansum([va * ka * (ka - 1), vb * kb * (kb - 1)]) / (ka + kb - 2))

    def _p_value(self, v: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        """Two-sided p-value of a difference in means: the larger of Welch's and Student's.

        Either alone is far too small for rare values in groups of very
        different size. With one customer on a side, only Student's is known.
        The p-value is NaN with one on both, and with one cluster on either,
        because clusters can differ much in size. Missing values (of the
        model score) are left out.
        """
        known = ~np.isnan(v)
        a, b = a & known, b & known
        if not (a.any() and b.any()):
            return float("nan")
        gap = float(v[a].mean() - v[b].mean())
        if abs(gap) <= 1e-12 * max(np.abs(v[a]).max(), np.abs(v[b]).max()):
            return 1.0
        ka, kb, va, vb, cov = self._spread(v, a, b)
        if ka + kb < 3 or (self.groups_ is not None and min(ka, kb) <= 1):
            return float("nan")
        equal = np.sqrt(max(self._pooled(ka, kb, va, vb) * (1 / ka + 1 / kb) - 2 * np.nan_to_num(cov), 0.0))
        se, dof = self._welch(ka, kb, va, vb, cov)
        tests = [(equal, ka + kb - 2)] + ([(se, dof)] if np.isfinite(se) else [])
        return float(max(2 * stats.t.sf(abs(gap) / s, k) if s > 0 else 0.0 for s, k in tests))

    def _clear_differences(self, columns, smd: pd.Series, a: np.ndarray, b: np.ndarray, alpha: float) -> dict:
        """The smallest p-value (Bonferroni; NaN if none is known), and the largest |SMD| with one below ``alpha``."""
        p = np.array([self._p_value(x, a, b) for x in columns]) * len(smd)
        clear = smd.abs().to_numpy()[p < alpha]
        smallest = float(min(1.0, np.nanmin(p))) if np.isfinite(p).any() else float("nan")
        return {"p_value": smallest, "clear_smd": float(clear.max(initial=0.0))}

    def _group_difference(self, arm, ref, zval) -> tuple[float, float, float]:
        return self._difference(self.y_, *((self.s_ == s) & (self.z_ == zval) for s in (arm, ref)))

    def _holdout_difference(self, arm, ref) -> tuple[float, float, float]:
        return self._group_difference(arm, ref, 0)

    def _naive(self, rows: np.ndarray, kind: str) -> tuple[float, float, float]:
        z, d = self.z_, self.d_
        if kind == "per_protocol":
            a, b = rows & (z == 1) & (d == 1), rows & (z == 0) & (d == 0)
        else:
            a, b = rows & (d == 1), rows & (d == 0)
        if a.sum() < 2 or b.sum() < 2:
            return float("nan"), float("nan"), float("nan")
        return self._difference(self.y_, a, b)

    # ------------------------------------------------------------------ checks
    def _records_check(self, arm, rows) -> Check:
        lost = np.isnan(self.d_[rows])
        z = self.z_[rows]
        share = {"holdout": float(lost[z == 0].mean()), "campaign": float(lost[z == 1].mean())}
        return Check(
            f"contact_records[{arm}]",
            "warn",
            share,
            message=f"contact is not recorded for {share['holdout']:.1%} of holdouts and {share['campaign']:.1%} of "
            "campaign customers; rates below use the recorded ones, and the CACE and rollout intervals cover both "
            "extremes",
        )

    def _compliance_checks(self, arm, rows, k0, n0, k1, n1) -> list[Check]:
        out = []
        c_lo, c_hi = _wilson(k0, n0)
        rate = k0 / n0
        out.append(
            Check(
                f"contamination[{arm}]",
                "warn" if rate > self.contamination_threshold else "pass",
                {"rate": rate, "ci95": [c_lo, c_hi], "contacted_holdouts": k0, "holdouts": n0},
                threshold=self.contamination_threshold,
                message=f"{k0} of {n0} holdouts were contacted ({rate:.1%}, 95% CI {c_lo:.1%} to {c_hi:.1%})"
                + ("; the ITT is diluted, see the CACE" if rate > self.contamination_threshold else ""),
            )
        )
        nd = k1 / n1
        out.append(
            Check(
                f"non_delivery[{arm}]",
                "warn" if nd > self.non_delivery_threshold else "pass",
                {"rate": nd, "ci95": list(_wilson(k1, n1)), "not_contacted": k1, "campaign": n1},
                threshold=self.non_delivery_threshold,
                message=f"{k1} of {n1} campaign customers were not contacted ({nd:.1%})",
            )
        )
        # who was contaminated: contaminated vs clean holdouts on covariates and the model score
        z, d = self.z_[rows], self.d_[rows]
        hold = z == 0
        cont, clean = hold & (d == 1), hold & (d == 0)
        if self.X_.shape[1] == 0 and self.score_ is None:
            out.append(Check(f"who_contaminated[{arm}]", "not_run", None, message="no covariates or score to compare"))
        elif cont.sum() >= 20 and clean.sum() >= 20:
            parts = []
            if self.X_.shape[1]:
                parts.append(standardized_mean_differences(self.X_[rows], list(self.cov_names_), cont, clean))
            if self.score_ is not None:
                score = self.score_[rows]
                known = ~np.isnan(score)
                groups = cont[known], clean[known]
                parts.append(standardized_mean_differences(score[known, None], ["model score"], *groups))
            smd = pd.concat(parts)
            chk = balance_check(smd, f"who_contaminated[{arm}]", weighted=False)
            worst = smd.abs().max() if len(smd) else 0.0
            held = rows & (self.z_ == 0)
            groups = held & (self.d_ == 1), held & (self.d_ == 0)
            columns = self.X_.T if self.score_ is None else [*self.X_.T, self.score_]
            clear = self._clear_differences(columns, smd, *groups, 0.05)
            bad = clear["clear_smd"] > SMD_THRESHOLD  # in small groups a large difference can be chance
            msg = (
                f"contaminated and clean holdouts differ (largest |SMD| {worst:.2f}): contamination was not "
                "random, so per-protocol and as-treated comparisons are biased; ITT and CACE are not affected"
                if bad
                else f"contaminated and clean holdouts do not clearly differ (largest |SMD| {worst:.2f})"
            )
            value = {**(chk.value or {}), **clear}
            status = "warn" if bad else "pass"
            if chk.status == "not_run":
                status, msg = "not_run", "no covariate or score to compare"
            elif np.isnan(clear["p_value"]):
                status, msg = "not_run", "the contaminated or the clean holdouts are all in one cluster"
            out.append(Check(chk.name, status, value, chk.threshold, msg))
        else:
            out.append(
                Check(
                    f"who_contaminated[{arm}]",
                    "not_run",
                    int(cont.sum()),
                    message="fewer than 20 contaminated (or clean) holdouts to compare",
                )
            )
        return out

    def _design_checks(self, arm, rows) -> list[Check]:
        out = []
        z = self.z_[rows]
        if self.X_.shape[1]:
            smd = standardized_mean_differences(self.X_[rows], list(self.cov_names_), z == 1, z == 0)
            chk = balance_check(smd, f"holdout_balance[{arm}]", weighted=False)
            groups = rows & (self.z_ == 1), rows & (self.z_ == 0)
            clear = self._clear_differences(self.X_.T, smd, *groups, 0.001)
            out.append(
                Check(
                    chk.name,
                    chk.status,
                    {**chk.value, **clear},
                    chk.threshold,
                    "pre-period covariates are balanced between holdout and campaign (A1)"
                    if chk.status == "pass"
                    else "holdout and campaign differ before the campaign: check A1",
                )
            )
        share = self.design.planned_share(arm)
        if share is not None:
            n, k = len(z), int((z == 0).sum())
            p, how = float(stats.binomtest(k, n, share).pvalue), "exact test"
            if self.groups_ is not None:
                size = np.bincount(self.groups_[rows])
                held = np.bincount(self.groups_[rows], z == 0)[size > 0]
                size = size[size > 0]
                if assigned_whole(z.astype(float), self.groups_[rows]):
                    # assigned as a whole, up to a few mistakes: a share of clusters or of customers can be meant
                    is_held = held > size / 2
                    gap = abs(k - share * n) / np.sqrt(share * (1 - share) * (size.astype(float) ** 2).sum())
                    exact = stats.binomtest(int(is_held.sum()), len(size), share).pvalue
                    p, how = float(max(exact, 2 * stats.norm.sf(gap))), "by cluster"
                    if abs(k - share * n) > size.max() and is_held.any() and not is_held.all():
                        # not the share of customers, to within a cluster: then the clusters of both groups have similar
                        # sizes, unless customers are missing from one group
                        alike = stats.mannwhitneyu(size[is_held], size[~is_held], method="asymptotic").pvalue
                        p = float(np.fmin(p, alike))
            bad = p < self.srm_alpha
            out.append(
                Check(
                    f"sample_ratio[{arm}]",
                    "warn" if bad else "pass",
                    {"holdout_share": k / n, "planned": share, "p_value": p},
                    threshold=self.srm_alpha,
                    message=f"holdout share {k / n:.2%} against {share:.2%} planned ({how}, p = {p:.2g})"
                    + ("; a sample ratio mismatch suggests an assignment problem" if bad else ""),
                )
            )
        return out

    def _variance_reduction_check(self, arm, se_adj: float, raw_fit: dict, k: int) -> Check:
        i = raw_fit["z"][k]
        se_raw = float(np.sqrt(raw_fit["cov"][i, i]))
        ratio = se_adj / se_raw if se_raw > 0 else float("nan")
        vr = 1 - ratio**2
        worse = ratio > 1.02
        how = "CUPAC prediction" if self.adjust == "cupac" else "covariates"
        return Check(
            f"variance_reduction[{arm}]",
            "warn" if worse else "pass",
            {"se_adjusted": se_adj, "se_unadjusted": se_raw, "se_ratio": ratio, "variance_reduction": vr},
            threshold=1.02,
            message=(
                f"adjusting for the {how} made the ITT's standard error larger (ratio {ratio:.2f}): "
                "the covariates carry little signal for this many parameters; use fewer, or adjust='cupac'"
                if worse
                else f"adjusting for the {how} cut the ITT's variance by {vr:.0%} (SE ratio {ratio:.2f}); "
                f"a similar test can be planned with r2={max(vr, 0):.2f}"
            ),
        )

    def _contamination_gap_check(self, arm, ref, a, r) -> Check:
        gap = a["contamination"] - r["contamination"]
        n1, n0 = a["n_holdout"], r["n_holdout"]
        if self.groups_ is None:
            pooled = (a["k_contaminated"] + r["k_contaminated"]) / (n1 + n0)
            se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
            p = float(2 * stats.norm.sf(abs(gap) / se)) if se > 0 else 1.0
        else:
            known = (self.z_ == 0) & ~np.isnan(self.d_)
            p = self._p_value(self.d_, *(known & (self.s_ == s) for s in (arm, ref)))
        bad = p < 0.05 and abs(gap) > 0.005
        return Check(
            f"contamination_gap[{arm} - {ref}]",
            "warn" if bad else "pass" if np.isfinite(p) else "not_run",
            {"gap": gap, "p_value": p},
            message=f"contamination differs by {gap:+.1%} between arms (p = {p:.2g})"
            + (
                "; the ITT model effect describes the test as run, not a rollout: read the rollout effect"
                if bad
                else ""
            ),
        )

    def _complier_gap_check(self, arm, ref, a, r) -> Check:
        gap = a["itt_contact"] - r["itt_contact"]
        bad = abs(gap) > 0.02
        return Check(
            f"cace_interaction[{arm} - {ref}]",
            "warn" if bad else "pass",
            {"complier_share_gap": gap},
            threshold=0.02,
            message=f"complier shares differ by {gap:+.1%}"
            + (
                ": the CACE model effect compares different complier populations and mixes the model's targeting "
                "with that difference; read the rollout effect"
                if bad
                else ""
            ),
        )

    def _overlap_and_timing_checks(self) -> list[Check]:
        dz, f = self.design, self.frame_
        out = []
        if dz.selected_by_both is not None:
            share = float(f[dz.selected_by_both].astype(bool).mean())
            out.append(
                Check(
                    "arm_overlap",
                    "warn" if share > 0 else "pass",
                    share,
                    message=f"{share:.1%} of customers were picked by more than one method"
                    + ("; the arms are not independent draws from the base (A2)" if share > 0 else ""),
                )
            )
        if dz.contacted_at is not None and dz.assigned_at is not None:
            contacted = f[dz.contacted] == 1 if dz.contacted is not None else pd.Series(True, index=f.index)
            early = contacted & (f[dz.contacted_at] < f[dz.assigned_at])
            late = contacted & (f[dz.contacted_at] > f[dz.window_end]) if dz.window_end is not None else early & False
            n_bad = int(early.sum() + late.sum())
            out.append(
                Check(
                    "timing",
                    "warn" if n_bad else "pass",
                    {"before_assignment": int(early.sum()), "after_window": int(late.sum())},
                    message=f"{int(early.sum())} contacts before assignment and {int(late.sum())} after the outcome "
                    "window" + ("; they cannot be part of the campaign" if n_bad else ""),
                )
            )
        return out
