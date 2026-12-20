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
from sklearn.ensemble import HistGradientBoostingRegressor

from ..core.base import Estimator
from ..core.campaign import FactorialCampaign
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import design_matrix
from ..core.graph import Graph
from ..core.query import CampaignEffects, Query
from ..core.result import Assumption, Check, Diagnostics, Result
from ..estimation.iv import anderson_rubin, first_stage, ols, tsls
from ..validate.balance import balance_check, standardized_mean_differences
from ._power_math import check_alternative, z_for_power
from .cuped import fill_missing


@dataclass(frozen=True)
class CampaignResult(Result):
    """A table of campaign effects (one row per quantity) with the design's diagnostics.

    ``estimate`` is the table: ``estimate``, ``se``, ``ci_low``, ``ci_high``,
    ``estimand`` (ITT, CACE, descriptive or naive), ``causal`` (whether the row
    is a causal effect under the stated assumptions) and ``note``. ``arms``:
    one row per selection arm with its customers (``n``, ``n_holdout``,
    ``n_campaign``), the achieved and planned holdout share, the holdout
    mean, and, where recorded, contamination, non-delivery and first-stage F.
    """

    arms: pd.DataFrame | None = None

    def table(self) -> pd.DataFrame:
        return self.estimate

    def row(self, name: str) -> pd.Series:
        return self.estimate.loc[name]

    def mde(self, power: float = 0.8, alpha: float = 0.05, alternative: str = "two-sided") -> pd.DataFrame:
        """The smallest effect each causal row could have detected, from this test's own standard errors.

        ``mde = x * se``, with ``x`` the standardised effect a z-test at level
        ``alpha`` detects with probability ``power`` (2.80 for 80% power at
        5%, two-sided). This is the sensitivity of the finished test. Power at
        the estimated effect ("observed power") is not given: it is a
        function of the p-value and says nothing new (docs/design.md, 10.9).
        """
        check_alternative(alternative)
        x = abs(z_for_power(power, alpha, alternative))
        t = self.estimate.loc[self.estimate["causal"].astype(bool), ["estimate", "se", "estimand"]].copy()
        t["mde"] = x * t["se"]
        return t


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
    estimands : ("itt",) or ("itt", "cace")
        CACE needs the design's ``contacted`` column.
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
        Robust errors for the ITT (two-stage least squares uses HC1 for HC2).
    cluster : column, optional
        Cluster-robust errors (for example by customer across waves).
    contamination_threshold, non_delivery_threshold : float
        Rates above which the contamination and non-delivery checks warn.
    weak_f : float
        First-stage F below which the CACE uses the Anderson-Rubin interval.
    srm_alpha : float
        P-value below which the sample ratio check warns (default 0.001).
    level : float
        Confidence level of the table's intervals.
    """

    def __init__(
        self,
        design: FactorialCampaign,
        estimands: Iterable[str] = ("itt", "cace"),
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

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        est = tuple(self.estimands)
        if not set(est) <= {"itt", "cace"} or "itt" not in est:
            raise ValueError("estimands are ('itt',) or ('itt', 'cace')")
        if self.adjust not in (None, "lin", "cupac"):
            raise ValueError("adjust is None, 'lin' or 'cupac'")
        if self.missing not in (None, "indicator"):
            raise ValueError("missing is None or 'indicator'")
        dz = self.design
        if "cace" in est and dz.contacted is None:
            raise ValueError("the CACE needs the design's contacted column")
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
        if self.d_ is not None and set(np.unique(self.d_)) - {0.0, 1.0}:
            raise ValueError(f"{dz.contacted!r} must be 0/1")
        self.s_ = frame[dz.selection].to_numpy()
        self.arms_ = dz.arms(frame)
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
        self.groups_ = frame[self.cluster].to_numpy() if self.cluster is not None else None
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
                Xc[rows] = self.Xadj_[rows] - self.Xadj_[rows].mean(axis=0)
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
        fit = ols(self.y_, np.column_stack(cols), self.cov_type, self.groups_)
        return {"beta": fit["beta"], "cov": fit["cov"], "base": base_idx, "z": z_idx}

    def _stacked_cace(self) -> dict:
        """Two-stage least squares for all arms at once: per arm, contact instrumented by assignment."""
        z = self.z_.astype(float)
        ind, cov = self._arm_blocks()
        D = np.column_stack([r * self.d_ for r in ind])
        Z = np.column_stack([r * z for r in ind])
        W = np.column_stack([*ind, *[Xc for Xc in cov if Xc.shape[1]]])
        ct = "HC1" if self.cov_type == "HC2" else self.cov_type
        fit = tsls(self.y_, D, Z, W, ct, self.groups_)
        k = len(ind)
        return {"beta": fit["beta"][:k], "cov": fit["cov"][:k, :k]}

    def _arm_iv(self, rows: np.ndarray) -> dict:
        """First stage and Anderson-Rubin set within one arm."""
        y, z, d = self.y_[rows], self.z_[rows].astype(float), self.d_[rows]
        g = self.groups_[rows] if self.groups_ is not None else None
        W = np.ones((len(y), 1))
        if self.Xadj_.shape[1]:
            W = np.column_stack([W, self.Xadj_[rows] - self.Xadj_[rows].mean(axis=0)])
        ct = "HC1" if self.cov_type == "HC2" else self.cov_type
        fs = first_stage(d, z, W, ct, g)
        out = {"first_stage_F": fs["F"], "itt_contact": float(fs["coef"][0]), "ar": None}
        if abs(fs["coef"][0]) >= 1e-12:
            out["ar"] = anderson_rubin(y, d, z, W, self.level, ct, g)
        return out

    # ------------------------------------------------------------------ estimate
    def _estimate(self, query: Query) -> Result:
        if not isinstance(query, CampaignEffects):
            raise TypeError("CampaignEstimator answers CampaignEffects queries")
        if query.outcome is not None and query.outcome != self.outcome_:
            raise ValueError(f"fitted for outcome {self.outcome_!r}")
        zq = stats.norm.ppf(0.5 + self.level / 2)
        rows_out: list[dict] = []
        checks: list[Check] = []
        per_arm: dict[Any, dict] = {}
        cace_on = "cace" in tuple(self.estimands)

        def add(name, est, se, estimand, causal, note="", ci=None):
            lo, hi = ci if ci is not None else (est - zq * se, est + zq * se)
            rows_out.append(
                {
                    "quantity": name,
                    "estimate": est,
                    "se": se,
                    "ci_low": lo,
                    "ci_high": hi,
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
        raw_fit = self._stacked_itt(adjusted=False) if self.Xadj_.shape[1] else None
        cace_fit = self._stacked_cace() if cace_on else None
        bI, VI = itt_fit["beta"], itt_fit["cov"]
        for k, arm in enumerate(self.arms_):
            rows = self.s_ == arm
            info: dict[str, Any] = {"n": int(rows.sum()), "n_campaign": int((self.z_[rows] == 1).sum())}
            i0, i1 = itt_fit["base"][k], itt_fit["z"][k]
            itt, base = float(bI[i1]), float(bI[i0])  # base: holdout mean (at the arm's covariate mean, with Lin)
            Vb = VI[np.ix_([i0, i1], [i0, i1])]
            grad = np.array([-itt / base**2, 1 / base]) if base != 0 else np.zeros(2)
            info.update(
                itt=itt,
                se=float(np.sqrt(VI[i1, i1])),
                holdout_mean=base,
                lift=itt / base if base != 0 else float("nan"),
                lift_se=float(np.sqrt(grad @ Vb @ grad)) if base != 0 else float("nan"),
                itt_index=i1,
                arm_index=k,
            )
            if raw_fit is not None:
                checks.append(self._variance_reduction_check(arm, info["se"], raw_fit, k))
            add(
                f"campaign effect ({arm}), ITT",
                info["itt"],
                info["se"],
                "ITT",
                True,
                "campaign as executed, contamination and non-delivery included",
            )
            if self.binary_:
                add(
                    f"relative lift ({arm}), ITT",
                    info["lift"],
                    info["lift_se"],
                    "ITT",
                    True,
                    "ITT / holdout rate (delta method)",
                )
            add(
                f"incremental total ({arm}), ITT",
                info["itt"] * info["n_campaign"],
                info["se"] * info["n_campaign"],
                "ITT",
                True,
                "ITT x customers in the campaign group",
            )
            if self.d_ is not None:
                z, d = self.z_[rows], self.d_[rows]
                k0, n0 = int(d[z == 0].sum()), int((z == 0).sum())
                k1, n1 = int((1 - d[z == 1]).sum()), int((z == 1).sum())
                info["contamination"], info["non_delivery"] = k0 / n0, k1 / n1
                info["n_holdout"] = n0
                info["k_contaminated"] = k0
                checks += self._compliance_checks(arm, rows, k0, n0, k1, n1)
            if cace_on:
                info.update(self._arm_iv(rows))
                if info["ar"] is None:
                    info.update(cace=float("nan"), cace_se=float("nan"))
                else:
                    info.update(cace=float(cace_fit["beta"][k]), cace_se=float(np.sqrt(cace_fit["cov"][k, k])))
                ar = info["ar"]
                weak = info["first_stage_F"] < self.weak_f
                if ar is not None and weak:
                    ci = ar.as_interval()
                    note = f"weak first stage (F = {info['first_stage_F']:.1f}); Anderson-Rubin set ({ar.shape})"
                else:
                    ci, note = None, "effect of contact on compliers"
                add(f"campaign effect ({arm}), CACE", info["cace"], info["cace_se"], "CACE", True, note, ci)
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
            add(
                f"model effect ({arm} - {ref}), ITT",
                a["itt"] - r["itt"],
                float(np.sqrt(VI[ia, ia] + VI[ir, ir] - 2 * VI[ia, ir])),
                "ITT",
                True,
                "difference in campaign effects between arms: the policies as executed",
            )
            if cace_on and np.isfinite(a.get("cace", np.nan)) and np.isfinite(r.get("cace", np.nan)):
                Vc, ka, kr = cace_fit["cov"], a["arm_index"], r["arm_index"]
                add(
                    f"model effect ({arm} - {ref}), CACE",
                    a["cace"] - r["cace"],
                    float(np.sqrt(max(Vc[ka, ka] + Vc[kr, kr] - 2 * Vc[ka, kr], 0.0))),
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
            if self.d_ is not None:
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

        table = pd.DataFrame(rows_out).set_index("quantity")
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
        if cace_on:
            assumptions += [
                Assumption(
                    "exclusion: assignment affects the outcome only through contact",
                    testable=False,
                    note="fails if the holdout flag also changes other communications",
                ),
                Assumption("monotonicity: nobody is contacted because they were put in holdout", testable=False),
            ]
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
            query=query,
            estimate=table,
            uncertainty=None,
            diagnostics=diag,
            assumptions=tuple(assumptions),
            provenance=self._provenance(),
        )

    # ------------------------------------------------------------------ comparisons
    def _mean_se(self, mask: np.ndarray) -> tuple[float, float]:
        y = self.y_[mask]
        return float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y)))

    def _group_difference(self, arm, ref, zval) -> tuple[float, float]:
        m1, s1 = self._mean_se((self.s_ == arm) & (self.z_ == zval))
        m0, s0 = self._mean_se((self.s_ == ref) & (self.z_ == zval))
        return m1 - m0, float(np.hypot(s1, s0))

    def _holdout_difference(self, arm, ref) -> tuple[float, float]:
        return self._group_difference(arm, ref, 0)

    def _naive(self, rows: np.ndarray, kind: str) -> tuple[float, float]:
        y, z, d = self.y_[rows], self.z_[rows], self.d_[rows]
        if kind == "per_protocol":
            a, b = (z == 1) & (d == 1), (z == 0) & (d == 0)
        else:
            a, b = d == 1, d == 0
        if a.sum() < 2 or b.sum() < 2:
            return float("nan"), float("nan")
        se = np.sqrt(y[a].var(ddof=1) / a.sum() + y[b].var(ddof=1) / b.sum())
        return float(y[a].mean() - y[b].mean()), float(se)

    # ------------------------------------------------------------------ checks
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
        if cont.sum() >= 20 and clean.sum() >= 20:
            X = self.X_[rows]
            names = list(self.cov_names_)
            if self.score_ is not None:
                X = np.column_stack([X, self.score_[rows]])
                names.append("model score")
            smd = standardized_mean_differences(X, names, cont, clean)
            chk = balance_check(smd, f"who_contaminated[{arm}]", weighted=False)
            worst = smd.abs().max() if len(smd) else 0.0
            msg = (
                f"contaminated and clean holdouts differ (largest |SMD| {worst:.2f}): contamination was not "
                "random, so per-protocol and as-treated comparisons are biased; ITT and CACE are not affected"
                if chk.status == "warn"
                else f"contaminated and clean holdouts look alike (largest |SMD| {worst:.2f})"
            )
            out.append(Check(chk.name, chk.status, chk.value, chk.threshold, msg))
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
            out.append(
                Check(
                    chk.name,
                    chk.status,
                    chk.value,
                    chk.threshold,
                    "pre-period covariates are balanced between holdout and campaign (A1)"
                    if chk.status == "pass"
                    else "holdout and campaign differ before the campaign: check A1",
                )
            )
        share = self.design.planned_share(arm)
        if share is not None:
            n, k = len(z), int((z == 0).sum())
            p = float(stats.binomtest(k, n, share).pvalue)
            bad = p < self.srm_alpha
            out.append(
                Check(
                    f"sample_ratio[{arm}]",
                    "warn" if bad else "pass",
                    {"holdout_share": k / n, "planned": share, "p_value": p},
                    threshold=self.srm_alpha,
                    message=f"holdout share {k / n:.2%} against {share:.2%} planned (exact test p = {p:.2g})"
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
        pooled = (a["k_contaminated"] + r["k_contaminated"]) / (n1 + n0)
        se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
        p = float(2 * stats.norm.sf(abs(gap) / se)) if se > 0 else 1.0
        bad = p < 0.05 and abs(gap) > 0.005
        return Check(
            f"contamination_gap[{arm} - {ref}]",
            "warn" if bad else "pass",
            {"gap": gap, "p_value": p},
            message=f"contamination differs by {gap:+.1%} between arms (p = {p:.2g})"
            + ("; the ITT model effect is still valid, but on any other scale the gap biases it" if bad else ""),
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
                "with that difference; prefer the ITT model effect"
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
            contacted = f[dz.contacted].astype(bool) if dz.contacted is not None else pd.Series(True, index=f.index)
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
