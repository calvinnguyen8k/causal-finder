# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Average effects of a discrete treatment: ATE, ATT and ATC.

- :class:`DifferenceInMeans`: randomised experiments.
- :class:`RegressionAdjustment`: per-arm least squares, then averaging the
  predicted outcomes (g-computation; Lin, 2013, under randomisation).
- :class:`IPW`: inverse propensity weighting (Hajek or Horvitz-Thompson).
- :class:`AIPW`: augmented IPW, the doubly robust estimator, with
  cross-fitted nuisance models (Robins, Rotnitzky and Zhao, 1994;
  Chernozhukov et al., 2018).

All handle any number of arms: models are fitted once per arm, and any
contrast ``(arm, reference)`` is answered from the fitted state.

Standard errors come from each estimator's influence function and target the
population the units were drawn from. For the effect on the units at hand
(``scope="sample"``) they are conservative.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np

from ..core.base import Estimator
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import gram_inverse, is_collinear, least_squares, orthonormal, standardiser
from ..core.graph import Graph
from ..core.query import ATE, Query
from ..core.random import check_random_state
from ..core.result import Assumption, Check, Result
from ..validate.balance import balance_check, standardized_mean_differences
from ..validate.overlap import overlap_arm_weights, overlap_checks, overlap_population_check, overlap_weights
from ..validate.sensitivity import ScoreElements
from ._common import (
    Prepared,
    base_assumptions,
    check_query,
    default_query,
    effect_result,
    interference_check,
    population_mask,
    prepare,
)
from .nuisance import describe, make_model
from .sensitivity import SensitivityMixin


# --------------------------------------------------------------------------- difference in means
class DifferenceInMeans(Estimator):
    """``mean(Y | arm) - mean(Y | reference)`` with Neyman's standard error.

    Unbiased for the ATE (and, by randomisation, the ATT and ATC) when
    treatment is randomised. It uses no covariates; when the data declares
    some, their balance between arms is reported as a check on the
    randomisation.

    Parameters
    ----------
    covariates : columns, optional
        Covariates to check balance on (default: the data's covariates).
    """

    def __init__(self, covariates: Iterable[Hashable] | None = None) -> None:
        self.covariates = covariates

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        self.prep_ = prepare(data, None, self.covariates, adjust=False)

    def _default_query(self) -> Query:
        return default_query(self.prep_)

    def _estimate(self, query: Query) -> Result:
        prep = self.prep_
        query = check_query(query, prep)
        a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
        ya, yb = prep.y[prep.t == a], prep.y[prep.t == b]
        if len(ya) < 2 or len(yb) < 2:
            raise ValueError("each arm needs at least two units")
        est = ya.mean() - yb.mean()
        se = np.sqrt(ya.var(ddof=1) / len(ya) + yb.var(ddof=1) / len(yb))
        checks: list[Check | None] = list(prep.checks)
        if prep.X.shape[1]:
            smd = standardized_mean_differences(prep.X, prep.feature_names, prep.t == a, prep.t == b)
            checks.append(balance_check(smd, "randomization_balance", weighted=False))
        checks.append(interference_check(prep))
        return effect_result(
            query, est, se, "analytic", checks, base_assumptions(prep, randomized=True), self._provenance()
        )


# --------------------------------------------------------------------------- regression adjustment
class RegressionAdjustment(Estimator):
    """G-computation with a least-squares outcome model per arm.

    Fits ``Y ~ X`` separately in each arm and averages the difference of the
    predicted outcomes over the target population. With a randomised
    treatment it is consistent even when the linear model is wrong (Lin,
    2013); with an observational treatment it needs the linear model to be
    right for each arm. For flexible outcome models use :class:`AIPW` or
    ``DML``, which stay valid when the outcome model is learned.

    The standard error comes from the influence function of the per-arm
    least-squares fits and of the averaging (heteroskedasticity-robust).

    Parameters
    ----------
    covariates : columns, optional
        The adjustment set. Default: from ``graph`` if one is passed to
        ``fit``, otherwise the data's covariates.
    """

    def __init__(self, covariates: Iterable[Hashable] | None = None) -> None:
        self.covariates = covariates

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        prep = prepare(data, graph, self.covariates)
        Z = np.column_stack([np.ones(len(prep.y)), prep.X])
        T = standardiser(Z)
        self.Z_, self._Z = Z, Z @ T
        Z = self._Z
        self.coef_, self.bread_, self.rank_deficient_ = {}, {}, []  # in the covariates' own units
        self._fits = {}  # the same on the columns of _Z
        for k, _ in enumerate(prep.arms):
            m = prep.t == k
            Zk = Z[m]
            if Zk.shape[0] <= Zk.shape[1]:
                raise ValueError(
                    f"arm {prep.arms[k]!r} has {Zk.shape[0]} units for {Zk.shape[1]} coefficients; use fewer covariates"
                )
            if is_collinear(Zk):
                self.rank_deficient_.append(prep.arms[k])
            self._fits[k] = b, G = least_squares(Zk, prep.y[m]), gram_inverse(Zk)
            self.coef_[k], self.bread_[k] = T @ b, T @ G @ T.T
        self.prep_ = prep

    def _default_query(self) -> Query:
        return default_query(self.prep_)

    def _estimate(self, query: Query) -> Result:
        prep = self.prep_
        query = check_query(query, prep)
        a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
        Z, y, n = self._Z, prep.y, len(prep.y)
        pop = population_mask(prep, query, a, b)
        m_i = Z @ (self._fits[a][0] - self._fits[b][0])
        est = float(m_i[pop].mean())
        c = Z[pop].mean(axis=0)
        psi = np.where(pop, (m_i - est) * n / pop.sum(), 0.0)
        for k, sign in ((a, 1.0), (b, -1.0)):
            in_k = prep.t == k
            coef, bread = self._fits[k]
            r = y - Z @ coef
            psi = psi + sign * np.where(in_k, n * r * (Z @ (bread @ c)), 0.0)
        se = float(np.sqrt(np.mean(psi**2) / n))
        checks: list[Check | None] = list(prep.checks)
        if self.rank_deficient_:
            checks.append(
                Check(
                    "collinearity",
                    "warn",
                    [str(x) for x in self.rank_deficient_],
                    message="the covariates are collinear within some arms; predictions there extrapolate",
                )
            )
        if prep.X.shape[1]:
            smd = standardized_mean_differences(prep.X, prep.feature_names, prep.t == a, prep.t == b)
            raw = balance_check(smd, "raw_balance", weighted=False)
            checks.append(
                Check(
                    "raw_balance",
                    "pass",
                    raw.value,
                    raw.threshold,
                    message=f"before adjustment (informational, adjustment is what corrects it): {raw.message}",
                )
            )
        checks.append(interference_check(prep))
        assumptions = base_assumptions(prep) + [
            Assumption(
                "the outcome is linear in the covariates within each arm",
                testable=True,
                status="not needed for consistency under randomisation (Lin, 2013); needed otherwise",
            )
        ]
        return effect_result(query, est, se, "influence-function", checks, assumptions, self._provenance())


# --------------------------------------------------------------------------- cross-fitted nuisances
def model_matrix(prep: Prepared) -> np.ndarray:
    """The adjustment covariates, or a constant column when there are none (models need a feature)."""
    return prep.X if prep.X.shape[1] else np.ones((len(prep.y), 1))


def crossfit_arms(
    data: CausalData,
    prep: Prepared,
    X: np.ndarray,
    n_folds: int,
    seed: int,
    outcome_model: Any = None,
    propensity_model: Any = None,
) -> dict[str, Any]:
    """Out-of-fold outcome predictions for every arm (``mu``, n x K) and arm probabilities (``e``, n x K).

    Folds are stratified by arm (and grouped by unit in panels); ``n_folds=1``
    fits on all rows. A model given as ``None`` is skipped.
    """
    n, K = len(prep.y), len(prep.arms)
    if n_folds == 1:
        folds = [(np.arange(n), np.arange(n))]
    else:
        folds = list(data.folds(n_folds, random_state=seed, stratify=prep.treatment))
    rep: dict[str, Any] = {"folds": folds}
    if propensity_model is not None:
        pm = make_model(propensity_model, "binary" if K == 2 else "categorical", seed)
        if not hasattr(pm, "predict_proba"):
            raise ValueError("the propensity model must give probabilities (predict_proba)")
        rep["e"], _ = predict_out_of_fold(pm, X, prep.t, folds, proba=True, classes=list(range(K)))
    if outcome_model is not None:
        mu = np.empty((n, K))
        for k in range(K):
            om = make_model(outcome_model, prep.outcome_kind, seed)
            mu[:, k], _ = predict_out_of_fold(om, X, prep.y, folds, fit_mask=prep.t == k)
        rep["mu"] = mu
    return rep


class _CrossFitted(Estimator):
    """Shared fitting for IPW, AIPW and DML(IRM): per-arm outcome models and a propensity model."""

    _needs_outcome = True
    _needs_propensity = True

    def _check_params(self) -> None:
        if not isinstance(self.n_folds, int | np.integer) or self.n_folds < self._min_folds:
            raise ValueError(f"n_folds must be an integer of at least {self._min_folds}")
        if not isinstance(self.n_rep, int | np.integer) or self.n_rep < 1:
            raise ValueError("n_rep must be a positive integer")
        if not 0 <= self.clip < 0.5:
            raise ValueError("clip must be in [0, 0.5)")

    _min_folds = 2

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        self._check_params()
        prep = prepare(data, graph, self.covariates)
        X = model_matrix(prep)
        rng = check_random_state(self.random_state)
        self.reps_ = []
        for _ in range(self.n_rep):
            seed = int(rng.integers(2**31 - 1))
            self.reps_.append(
                crossfit_arms(
                    data,
                    prep,
                    X,
                    self.n_folds,
                    seed,
                    self.outcome_model if self._needs_outcome else None,
                    self.propensity_model if self._needs_propensity else None,
                )
            )
        self.prep_ = prep
        self.nuisance_fit_ = self._nuisance_fit_check(self.reps_[0])

    def _default_query(self) -> Query:
        return default_query(self.prep_)

    def _clipped(self, e: np.ndarray, a: int, b: int, population: str = "all") -> tuple[np.ndarray, np.ndarray, int]:
        """Propensities clipped where a small one would inflate a weight, and how many units were clipped.

        The ATE weights by ``1 / e_a`` and ``1 / e_b``, so both are clipped to ``[clip, 1 - clip]``. The ATT
        weights reference units by ``e_a / e_b``: only a small ``e_b`` inflates a weight, so only ``e_b`` is
        clipped (from below). Raising a small ``e_a`` would instead give weight to reference units unlike any
        treated unit; with many such units (survey controls against a small programme) that biases the ATT.
        The ATC is the mirror image. Overlap weights are bounded and never clipped.
        """
        ea, eb = e[:, a], e[:, b]
        if population == "overlap":  # overlap weights are bounded: no clipping needed
            return ea, eb, 0
        lo, hi = self.clip, 1 - self.clip
        if population == "treated":
            return ea, np.maximum(eb, lo), int(np.sum(eb < lo))
        if population == "control":
            return np.maximum(ea, lo), eb, int(np.sum(ea < lo))
        n_clipped = int(np.sum((ea < lo) | (ea > hi) | (eb < lo) | (eb > hi)))
        return np.clip(ea, lo, hi), np.clip(eb, lo, hi), n_clipped

    def _nuisance_fit_check(self, rep: dict) -> Check:
        prep = self.prep_
        value: dict[str, Any] = {}
        bad = []
        if "mu" in rep:
            om = make_model(self.outcome_model, prep.outcome_kind)
            value["outcome_model"] = describe(om)
            for k, arm in enumerate(prep.arms):
                m = prep.t == k
                yk = prep.y[m]
                var = yk.var()
                r2 = 1 - np.mean((yk - rep["mu"][m, k]) ** 2) / var if var > 0 else np.nan
                value[f"outcome_r2[{arm}]"] = float(r2)
                if np.isfinite(r2) and r2 < -0.02:
                    bad.append(f"outcome model for arm {arm!r}")
        if "e" in rep:
            K = len(prep.arms)
            pm = make_model(self.propensity_model, "binary" if K == 2 else "categorical")
            value["propensity_model"] = describe(pm)
            e = np.clip(rep["e"], 1e-12, 1)
            ll = -np.mean(np.log(e[np.arange(len(prep.t)), prep.t]))
            freq = np.bincount(prep.t, minlength=K) / len(prep.t)
            ll0 = -np.mean(np.log(freq[prep.t]))
            skill = 1 - ll / ll0 if ll0 > 0 else np.nan
            value["propensity_log_loss"] = float(ll)
            value["propensity_skill"] = float(skill)
            if np.isfinite(skill) and skill < -0.02:
                bad.append("propensity model")
        cross = self.n_folds >= 2
        msg = "out-of-fold fit of the nuisance models" if cross else "in-sample fit of the nuisance models"
        if bad:
            msg = f"{', '.join(bad)} predict worse than a constant out of fold; choose another model"
        status = "warn" if bad or not cross else "pass"
        if not cross:
            msg += "; n_folds=1 means no cross-fitting, so flexible models can overfit and bias the estimate"
        return Check("nuisance_fit", status, value, threshold={"r2": -0.02, "skill": -0.02}, message=msg)

    def _weights_checks(self, a: int, b: int, query: ATE, ea: np.ndarray, eb: np.ndarray, n_clipped: int) -> list:
        prep = self.prep_
        in_a, in_b = prep.t == a, prep.t == b
        labels = (str(prep.arms[a]), str(prep.arms[b]))
        checks = overlap_checks(ea, eb, in_a, in_b, query.population, self.clip, n_clipped, labels)
        if prep.X.shape[1]:
            if query.population == "all":
                w_a, w_b = 1 / ea[in_a], 1 / eb[in_b]
            elif query.population == "treated":
                w_a, w_b = np.ones(in_a.sum()), (ea / eb)[in_b]
            elif query.population == "control":
                w_a, w_b = (eb / ea)[in_a], np.ones(in_b.sum())
            else:
                wa_all, wb_all = overlap_arm_weights(ea, eb)
                w_a, w_b = wa_all[in_a], wb_all[in_b]
            smd = standardized_mean_differences(prep.X, prep.feature_names, in_a, in_b, w_a, w_b)
            checks.append(balance_check(smd, "weighted_balance", weighted=True))
            if query.population == "overlap":
                checks.append(overlap_population_check(prep.X, prep.feature_names, overlap_weights(ea, eb)))
        return checks

    def _aggregate(self, thetas: list[float], ses: list[float]) -> tuple[float, float]:
        """Median over cross-fitting repetitions (Chernozhukov et al., 2018, Section 3.4)."""
        th, s = np.asarray(thetas), np.asarray(ses)
        if len(th) == 1:
            return float(th[0]), float(s[0])
        theta = float(np.median(th))
        return theta, float(np.sqrt(np.median(s**2 + (th - theta) ** 2)))


# --------------------------------------------------------------------------- IPW
class IPW(_CrossFitted):
    """Inverse propensity weighting.

    ``normalize=True`` (Hajek) divides by the sum of the weights in each arm,
    which keeps the estimate inside the outcome's range and is usually more
    stable than ``normalize=False`` (Horvitz-Thompson).

    ``population="overlap"`` weights units in arm ``a`` by ``h / e_a`` and in
    arm ``b`` by ``h / e_b``, with ``h = e_a e_b / (e_a + e_b)``: the overlap
    weights of Li, Morgan and Zaslavsky (2018). They are bounded, so nothing
    is clipped.

    For the ATE, and the two-arm overlap-weighted effect, with the default
    logistic propensity model, the standard error accounts for estimating the
    propensities (Lunceford and Davidian, 2004; Li, Morgan and Zaslavsky,
    2018). Otherwise (ATT, ATC, other models) it treats the cross-fitted
    propensities as known, which is conservative for a correctly specified
    parametric model (Hirano, Imbens and Ridder, 2003); the ``ipw_variance``
    check says which applies.

    Parameters
    ----------
    covariates : columns, optional
        The adjustment set. Default: from ``graph``, else the data's covariates.
    propensity_model : "linear", "boosting" or a scikit-learn classifier
        Default ``"linear"``: (multinomial) logistic regression.
    n_folds : int
        Cross-fitting folds. ``1`` fits the propensity model on all rows (the
        textbook estimator), reported by the ``nuisance_fit`` check.
    clip : float
        Propensities are clipped to ``[clip, 1 - clip]`` for the ATE. For the ATT only the reference arm's
        propensity is clipped (from below), and for the ATC only the arm's: those are the ones that inflate
        weights. The share clipped is reported.
    """

    _needs_outcome = False
    _min_folds = 1

    def __init__(
        self,
        covariates: Iterable[Hashable] | None = None,
        propensity_model: Any = "linear",
        n_folds: int = 5,
        clip: float = 0.01,
        normalize: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.covariates = covariates
        self.propensity_model = propensity_model
        self.n_folds = n_folds
        self.clip = clip
        self.normalize = normalize
        self.random_state = random_state

    n_rep = 1

    def _estimate(self, query: Query) -> Result:
        prep = self.prep_
        query = check_query(query, prep, populations=("all", "treated", "control", "overlap"))
        if query.population == "overlap" and not self.normalize:
            raise ValueError("overlap weights are normalised by definition; use IPW(normalize=True)")
        a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
        ea, eb, n_clipped = self._clipped(self.reps_[0]["e"], a, b, query.population)
        est, psi = ipw_score(prep.y, prep.t == a, prep.t == b, ea, eb, query.population, self.normalize)
        linear = isinstance(self.propensity_model, str) and self.propensity_model == "linear"
        adjusted = linear and (query.population == "all" or (query.population == "overlap" and len(prep.arms) == 2))
        if adjusted and query.population == "all":
            psi = _project_out_logistic_score(psi, prep, self.reps_[0]["e"])
        elif adjusted:
            psi = _overlap_logistic_adjustment(psi, prep, self.reps_[0]["e"][:, a], prep.t == a)
        se = float(np.sqrt(np.mean(psi**2) / len(psi)))
        variance = Check(
            "ipw_variance",
            "pass",
            "adjusted" if adjusted else "propensity treated as known",
            message=(
                "the standard error accounts for estimating the logistic propensity model "
                + ("(Lunceford and Davidian, 2004)" if query.population == "all" else "(M-estimation, two arms)")
                if adjusted
                else "the standard error treats the propensities as known, which is conservative for a correctly "
                "specified parametric model (Hirano, Imbens and Ridder, 2003)"
            ),
        )
        checks = [*prep.checks, self.nuisance_fit_, variance, *self._weights_checks(a, b, query, ea, eb, n_clipped)]
        checks.append(interference_check(prep))
        assumptions = base_assumptions(prep) + [
            Assumption("positivity", testable=True, status=_overlap_status(checks)),
            Assumption("the propensity model is correctly specified", testable=True, status="see weighted_balance"),
        ]
        return effect_result(query, est, se, "influence-function", checks, assumptions, self._provenance())


def ipw_score(
    y: np.ndarray,
    in_a: np.ndarray,
    in_b: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    population: str,
    normalize: bool = True,
) -> tuple[float, np.ndarray]:
    """IPW estimate and its influence function (propensities treated as known)."""
    A, B = in_a.astype(float), in_b.astype(float)
    n = len(y)
    if population == "overlap":
        ha, hb = overlap_arm_weights(ea, eb)
        wa, wb = A * ha, B * hb
        if not normalize:
            raise ValueError("overlap weights are normalised by definition")
    elif population == "all":
        wa, wb = A / ea, B / eb
    elif population == "treated":
        wa, wb = A, B * ea / eb
    else:
        wa, wb = A * eb / ea, B
    if not (wa.sum() > 0 and wb.sum() > 0):  # no weight in an arm: there is nothing to compare
        return float("nan"), np.full(n, np.nan)
    if population in ("all", "overlap"):
        scale = 1.0
    else:
        scale = (A if population == "treated" else B).mean()
    if normalize:
        ma = np.sum(wa * y) / np.sum(wa)
        mb = np.sum(wb * y) / np.sum(wb)
        psi = wa * (y - ma) / wa.mean() - wb * (y - mb) / wb.mean()
        return float(ma - mb), psi
    est = float(np.sum(wa * y - wb * y) / (n * scale))
    target = 1.0 if population == "all" else (A if population == "treated" else B)
    psi = (wa * y - wb * y - target * est) / scale
    return est, psi


def _design_basis(prep: Prepared) -> np.ndarray:
    """Orthogonal columns, of size about 1, that span the constant and the covariates."""
    U, _ = orthonormal(np.column_stack([np.ones(len(prep.X)), prep.X]))
    return U[:, (U != 0).any(axis=0)] * np.sqrt(len(U))


def _project_out_logistic_score(psi: np.ndarray, prep: Prepared, e: np.ndarray) -> np.ndarray:
    """Residual of ``psi`` after projecting it on the scores of a (multinomial) logistic propensity model.

    For the ATE, the influence function of IPW with a maximum-likelihood
    logistic propensity model is this residual (Lunceford and Davidian, 2004;
    the projection form is Tsiatis, 2006, Section 4.5).
    """
    Xt = _design_basis(prep)
    cols = [((prep.t == k).astype(float) - e[:, k])[:, None] * Xt for k in range(1, e.shape[1])]
    S = np.hstack(cols)
    beta, *_ = np.linalg.lstsq(S, psi, rcond=None)
    return psi - S @ beta


def _overlap_logistic_adjustment(psi: np.ndarray, prep: Prepared, e: np.ndarray, in_a: np.ndarray) -> np.ndarray:
    """Influence function of two-arm overlap weighting with a maximum-likelihood logistic propensity.

    ``psi`` treats the propensities as known; this adds the delta-method
    term for the logistic coefficients ``beta`` (M-estimation; Li, Morgan and
    Zaslavsky, 2018): ``psi + (d theta / d beta) I^-1 S_i``, with ``S_i`` the
    unit's score and ``I`` the information. ``e`` is the arm's propensity.
    """
    n, y = len(psi), prep.y
    Xt = _design_basis(prep)
    A = in_a.astype(float)
    B = 1.0 - A
    wa, wb = A * (1 - e), B * e
    ma = np.sum(wa * y) / np.sum(wa)
    mb = np.sum(wb * y) / np.sum(wb)
    v = e * (1 - e)  # d e / d eta
    # d(w_a)/d eta = -A v, d(w_b)/d eta = B v
    d_ma = -((A * v * (y - ma)) @ Xt) / np.sum(wa)
    d_mb = ((B * v * (y - mb)) @ Xt) / np.sum(wb)
    grad = d_ma - d_mb  # d theta / d beta
    info = (Xt * v[:, None]).T @ Xt / n
    S = (A - e)[:, None] * Xt  # score of the logistic likelihood
    return psi + S @ np.linalg.lstsq(info, grad, rcond=None)[0]


def _overlap_status(checks) -> str:
    for c in checks:
        if c is not None and c.name == "overlap":
            return "doubtful: see overlap" if c.status.value == "warn" else "checked: see overlap"
    return "not checked"


# --------------------------------------------------------------------------- AIPW
class AIPW(SensitivityMixin, _CrossFitted):
    """Augmented inverse propensity weighting: the doubly robust estimator.

    Combines per-arm outcome models ``mu_k(X)`` and a propensity model
    ``e_k(X)``, both cross-fitted. The estimate is consistent if either
    model is right, and its interval is valid when both are learned well
    enough (the product of their errors shrinks faster than ``1/sqrt(n)``).

    ATE score: ``mu_a - mu_b + 1{T=a}(Y - mu_a)/e_a - 1{T=b}(Y - mu_b)/e_b``.
    ATT and ATC use the scores of Hahn (1998) and Chernozhukov et al. (2018),
    which need only the reference (ATT) or treated (ATC) outcome model.
    ``population="overlap"`` (the overlap-weighted effect, ATO) uses
    ``h = e_a e_b / (e_a + e_b)`` with a score that is also orthogonal to the
    propensity's role in ``h`` (Section 4.2.1 of docs/design.md); its
    propensities are not clipped.

    Parameters
    ----------
    covariates : columns, optional
        The adjustment set. Default: from ``graph``, else the data's covariates.
    outcome_model : "boosting", "linear" or a scikit-learn estimator
        Fitted separately in each arm. Default ``"boosting"``.
    propensity_model : "linear", "boosting" or a scikit-learn classifier
        Default ``"linear"``.
    n_folds : int
        Cross-fitting folds (at least 2).
    n_rep : int
        Repetitions of cross-fitting with fresh folds; the estimate is the
        median over repetitions and the standard error adds their spread.
    clip : float
        Propensities are clipped to ``[clip, 1 - clip]`` for the ATE. For the ATT only the reference arm's
        propensity is clipped (from below), and for the ATC only the arm's: those are the ones that inflate
        weights. The share clipped is reported.
    random_state : int, optional
        Seeds the folds and the default models.
    """

    def __init__(
        self,
        covariates: Iterable[Hashable] | None = None,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        n_folds: int = 5,
        n_rep: int = 1,
        clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self.covariates = covariates
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.n_folds = n_folds
        self.n_rep = n_rep
        self.clip = clip
        self.random_state = random_state

    def _estimate(self, query: Query) -> Result:
        prep = self.prep_
        query = check_query(query, prep, populations=("all", "treated", "control", "overlap"))
        a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
        thetas, ses = [], []
        for rep in self.reps_:
            ea, eb, _ = self._clipped(rep["e"], a, b, query.population)
            th, psi = aipw_score(
                prep.y, prep.t == a, prep.t == b, rep["mu"][:, a], rep["mu"][:, b], ea, eb, query.population
            )
            thetas.append(th)
            ses.append(float(np.sqrt(np.mean(psi**2) / len(psi))))
        est, se = self._aggregate(thetas, ses)
        ea, eb, n_clipped = self._clipped(self.reps_[0]["e"], a, b, query.population)
        checks = [*prep.checks, self.nuisance_fit_, *self._weights_checks(a, b, query, ea, eb, n_clipped)]
        if self.n_rep > 1:
            checks.append(
                Check(
                    "crossfit_spread",
                    "pass",
                    {"sd_over_reps": float(np.std(thetas)), "se": se},
                    message=f"estimates over {self.n_rep} cross-fitting repetitions vary with sd "
                    f"{np.std(thetas):.3g} (included in the standard error)",
                )
            )
        checks.append(interference_check(prep))
        assumptions = base_assumptions(prep) + [
            Assumption("positivity", testable=True, status=_overlap_status(checks)),
            Assumption(
                "the outcome and propensity models are both learned well enough "
                "(product of their errors o(n^-1/2)); either one alone gives consistency",
                testable=True,
                status="see nuisance_fit and weighted_balance",
            ),
        ]
        return effect_result(query, est, se, "influence-function", checks, assumptions, self._provenance())

    def _score_elements(self, query: Query):
        """Score elements for the general omitted-variable bounds (Chernozhukov et al., 2022)."""
        prep = self.prep_
        query = check_query(query, prep)
        a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
        A, B = (prep.t == a).astype(float), (prep.t == b).astype(float)
        elements = []
        for rep in self.reps_:
            ea, eb, _ = self._clipped(rep["e"], a, b, query.population)
            mu = rep["mu"]
            theta, psi = aipw_score(prep.y, prep.t == a, prep.t == b, mu[:, a], mu[:, b], ea, eb, query.population)
            sigma2_i = (prep.y - mu[np.arange(len(prep.y)), prep.t]) ** 2
            if query.population == "treated":  # the ATE's terms times w = A / p and w_bar = e_a / p
                p = A.mean()
                m_alpha, rr = A * (1 + ea / eb) / p**2, A / p - B * ea / (eb * p)
            elif query.population == "control":  # w = B / p, w_bar = e_b / p
                p = B.mean()
                m_alpha, rr = B * (1 + eb / ea) / p**2, A * eb / (ea * p) - B / p
            else:
                rr = A / ea - B / eb  # Riesz representer of the ATE
                m_alpha = 1 / ea + 1 / eb
            elements.append(ScoreElements(theta, psi, sigma2_i, 2 * m_alpha - rr**2))
        return elements, float(np.var(prep.y)), 1.0, query


def aipw_score(
    y: np.ndarray,
    in_a: np.ndarray,
    in_b: np.ndarray,
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    population: str,
) -> tuple[float, np.ndarray]:
    """Doubly robust estimate and its influence function for one contrast.

    For ``population="overlap"``, ``ea`` and ``eb`` must be the unclipped
    propensities, since they define the target weights ``h``. NaN if every unit
    of an arm has weight 0: nothing would correct the outcome model there.
    """
    A, B = in_a.astype(float), in_b.astype(float)
    nothing = float("nan"), np.full(len(y), np.nan)
    if population == "overlap":
        h = overlap_weights(ea, eb)
        wa, wb = overlap_arm_weights(ea, eb)  # h / e_a, h / e_b
        if not ((A * wa).any() and (B * wb).any()):
            return nothing
        # dh/de_a = (e_b / (e_a + e_b))^2 and dh/de_b = (e_a / (e_a + e_b))^2
        c = wa**2 * (A - ea) + wb**2 * (B - eb)
        tau = mu_a - mu_b
        aug = A * wa * (y - mu_a) - B * wb * (y - mu_b)
        est = float(np.sum((h + c) * tau + aug) / np.sum(h + c))
        return est, ((h + c) * (tau - est) + aug) / h.mean()
    if population == "all":
        phi = mu_a - mu_b + A * (y - mu_a) / ea - B * (y - mu_b) / eb
        est = float(phi.mean())
        return est, phi - est
    if not ((B * ea).any() if population == "treated" else (A * eb).any()):
        return nothing
    if population == "treated":
        p = A.mean()
        num = A * (y - mu_b) - B * (ea / eb) * (y - mu_b)
        est = float(num.sum() / A.sum())
        return est, (num - A * est) / p
    p = B.mean()
    num = B * (mu_a - y) + A * (eb / ea) * (y - mu_a)
    est = float(num.sum() / B.sum())
    return est, (num - B * est) / p
