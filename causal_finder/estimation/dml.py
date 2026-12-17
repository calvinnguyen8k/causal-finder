# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Double/debiased machine learning (Chernozhukov et al., 2018).

Two models:

- ``"irm"`` (interactive regression model): ``Y = g(T, X) + e``. Any
  heterogeneity is allowed; the score is the doubly robust (AIPW) score,
  so the estimate equals :class:`~causal_finder.estimation.AIPW` given the
  same folds and models. Targets the ATE, ATT or ATC.
- ``"plr"`` (partially linear regression): ``Y = theta * D + g(X) + e``.
  Residualises ``Y`` and ``D`` on ``X`` and regresses residual on residual.
  Works for continuous treatments. When the effect varies between units,
  ``theta`` is a weighted average of unit effects with weights
  ``Var(D | X)``, not the ATE: units whose treatment is hard to predict
  count more. For a discrete treatment with several arms, each contrast
  uses only the units in its two arms.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np

from ..core.base import Estimator
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.graph import Graph
from ..core.query import Query
from ..core.random import check_random_state
from ..core.result import Assumption, Check, Result
from ..validate.overlap import overlap_checks
from ..validate.sensitivity import ScoreElements
from ._common import base_assumptions, check_query, default_query, effect_result, interference_check, prepare
from .ate import AIPW
from .nuisance import describe, make_model
from .sensitivity import SensitivityMixin


class DML(SensitivityMixin, Estimator):
    """Double machine learning with cross-fitting.

    Parameters
    ----------
    model : "irm" or "plr"
        See the module docstring.
    covariates : columns, optional
        The adjustment set. Default: from ``graph``, else the data's covariates.
    outcome_model : "boosting", "linear" or a scikit-learn estimator
        ``g(T, X)`` per arm (IRM) or ``E[Y | X]`` (PLR). Default ``"boosting"``.
    treatment_model : "linear", "boosting" or a scikit-learn estimator, optional
        The propensity model (IRM, or PLR with a discrete treatment; default
        ``"linear"``, logistic) or ``E[D | X]`` for a continuous treatment
        (default ``"boosting"``).
    n_folds, n_rep, clip, random_state
        As in :class:`~causal_finder.estimation.AIPW`.
    """

    def __init__(
        self,
        model: str = "irm",
        covariates: Iterable[Hashable] | None = None,
        outcome_model: Any = "boosting",
        treatment_model: Any = None,
        n_folds: int = 5,
        n_rep: int = 1,
        clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self.model = model
        self.covariates = covariates
        self.outcome_model = outcome_model
        self.treatment_model = treatment_model
        self.n_folds = n_folds
        self.n_rep = n_rep
        self.clip = clip
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.model not in ("irm", "plr"):
            raise ValueError("model is 'irm' or 'plr'")
        if self.model == "irm":
            self.irm_ = AIPW(
                covariates=self.covariates,
                outcome_model=self.outcome_model,
                propensity_model=self.treatment_model if self.treatment_model is not None else "linear",
                n_folds=self.n_folds,
                n_rep=self.n_rep,
                clip=self.clip,
                random_state=self.random_state,
            ).fit(data, graph=graph)
            self.prep_ = self.irm_.prep_
            return
        if not isinstance(self.n_folds, int | np.integer) or self.n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        if not isinstance(self.n_rep, int | np.integer) or self.n_rep < 1:
            raise ValueError("n_rep must be a positive integer")
        prep = prepare(data, graph, self.covariates, continuous_treatment=True)
        n = len(prep.y)
        X = prep.X if prep.X.shape[1] else np.ones((n, 1))
        rng = check_random_state(self.random_state)
        stratify = prep.treatment if prep.discrete else None
        self.reps_ = []
        for _ in range(self.n_rep):
            seed = int(rng.integers(2**31 - 1))
            folds = list(data.folds(self.n_folds, random_state=seed, stratify=stratify))
            rep: dict[Any, Any] = {"folds": folds}
            if prep.discrete:
                K = len(prep.arms)
                for lo in range(K):
                    for hi in range(lo + 1, K):
                        rows = np.flatnonzero((prep.t == lo) | (prep.t == hi))
                        rep[(lo, hi)] = self._residualise(
                            prep, X, rows, (prep.t[rows] == hi).astype(float), folds, seed, discrete=True
                        )
            else:
                rows = np.arange(n)
                rep["continuous"] = self._residualise(prep, X, rows, prep.t.astype(float), folds, seed, discrete=False)
            self.reps_.append(rep)
        self.prep_ = prep

    def _residualise(self, prep, X, rows, d, folds, seed, discrete: bool) -> dict:
        pos = np.full(len(prep.y), -1)
        pos[rows] = np.arange(len(rows))
        sub_folds = [(pos[tr[pos[tr] >= 0]], pos[te[pos[te] >= 0]]) for tr, te in folds]
        sub_folds = [(tr, te) for tr, te in sub_folds if te.size]
        Xs, ys = X[rows], prep.y[rows]
        om = make_model(self.outcome_model, prep.outcome_kind, seed)
        l_hat, _ = predict_out_of_fold(om, Xs, ys, sub_folds)
        tm_spec = self.treatment_model
        if tm_spec is None:
            tm_spec = "linear" if discrete else "boosting"
        tm = make_model(tm_spec, "binary" if discrete else "continuous", seed)
        if discrete and not hasattr(tm, "predict_proba"):
            raise ValueError("the treatment model must give probabilities for a discrete treatment")
        m_hat, _ = predict_out_of_fold(tm, Xs, d, sub_folds)
        return {
            "rows": rows,
            "y": ys,
            "y_res": ys - l_hat,
            "d_res": d - m_hat,
            "m": m_hat,
            "d": d,
            "models": (describe(om), describe(tm)),
        }

    # ------------------------------------------------------------------ estimate
    def _default_query(self) -> Query:
        return default_query(self.prep_)

    def _estimate(self, query: Query) -> Result:
        if self.model == "irm":
            res = self.irm_.estimate(query)
            return type(res)(
                query=res.query,
                estimate=res.estimate,
                uncertainty=res.uncertainty,
                diagnostics=res.diagnostics,
                assumptions=res.assumptions,
                provenance=self._provenance(),
            )
        prep = self.prep_
        query = check_query(query, prep, populations=("all",))
        key, scale = self._contrast_key(query)
        thetas, ses = [], []
        for rep in self.reps_:
            r = rep[key]
            th, psi, J = plr_score(r["y_res"], r["d_res"])
            thetas.append(th)
            ses.append(float(np.sqrt(np.mean(psi**2) / J**2 / len(psi))))
        th, se = _median_aggregate(thetas, ses)
        est = scale * th
        se = abs(scale) * se
        r0 = self.reps_[0][key]
        checks: list[Check | None] = list(prep.checks)
        checks.append(
            Check(
                "nuisance_fit",
                "pass",
                {
                    "outcome_model": r0["models"][0],
                    "treatment_model": r0["models"][1],
                    "outcome_r2": _r2(r0["y_res"], r0["y"]),
                    "treatment_r2": _r2(r0["d_res"], r0["d"]),
                },
                message="out-of-fold fit of the nuisance models",
            )
        )
        if prep.discrete:
            in_hi = r0["d"] == 1
            m = r0["m"]
            labels = (str(prep.arms[key[1]]), str(prep.arms[key[0]]))
            ov = overlap_checks(m, 1 - m, in_hi, ~in_hi, "all", 0.0, 0, labels)
            checks.append(ov[0])
        else:
            share = float(np.var(r0["d_res"]) / np.var(r0["d"])) if np.var(r0["d"]) > 0 else 0.0
            checks.append(
                Check(
                    "treatment_variation",
                    "warn" if share < 0.05 else "pass",
                    share,
                    threshold=0.05,
                    message=f"{share:.1%} of the treatment's variance is left after removing what the covariates "
                    "predict" + ("; the estimate rests on little variation" if share < 0.05 else ""),
                )
            )
        if self.n_rep > 1:
            checks.append(
                Check(
                    "crossfit_spread",
                    "pass",
                    {"sd_over_reps": float(np.std(thetas))},
                    message=f"estimates over {self.n_rep} cross-fitting repetitions (included in the standard error)",
                )
            )
        checks.append(interference_check(prep))
        assumptions = base_assumptions(prep) + [
            Assumption(
                "the effect is the same for every unit (partially linear model)",
                testable=True,
                status="if effects vary, the estimate is a Var(D|X)-weighted average of them, not the ATE",
            ),
            Assumption(
                "the nuisance models are learned well enough (product of errors o(n^-1/2))",
                testable=True,
                status="see nuisance_fit",
            ),
        ]
        return effect_result(query, est, se, "influence-function", checks, assumptions, self._provenance())

    def _contrast_key(self, query: Query):
        prep = self.prep_
        if prep.discrete:
            a, b = prep.arm_code(query.arm), prep.arm_code(query.reference)
            # pairs are stored as (lower code, higher code) with D = 1 for the higher code
            return ((b, a), 1.0) if a > b else ((a, b), -1.0)
        try:
            return "continuous", float(query.arm) - float(query.reference)
        except (TypeError, ValueError) as err:
            raise ValueError("for a continuous treatment the contrast must be two numbers") from err

    def _score_elements(self, query: Query):
        """Score elements for the general omitted-variable bounds (Chernozhukov et al., 2022)."""
        if self.model == "irm":
            return self.irm_._score_elements(query)
        query = check_query(query, self.prep_, populations=("all",))
        key, scale = self._contrast_key(query)
        elements = []
        for rep in self.reps_:
            r = rep[key]
            theta, psi, J = plr_score(r["y_res"], r["d_res"])
            nu2 = 1 / J
            elements.append(
                ScoreElements(
                    theta,
                    psi / J,
                    (r["y_res"] - theta * r["d_res"]) ** 2,
                    np.full(len(psi), nu2),
                    psi_nu2=nu2 - r["d_res"] ** 2 * nu2**2,
                )
            )
        return elements, float(np.var(self.reps_[0][key]["y"])), scale, query


def plr_score(y_res: np.ndarray, d_res: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Partialling-out estimate, its score at the estimate and the score's Jacobian ``E[d_res^2]``."""
    J = float(np.mean(d_res**2))
    if J <= 0:
        raise ValueError("the treatment is fully predicted by the covariates; the effect is not identified")
    theta = float(np.mean(d_res * y_res) / J)
    psi = (y_res - theta * d_res) * d_res
    return theta, psi, J


def _r2(residual: np.ndarray, target: np.ndarray) -> float | None:
    """Out-of-fold R squared from residuals."""
    v = float(np.var(target))
    return float(1 - np.mean(residual**2) / v) if v > 0 else None


def _median_aggregate(thetas, ses) -> tuple[float, float]:
    th, s = np.asarray(thetas), np.asarray(ses)
    if len(th) == 1:
        return float(th[0]), float(s[0])
    theta = float(np.median(th))
    return theta, float(np.sqrt(np.median(s**2 + (th - theta) ** 2)))
