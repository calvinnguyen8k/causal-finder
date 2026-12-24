# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Heterogeneous effects: meta-learners for CATE and uplift, with any number of arms.

Each learner estimates ``tau_k(v) = E[Y(k) - Y(control) | V = v]`` for every
arm ``k`` against one control arm, where ``V`` are the effect modifiers
(default: the adjustment set).

- :class:`SLearner`: one outcome model with the arm as a feature.
- :class:`TLearner`: one outcome model per arm.
- :class:`XLearner`: imputed effects, then a model per arm and a weighted
  combination (Kunzel et al., 2019).
- :class:`RLearner`: residual-on-residual loss (Nie and Wager, 2021).
- :class:`DRLearner`: regression of doubly robust pseudo-outcomes (Kennedy,
  2023). With a linear final model it gives pointwise intervals and an ATE
  with an interval.

Answers ``Uplift`` (every arm against the control), ``CATE`` (one contrast)
and, for the DR learner, ``ATE``. Predictions for new units come from
``result.predict(data)``; score them with ``cf.evaluate`` metrics on held-out
rows only.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone

from ..core.base import Estimator
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import HistGradientBoostingRegressor, LinearRegression, standardiser
from ..core.graph import Graph
from ..core.query import ATE, CATE, Query, Uplift
from ..core.random import check_random_state
from ..core.result import Assumption, CATEResult, Check, Diagnostics, Result, Uncertainty
from ._common import base_assumptions, design_matrix, effect_result, interference_check, prepare
from .ate import aipw_score, crossfit_arms, model_matrix
from .nuisance import BOOSTING, describe, make_model


def make_final_model(spec: Any, random_state: int | None = None):
    """The final-stage (CATE) regressor: ``"linear"``, ``"boosting"`` or a scikit-learn regressor."""
    if isinstance(spec, str):
        if spec == "linear":
            return LinearRegression()
        if spec == "boosting":
            return HistGradientBoostingRegressor(random_state=random_state, **BOOSTING)
        raise ValueError(f"final model shortcut must be 'linear' or 'boosting', got {spec!r}")
    return clone(spec)


class _MetaLearner(Estimator):
    """Shared fitting, query handling and prediction for the meta-learners."""

    _needs_outcome = True
    _needs_propensity = True
    _modifiers_must_cover_adjustment = False

    def _common_init(
        self, covariates, effect_modifiers, control, outcome_model, propensity_model, n_folds, clip, random_state
    ) -> None:
        self.covariates = covariates
        self.effect_modifiers = effect_modifiers
        self.control = control
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.n_folds = n_folds
        self.clip = clip
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if not isinstance(self.n_folds, int | np.integer) or self.n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        if not 0 <= self.clip < 0.5:
            raise ValueError("clip must be in [0, 0.5)")
        prep = prepare(data, graph, self.covariates)
        mods = tuple(self.effect_modifiers) if self.effect_modifiers is not None else tuple(prep.adjustment)
        for v in mods:
            if v not in data.specs:
                raise KeyError(f"effect modifier {v!r} is not in the data")
            if v in (prep.treatment, prep.outcome):
                raise ValueError("effect modifiers cannot include the treatment or the outcome")
        if graph is not None:
            post = set(mods) & graph.descendants(prep.treatment)
            if post:
                raise ValueError(
                    f"effect modifiers {sorted(map(str, post))} are affected by the treatment; "
                    "conditioning on them does not give a causal effect"
                )
        if self._modifiers_must_cover_adjustment and not set(prep.adjustment) <= set(mods):
            raise ValueError(
                f"{type(self).__name__} models the effect on every adjustment variable; effect_modifiers must "
                f"include {sorted(map(str, prep.adjustment))}. Use DRLearner, RLearner or XLearner for fewer."
            )
        self.control_ = prep.arm_code(self.control) if self.control is not None else 0
        self.arms_ = [k for k in range(len(prep.arms)) if k != self.control_]
        V, names = design_matrix(data, mods)
        self.modifiers_ = mods
        self.modifier_specs_ = {m: data.specs[m] for m in mods}
        self.modifier_features_ = names
        self.prep_ = prep
        self.V_ = V if V.shape[1] else np.ones((len(prep.y), 1))
        self.X_ = model_matrix(prep)
        rng = check_random_state(self.random_state)
        self.seed_ = int(rng.integers(2**31 - 1))
        self.rep_ = crossfit_arms(
            data,
            prep,
            self.X_,
            self.n_folds,
            self.seed_,
            self.outcome_model if self._needs_outcome else None,
            self.propensity_model if self._needs_propensity else None,
        )
        self.fit_index_ = data.index
        self.adjustment_specs_ = {c: data.specs[c] for c in prep.adjustment}
        self.graph_checked_ = graph is not None
        self.models_: dict[Any, Any] = {}
        self._fit_learner()
        self.tau_ = {k: self._predict_arm(k, self.V_, self.X_) for k in self.arms_}

    def _fit_learner(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _predict_arm(self, k: int, V: np.ndarray, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _clipped_e(self) -> np.ndarray:
        return np.clip(self.rep_["e"], self.clip, 1 - self.clip)

    # ------------------------------------------------------------------ predict
    def _encode_new(self, data: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(data, CausalData):
            frame = data.frame
        elif isinstance(data, pd.DataFrame):
            frame = data
        else:
            raise TypeError("predict takes a CausalData or a DataFrame")
        need = list(self.modifiers_) + (list(self.prep_.adjustment) if self._modifiers_must_cover_adjustment else [])
        missing = [c for c in dict.fromkeys(need) if c not in frame.columns]
        if missing:
            raise KeyError(f"the new data lacks {missing}")
        cols = list(dict.fromkeys(need))
        specs = {c: self.modifier_specs_.get(c) or self.adjustment_specs_[c] for c in cols}
        cd = CausalData(frame[cols], types=specs)
        V, _ = design_matrix(cd, self.modifiers_)
        V = V if V.shape[1] else np.ones((len(frame), 1))
        if self._modifiers_must_cover_adjustment:
            X, _ = design_matrix(cd, self.prep_.adjustment)
            X = X if X.shape[1] else np.ones((len(frame), 1))
        else:
            X = V
        return V, X

    def predict(self, data: Any, arms: Iterable[Any] | None = None) -> pd.DataFrame:
        """Estimated effect of each arm against the control for new units (columns: arm labels)."""
        self._check_fitted()
        V, X = self._encode_new(data)
        index = data.index
        labels = self.prep_.arms
        ks = self.arms_ if arms is None else [self.prep_.arm_code(a) for a in arms]
        return pd.DataFrame({labels[k]: self._predict_arm(k, V, X) for k in ks}, index=index)

    # ------------------------------------------------------------------ estimate
    def _default_query(self) -> Query:
        p = self.prep_
        return Uplift(p.treatment, p.outcome, arms=tuple(p.arms[k] for k in self.arms_), control=p.arms[self.control_])

    def _check_roles(self, query) -> None:
        p = self.prep_
        if query.treatment != p.treatment or query.outcome != p.outcome:
            raise ValueError(
                f"fitted for {p.treatment!r} -> {p.outcome!r}, but the query asks about "
                f"{query.treatment!r} -> {query.outcome!r}"
            )

    def _check_by(self, by) -> None:
        if by and set(by) != set(self.modifiers_):
            raise ValueError(
                f"fitted with effect modifiers {list(self.modifiers_)}; the query conditions on {list(by)}. "
                "Fit again with effect_modifiers= set to the variables you condition on."
            )

    def _estimate(self, query: Query) -> Result:
        p = self.prep_
        if isinstance(query, ATE):
            return self._ate(query)
        if isinstance(query, Uplift):
            self._check_roles(query)
            self._check_by(query.by)
            if p.arm_code(query.control) != self.control_:
                raise ValueError(
                    f"fitted against control {p.arms[self.control_]!r}; fit again with control={query.control!r}"
                )
            ks = [p.arm_code(a) for a in query.arms]
            est = pd.DataFrame({p.arms[k]: self.tau_[k] for k in ks}, index=self.index_)
            se = self._se(ks)
            arms = [p.arms[k] for k in ks]

            def predictor(data, _arms=tuple(arms)):
                return self.predict(data, arms=_arms)

            return self._result(query, est, se, predictor)
        if isinstance(query, CATE):
            self._check_roles(query)
            self._check_by(query.by)
            a, b = p.arm_code(query.arm), p.arm_code(query.reference)
            est = pd.Series(
                self._contrast(a, b, self.V_, self.X_),
                index=self.index_,
                name=f"cate[{query.arm} vs {query.reference}]",
            )
            se = self._se_contrast(a, b)

            def predictor(data, _a=a, _b=b):
                V, X = self._encode_new(data)
                return pd.Series(self._contrast(_a, _b, V, X), index=data.index, name=est.name)

            return self._result(query, est, se, predictor)
        raise TypeError(f"{type(self).__name__} answers Uplift and CATE queries, not {type(query).__name__}")

    def _contrast(self, a: int, b: int, V, X) -> np.ndarray:
        ta = 0.0 if a == self.control_ else self._predict_arm(a, V, X)
        tb = 0.0 if b == self.control_ else self._predict_arm(b, V, X)
        return np.asarray(ta - tb, dtype=float) * np.ones(len(V))

    def _se(self, ks) -> pd.DataFrame | None:
        return None

    def _se_contrast(self, a: int, b: int) -> np.ndarray | None:
        return None

    @property
    def index_(self) -> pd.Index:
        return self.fit_index_

    def _result(self, query, est, se, predictor) -> CATEResult:
        diag = Diagnostics()
        diag.add(
            Check(
                "in_sample",
                "pass",
                True,
                message="estimate holds predictions for the rows the learner was fitted on; score them only on "
                "held-out rows (result.predict(test))",
            ),
            warn=False,
        )
        for c in self._checks():
            if c is not None:
                diag.add(c)
        if se is None:
            diag.add(
                Check(
                    "pointwise_intervals",
                    "not_run",
                    None,
                    message="this learner has no valid pointwise intervals; use DRLearner(final_model='linear') "
                    "or check calibration on held-out data",
                ),
                warn=False,
            )
            unc = None
        else:
            unc = Uncertainty(se=np.asarray(se), kind="analytic", estimate=np.asarray(est))
        return CATEResult(
            query=query,
            estimate=est,
            uncertainty=unc,
            diagnostics=diag,
            assumptions=tuple(self._assumptions()),
            provenance=self._provenance(),
            predictor=predictor,
        )

    def _checks(self) -> list:
        return [interference_check(self.prep_)]

    def _assumptions(self) -> list[Assumption]:
        return base_assumptions(self.prep_) + [
            Assumption("positivity", testable=True, status="see the average-effect estimators' overlap check"),
            Assumption(
                "effect modifiers are not affected by the treatment",
                testable=False,
                status="checked against the graph" if self.graph_checked_ else "assumed",
            ),
        ]

    def _ate(self, query: ATE) -> Result:
        raise TypeError(f"{type(self).__name__} does not estimate the ATE; use AIPW, or DRLearner")


# --------------------------------------------------------------------------- S and T learners
class SLearner(_MetaLearner):
    """One outcome model ``mu(x, arm)``; ``tau_k(x) = mu(x, k) - mu(x, control)``.

    Simple, but a regularised model can shrink small effects towards zero
    (the arm is one feature among many). Effect modifiers must include the
    adjustment set.
    """

    _needs_outcome = False
    _needs_propensity = False
    _modifiers_must_cover_adjustment = True

    def __init__(
        self,
        covariates=None,
        effect_modifiers=None,
        control=None,
        outcome_model: Any = "boosting",
        random_state: int | None = None,
    ) -> None:
        self._common_init(covariates, effect_modifiers, control, outcome_model, None, 5, 0.0, random_state)

    def _features(self, X: np.ndarray, V: np.ndarray) -> np.ndarray:
        return _union(X, V, self._extra_cols())

    def _extra_cols(self) -> np.ndarray:
        # columns of V that are not in X (effect modifiers beyond the adjustment set)
        return np.array(
            [i for i, f in enumerate(self.modifier_features_) if f not in self.prep_.feature_names], dtype=int
        )

    def _fit_learner(self) -> None:
        p = self.prep_
        K = len(p.arms)
        F = self._features(self.X_, self.V_)
        A = np.eye(K)[p.t][:, 1:]
        m = make_model(self.outcome_model, p.outcome_kind, self.seed_)
        m.fit(np.column_stack([F, A]), p.y)
        self.models_["s"] = m

    def _mu(self, F: np.ndarray, k: int) -> np.ndarray:
        K = len(self.prep_.arms)
        A = np.zeros((len(F), K - 1))
        if k > 0:
            A[:, k - 1] = 1
        m = self.models_["s"]
        Z = np.column_stack([F, A])
        return m.predict_proba(Z)[:, 1] if hasattr(m, "predict_proba") else m.predict(Z)

    def _predict_arm(self, k, V, X):
        F = self._features(X, V)
        return self._mu(F, k) - self._mu(F, self.control_)


class TLearner(SLearner):
    """One outcome model per arm; ``tau_k(x) = mu_k(x) - mu_control(x)``.

    Each model sees only its arm's units, so with unequal arm sizes the
    difference of two separately regularised fits can be noisy.
    """

    def _fit_learner(self) -> None:
        p = self.prep_
        F = self._features(self.X_, self.V_)
        for k in range(len(p.arms)):
            m = make_model(self.outcome_model, p.outcome_kind, self.seed_)
            rows = p.t == k
            if rows.sum() < 2:
                raise ValueError(f"arm {p.arms[k]!r} has fewer than two units")
            self.models_[k] = m.fit(F[rows], p.y[rows])

    def _mu(self, F, k):
        m = self.models_[k]
        return m.predict_proba(F)[:, 1] if hasattr(m, "predict_proba") else m.predict(F)


def _union(X: np.ndarray, V: np.ndarray, extra: np.ndarray) -> np.ndarray:
    return np.column_stack([X, V[:, extra]]) if extra.size else X


# --------------------------------------------------------------------------- X learner
class XLearner(_MetaLearner):
    """Kunzel et al. (2019), for each arm against the control.

    Imputed effects ``Y - mu_control(X)`` (arm units) and ``mu_k(X) - Y``
    (control units), with cross-fitted outcome models, are regressed on the
    effect modifiers; the two fits are combined with weight
    ``g(v) = P(arm k | v, arm k or control)``, estimated on the effect modifiers.
    """

    def __init__(
        self,
        covariates=None,
        effect_modifiers=None,
        control=None,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        final_model: Any = "boosting",
        n_folds: int = 5,
        random_state: int | None = None,
    ) -> None:
        self._common_init(covariates, effect_modifiers, control, outcome_model, None, n_folds, 0.0, random_state)
        self.propensity_model = propensity_model
        self.final_model = final_model

    _needs_propensity = False

    def _fit_learner(self) -> None:
        p, V, mu, c = self.prep_, self.V_, self.rep_["mu"], self.control_
        for k in self.arms_:
            in_k, in_c = p.t == k, p.t == c
            m1 = make_final_model(self.final_model, self.seed_).fit(V[in_k], p.y[in_k] - mu[in_k, c])
            m0 = make_final_model(self.final_model, self.seed_).fit(V[in_c], mu[in_c, k] - p.y[in_c])
            pair = in_k | in_c
            g = make_model(self.propensity_model, "binary", self.seed_).fit(V[pair], in_k[pair].astype(int))
            self.models_[k] = (m1, m0, g)

    def _predict_arm(self, k, V, X):
        m1, m0, g = self.models_[k]
        w = g.predict_proba(V)[:, 1]
        return w * m0.predict(V) + (1 - w) * m1.predict(V)


# --------------------------------------------------------------------------- R learner
class RLearner(_MetaLearner):
    """Nie and Wager (2021), for each arm against the control.

    On units in arm ``k`` or the control: ``m(X) = E[Y | X]`` and
    ``e(X) = P(k | X, k or control)`` cross-fitted, then ``tau_k`` minimises
    ``sum((Y - m) - tau(V) (D - e))^2``, a weighted regression of
    ``(Y - m) / (D - e)`` on ``V`` with weights ``(D - e)^2``. The final model
    must accept ``sample_weight``.
    """

    def __init__(
        self,
        covariates=None,
        effect_modifiers=None,
        control=None,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        final_model: Any = "linear",
        n_folds: int = 5,
        clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self._common_init(
            covariates, effect_modifiers, control, outcome_model, propensity_model, n_folds, clip, random_state
        )
        self.final_model = final_model

    _needs_outcome = False

    def _fit_learner(self) -> None:
        p, V, X, c = self.prep_, self.V_, self.X_, self.control_
        e = self._clipped_e()
        folds = self.rep_["folds"]
        for k in self.arms_:
            pair = (p.t == k) | (p.t == c)
            rows = np.flatnonzero(pair)
            pos = np.full(len(p.y), -1)
            pos[rows] = np.arange(len(rows))
            sub = [(pos[tr[pos[tr] >= 0]], pos[te[pos[te] >= 0]]) for tr, te in folds]
            sub = [(tr, te) for tr, te in sub if te.size]
            om = make_model(self.outcome_model, p.outcome_kind, self.seed_)
            m_hat, _ = predict_out_of_fold(om, X[rows], p.y[rows], sub)
            ek = e[rows, k] / (e[rows, k] + e[rows, c])
            d = (p.t[rows] == k).astype(float)
            r = d - ek
            target = (p.y[rows] - m_hat) / r
            fm = make_final_model(self.final_model, self.seed_)
            try:
                fm.fit(V[rows], target, sample_weight=r**2)
            except TypeError as err:
                raise ValueError("the R-learner's final model must accept sample_weight") from err
            self.models_[k] = fm

    def _predict_arm(self, k, V, X):
        return self.models_[k].predict(V)


# --------------------------------------------------------------------------- DR learner
class DRLearner(_MetaLearner):
    """Kennedy (2023): regress doubly robust pseudo-outcomes on the effect modifiers.

    For arm ``k`` against the control ``c``, with cross-fitted ``mu`` and ``e``:
    ``phi = mu_k - mu_c + 1{T=k}(Y - mu_k)/e_k - 1{T=c}(Y - mu_c)/e_c``, whose
    conditional mean given ``V`` is ``tau_k(V)``. With
    ``final_model="linear"`` (the default) the CATE is linear in the effect
    modifiers and has pointwise intervals (heteroskedasticity-robust), and the
    mean of ``phi`` is the AIPW estimate of the ATE.
    """

    def __init__(
        self,
        covariates=None,
        effect_modifiers=None,
        control=None,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        final_model: Any = "linear",
        n_folds: int = 5,
        clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self._common_init(
            covariates, effect_modifiers, control, outcome_model, propensity_model, n_folds, clip, random_state
        )
        self.final_model = final_model

    def _pseudo(self, k: int, c: int) -> np.ndarray:
        p, mu, e = self.prep_, self.rep_["mu"], self._clipped_e()
        A, B = (p.t == k).astype(float), (p.t == c).astype(float)
        return mu[:, k] - mu[:, c] + A * (p.y - mu[:, k]) / e[:, k] - B * (p.y - mu[:, c]) / e[:, c]

    def _fit_learner(self) -> None:
        self.pseudo_ = {}
        self.cov_ = {}
        linear = isinstance(self.final_model, str) and self.final_model == "linear"
        Z = self._Z(self.V_) if linear else None
        self._basis = T = standardiser(Z) if linear else None
        self._basis_cov = {}  # of the coefficients on Z @ _basis; cov_ is in the modifiers' own units
        for k in self.arms_:
            phi = self._pseudo(k, self.control_)
            self.pseudo_[k] = phi
            fm = make_final_model(self.final_model, self.seed_).fit(self.V_, phi)
            self.models_[k] = fm
            if linear:
                P = np.linalg.pinv(Z @ T, rcond=1e-7)  # duplicated modifiers share the coefficient
                beta = T @ (P @ phi)
                fm.intercept_ = beta[0]  # scikit-learn's cutoff for duplicates differs between versions
                if self.modifier_features_:
                    fm.coef_ = beta[1:]
                r = phi - Z @ beta
                self._basis_cov[k] = V = (P * r**2) @ P.T
                self.cov_[k] = T @ V @ T.T
        self.linear_ = linear

    def _Z(self, V: np.ndarray) -> np.ndarray:
        # without effect modifiers V is a placeholder constant column; the intercept alone is the design
        ones = np.ones((len(V), 1))
        return np.column_stack([ones, V]) if self.modifier_features_ else ones

    def _beta(self, fm) -> np.ndarray:
        coef = np.atleast_1d(fm.coef_) if self.modifier_features_ else np.zeros(0)
        return np.concatenate([[fm.intercept_], coef])

    def _predict_arm(self, k, V, X):
        return self.models_[k].predict(V)

    def _se(self, ks):
        if not self.linear_:
            return None
        Z = self._Z(self.V_) @ self._basis
        return np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", Z, self._basis_cov[k], Z)) for k in ks])

    def _se_contrast(self, a, b):
        if not self.linear_:
            return None
        if self.control_ not in (a, b):
            return None  # the two arms' fits share units; their covariance is not tracked
        k = a if b == self.control_ else b
        Z = self._Z(self.V_) @ self._basis
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, self._basis_cov[k], Z))

    def predict_interval(self, data: Any, arm: Any = None, level: float = 0.95) -> pd.DataFrame:
        """Pointwise effect estimates for new units with robust standard errors and intervals (linear final only)."""
        self._check_fitted()
        if not self.linear_:
            raise ValueError("pointwise intervals exist only with final_model='linear'")
        k = self.arms_[0] if arm is None else self.prep_.arm_code(arm)
        if k == self.control_:
            raise ValueError("the control arm has no effect against itself")
        V, _ = self._encode_new(data)
        Z = self._Z(V) @ self._basis
        est = self._predict_arm(k, V, V)
        se = np.sqrt(np.einsum("ij,jk,ik->i", Z, self._basis_cov[k], Z))
        z = stats.norm.ppf(0.5 + level / 2)
        return pd.DataFrame({"estimate": est, "se": se, "lo": est - z * se, "hi": est + z * se}, index=data.index)

    def coefficients(self, arm: Any) -> pd.DataFrame:
        """Linear final stage: coefficients of the CATE in the effect modifiers, with robust standard errors."""
        self._check_fitted()
        if not self.linear_:
            raise ValueError("coefficients exist only with final_model='linear'")
        k = self.prep_.arm_code(arm)
        beta = self._beta(self.models_[k])
        se = np.sqrt(np.diag(self.cov_[k]))
        return pd.DataFrame({"coef": beta, "se": se}, index=["intercept", *self.modifier_features_])

    def _ate(self, query: ATE) -> Result:
        self._check_roles(query)
        if query.population != "all":
            raise ValueError("DRLearner answers the ATE over all units; use AIPW for the ATT or ATC")
        p = self.prep_
        a, b = p.arm_code(query.arm), p.arm_code(query.reference)
        mu, e = self.rep_["mu"], self._clipped_e()
        est, psi = aipw_score(p.y, p.t == a, p.t == b, mu[:, a], mu[:, b], e[:, a], e[:, b], "all")
        se = float(np.sqrt(np.mean(psi**2) / len(psi)))
        return effect_result(
            query, est, se, "influence-function", self._checks(), self._assumptions(), self._provenance()
        )

    def _checks(self) -> list:
        out = super()._checks()
        models = {
            "outcome_model": describe(make_model(self.outcome_model, self.prep_.outcome_kind)),
            "final_model": describe(make_final_model(self.final_model)),
        }
        out.append(
            Check(
                "nuisance_models",
                "pass",
                models,
                message="cross-fitted outcome and propensity models; final model on the effect modifiers",
            )
        )
        return out
