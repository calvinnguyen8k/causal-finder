# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Intervals for individual treatment effects by weighted split conformal prediction (Lei and Candes, 2021).

An individual effect ``Y_i(a) - Y_i(b)`` involves an outcome nobody saw, so
its interval must account for the noise of that outcome, not only for the
error of an estimated conditional effect. Conformal prediction gives
intervals for the missing potential outcome with a finite-sample coverage
guarantee, on average over units (not for each covariate value):

1. The data is split. On the **training** part, an outcome model per arm
   ``mu_k(x)`` (and, with ``score="normalized"``, a model of the size of
   its error ``sigma_k(x)``) and a propensity model ``e_k(x)`` are fitted.
2. On the **calibration** part, each unit in arm ``k`` gets the score
   ``|y - mu_k(x)|`` (divided by ``sigma_k(x)`` when normalised).
3. The interval for ``Y(k)`` at a unit is ``mu_k(x) +- q (* sigma_k(x))``,
   where ``q`` is a weighted quantile of the arm-``k`` calibration scores.
   The weights correct for the covariate shift between the units seen in arm
   ``k`` and the units the interval is for: ``1 / e_k(x)`` for units drawn
   from the whole population, ``e_j(x) / e_k(x)`` for units seen in arm
   ``j`` (Tibshirani et al., 2019).

For a **new unit**, both potential outcomes are missing; the effect interval
is ``[L_a - U_b, U_a - L_b]`` with each outcome's interval at level
``1 - alpha/2``, which covers with probability at least ``1 - alpha``
(Lei and Candes, 2021, Section 4.1; conservative). For a **calibration
unit** seen in arm ``a``, ``Y(a)`` is its observed outcome, and only
``Y(b)`` needs an interval (at level ``1 - alpha``).

Assumptions: units are exchangeable (drawn independently from one
population), no unmeasured confounding given the covariates, overlap. The
guarantee is exact when the propensities are known (randomised
experiment); with estimated propensities it holds approximately, the
better the propensity model the closer.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..core.base import Estimator
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import design_matrix, unit_of
from ..core.graph import Graph
from ..core.query import ITE, Query
from ..core.random import check_random_state
from ..core.result import Assumption, CATEResult, Check, Diagnostics, Uncertainty, check_no_leakage
from ..estimation._common import base_assumptions, interference_check, prepare
from ..estimation.ate import model_matrix
from ..estimation.nuisance import describe, make_model


class ConformalITE(Estimator):
    """Conformal intervals for individual treatment effects (see the module docstring).

    Parameters
    ----------
    covariates : columns, optional
        Pre-treatment covariates: the adjustment set, which is also what the
        outcome models condition on. Default: from ``graph``, else the data's
        covariates.
    outcome_model : "boosting", "linear" or a scikit-learn regressor
        ``mu_k(x)``, fitted per arm on the training part.
    propensity_model : "linear", "boosting" or a scikit-learn classifier
        ``e_k(x)``, for the covariate-shift weights. ``None`` assumes a
        randomised treatment with propensities constant in ``x`` (the arm
        shares), which makes the weights constant.
    score : "absolute" or "normalized"
        ``|y - mu(x)|``, giving intervals of the same width everywhere, or
        that divided by a model of its size (``sigma(x)``, fitted out of
        fold on the training part), giving wider intervals where outcomes
        are noisier.
    calibration_size : float
        Share of units (per arm) held out for calibration.
    clip : float
        Propensities are clipped to ``[clip, 1 - clip]`` in the weights.
    random_state : int, optional

    Notes
    -----
    ``estimate(ITE(...))`` returns a :class:`~causal_finder.core.result.CATEResult`
    for the calibration units: the estimate is each unit's effect with its
    observed outcome plugged in, and ``result.ci(level)`` gives per-unit
    intervals. ``predict_interval(new_data, level)`` gives intervals for new
    units (rows not used in ``fit``).

    Examples
    --------
    >>> import causal_finder as cf
    >>> from causal_finder.simulate.mechanisms import Bernoulli, Linear
    >>> scm = cf.simulate.SCM({"z": Linear(), "t": Bernoulli(0.5), "y": Linear({"t": 1.0, "z": 1.0})})
    >>> ds = cf.simulate.simulate(scm, 2_000, random_state=0, treatment="t", outcome="y", covariates=["z"])
    >>> train, test = ds.split(test_size=0.25, random_state=0)
    >>> m = cf.counterfactual.ConformalITE(outcome_model="linear", random_state=0).fit(train.data)
    >>> iv = m.predict_interval(test.data, level=0.9)
    >>> ite = test.truth.ite(cf.ITE("t", "y"))
    >>> bool(((iv["lower"] <= ite) & (ite <= iv["upper"])).mean() >= 0.9)
    True
    """

    def __init__(
        self,
        covariates: Iterable[Hashable] | None = None,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        score: str = "absolute",
        calibration_size: float = 0.5,
        clip: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self.covariates = covariates
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.score = score
        self.calibration_size = calibration_size
        self.clip = clip
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.score not in ("absolute", "normalized"):
            raise ValueError("score is 'absolute' or 'normalized'")
        if not 0 < self.calibration_size < 1:
            raise ValueError("calibration_size is a fraction between 0 and 1")
        if not 0 <= self.clip < 0.5:
            raise ValueError("clip must be in [0, 0.5)")
        prep = prepare(data, graph, self.covariates)
        if prep.outcome_kind != "continuous":
            raise ValueError(
                f"conformal effect intervals need a numeric outcome; {prep.outcome!r} is {prep.outcome_kind} "
                "(an interval for a 0/1 outcome is uninformative; see PNSBounds for binary outcomes)"
            )
        X = model_matrix(prep)
        t, y = prep.t, prep.y
        K = len(prep.arms)
        n = len(y)
        rng = check_random_state(self.random_state)
        seed = int(rng.integers(2**31 - 1))
        cal = np.zeros(n, dtype=bool)
        for k in range(K):
            idx = np.flatnonzero(t == k)
            n_cal = int(round(self.calibration_size * len(idx)))
            if n_cal < 20 or len(idx) - n_cal < 20:
                raise ValueError(f"arm {prep.arms[k]!r} has too few units ({len(idx)}) to split for conformal")
            cal[rng.choice(idx, size=n_cal, replace=False)] = True
        train = ~cal

        self.mu_models_, self.sigma_models_ = [], []
        for k in range(K):
            rows = train & (t == k)
            om = make_model(self.outcome_model, "continuous", seed)
            self.mu_models_.append(om.fit(X[rows], y[rows]))
            if self.score == "normalized":
                tr_idx = np.flatnonzero(rows)
                folds = _kfold(len(tr_idx), 5, seed)
                oof, _ = predict_out_of_fold(om, X[tr_idx], y[tr_idx], folds)
                r = np.abs(y[tr_idx] - oof)
                sm = make_model("boosting", "continuous", seed).fit(X[tr_idx], r)
                floor = max(float(np.quantile(r, 0.05)), 1e-8 * unit_of(y[tr_idx]))
                self.sigma_models_.append((sm, floor))
        if self.propensity_model is None:
            shares = np.bincount(t[train], minlength=K) / train.sum()
            self.e_model_ = None
            self.shares_ = shares
        else:
            pm = make_model(self.propensity_model, "binary" if K == 2 else "categorical", seed)
            self.e_model_ = pm.fit(X[train], t[train])
            if not hasattr(self.e_model_, "predict_proba"):
                raise ValueError("the propensity model must give probabilities (predict_proba)")

        # calibration scores per arm
        self.cal_X_, self.cal_t_, self.cal_y_ = X[cal], t[cal], y[cal]
        self.cal_index_ = data.index[cal]
        self.cal_mu_ = self._mu(self.cal_X_)
        self.cal_sigma_ = self._sigma(self.cal_X_)
        self.cal_e_ = self._e(self.cal_X_)
        self.prep_ = prep
        self.n_train_, self.n_cal_ = int(train.sum()), int(cal.sum())
        # outcome-model fit on the calibration part (honest: not used for training)
        r2 = {}
        for k, arm in enumerate(prep.arms):
            m = self.cal_t_ == k
            v = self.cal_y_[m].var()
            r2[str(arm)] = float(1 - np.mean((self.cal_y_[m] - self.cal_mu_[m, k]) ** 2) / v) if v > 0 else np.nan
        self.outcome_r2_ = r2

    def _mu(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.mu_models_])

    def _sigma(self, X: np.ndarray) -> np.ndarray:
        if self.score == "absolute":
            return np.ones((len(X), len(self.mu_models_)))
        return np.column_stack([np.maximum(sm.predict(X), floor) for sm, floor in self.sigma_models_])

    def _e(self, X: np.ndarray) -> np.ndarray:
        if self.e_model_ is None:
            e = np.tile(self.shares_, (len(X), 1))
        else:
            p = self.e_model_.predict_proba(X)
            e = np.zeros((len(X), len(self.mu_models_)))
            for j, c in enumerate(self.e_model_.classes_):
                e[:, int(c)] = p[:, j]
        return np.clip(e, self.clip, 1 - self.clip)

    # ------------------------------------------------------------------ intervals
    def _outcome_interval(
        self, k: int, mu: np.ndarray, sigma: np.ndarray, w_test: np.ndarray, w_cal_num: np.ndarray, level: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interval for ``Y(k)``: weighted quantile of arm-``k`` calibration scores.

        ``w_cal_num`` is the numerator of the calibration units' weights (the
        target density ratio's numerator, evaluated at the calibration units);
        the denominator is ``e_k``.
        """
        m = self.cal_t_ == k
        scores = np.abs(self.cal_y_[m] - self.cal_mu_[m, k]) / self.cal_sigma_[m, k]
        w_cal = w_cal_num[m] / self.cal_e_[m, k]
        q = weighted_conformal_quantile(scores, w_cal, w_test, level)
        return mu - q * sigma, mu + q * sigma

    def _contrast_codes(self, query: ITE) -> tuple[int, int]:
        prep = self.prep_
        if query.treatment != prep.treatment or query.outcome != prep.outcome:
            raise ValueError(
                f"fitted for {prep.treatment!r} -> {prep.outcome!r}, but the query asks about "
                f"{query.treatment!r} -> {query.outcome!r}"
            )
        return prep.arm_code(query.arm), prep.arm_code(query.reference)

    def predict_interval(self, data: CausalData, query: ITE | None = None, level: float = 0.9) -> pd.DataFrame:
        """Effect intervals for new units (rows of ``data`` not used in ``fit``).

        Returns a frame with ``ite`` (``mu_a(x) - mu_b(x)``), ``lower`` and
        ``upper``. Coverage is at least ``level`` on average over new units
        drawn from the same population (both potential outcomes unseen).
        """
        self._check_fitted()
        if not 0 < level < 1:
            raise ValueError("level is between 0 and 1")
        query = query if query is not None else self._default_query()
        a, b = self._contrast_codes(query)
        check_no_leakage(self._provenance(), data.index)
        X = self._new_matrix(data)
        mu, sigma, e = self._mu(X), self._sigma(X), self._e(X)
        ones = np.ones(len(self.cal_y_))
        half = 1 - (1 - level) / 2
        la, ua = self._outcome_interval(a, mu[:, a], sigma[:, a], 1 / e[:, a], ones, half)
        lb, ub = self._outcome_interval(b, mu[:, b], sigma[:, b], 1 / e[:, b], ones, half)
        return pd.DataFrame({"ite": mu[:, a] - mu[:, b], "lower": la - ub, "upper": ua - lb}, index=data.index)

    def _new_matrix(self, data: CausalData) -> np.ndarray:
        prep = self.prep_
        if not prep.adjustment:
            return np.ones((len(data), 1))
        X, names = design_matrix(data, prep.adjustment)
        if names != prep.feature_names:
            raise ValueError(
                f"the new data encodes the covariates as {names}, but the model was fitted on {prep.feature_names}; "
                "declare the same categorical levels"
            )
        return X

    def _calibration_intervals(self, a: int, b: int, level: float) -> tuple[np.ndarray, np.ndarray]:
        t, y, mu, sigma, e = self.cal_t_, self.cal_y_, self.cal_mu_, self.cal_sigma_, self.cal_e_
        lo, hi = np.empty(len(y)), np.empty(len(y))
        for j in np.unique(t):
            g = t == j
            w_num = e[:, j]  # target: units seen in arm j
            if j == a:
                lb, ub = self._outcome_interval(b, mu[g, b], sigma[g, b], e[g, j] / e[g, b], w_num, level)
                lo[g], hi[g] = y[g] - ub, y[g] - lb
            elif j == b:
                la, ua = self._outcome_interval(a, mu[g, a], sigma[g, a], e[g, j] / e[g, a], w_num, level)
                lo[g], hi[g] = la - y[g], ua - y[g]
            else:
                half = 1 - (1 - level) / 2
                la, ua = self._outcome_interval(a, mu[g, a], sigma[g, a], e[g, j] / e[g, a], w_num, half)
                lb, ub = self._outcome_interval(b, mu[g, b], sigma[g, b], e[g, j] / e[g, b], w_num, half)
                lo[g], hi[g] = la - ub, ua - lb
        return lo, hi

    # ------------------------------------------------------------------ estimate
    def _default_query(self) -> Query:
        prep = self.prep_
        if len(prep.arms) > 2:
            raise ValueError(f"{prep.treatment!r} has {len(prep.arms)} arms; pass an ITE query naming the contrast")
        return ITE(prep.treatment, prep.outcome, (prep.arms[1], prep.arms[0]))

    def _estimate(self, query: Query) -> CATEResult:
        if not isinstance(query, ITE):
            raise TypeError(f"ConformalITE answers ITE queries, not {type(query).__name__}")
        a, b = self._contrast_codes(query)
        t, y, mu = self.cal_t_, self.cal_y_, self.cal_mu_
        point = np.where(t == a, y - mu[:, b], np.where(t == b, mu[:, a] - y, mu[:, a] - mu[:, b]))
        index = self.cal_index_
        est = pd.Series(point, index=index, name=f"ite[{query.arm} vs {query.reference}]")

        def interval(level: float):
            lo, hi = self._calibration_intervals(a, b, level)
            return pd.Series(lo, index=index), pd.Series(hi, index=index)

        lo95, hi95 = self._calibration_intervals(a, b, 0.95)
        inf_share = float(np.mean(~np.isfinite(lo95) | ~np.isfinite(hi95)))
        prep = self.prep_
        e = self.cal_e_
        checks = [
            Check(
                "split",
                "pass",
                {"train": self.n_train_, "calibration": self.n_cal_},
                message=f"models fitted on {self.n_train_} units; intervals calibrated on {self.n_cal_} others",
            ),
            Check(
                "outcome_fit",
                "warn" if any(np.isfinite(v) and v < -0.02 for v in self.outcome_r2_.values()) else "pass",
                {"model": describe(self.mu_models_[0]), "r2_on_calibration": self.outcome_r2_},
                threshold=-0.02,
                message="R squared of the outcome models on the calibration units; a poor model gives valid but "
                "wide intervals",
            ),
            Check(
                "infinite_intervals",
                "warn" if inf_share > 0 else "pass",
                inf_share,
                threshold=0.0,
                message=(
                    f"{inf_share:.1%} of the 95% intervals are unbounded: their weight is too large next to the "
                    "calibration units' (poor overlap, or too few calibration units)"
                    if inf_share > 0
                    else "every 95% interval is bounded"
                ),
            ),
            Check(
                "overlap",
                "warn" if float(np.mean(np.minimum(e[:, a], e[:, b]) < 0.05)) > 0.05 else "pass",
                float(np.mean(np.minimum(e[:, a], e[:, b]) < 0.05)),
                threshold=0.05,
                message="share of calibration units with a propensity below 0.05 for either arm",
            ),
            Check(
                "coverage_scope",
                "pass",
                "marginal",
                message="coverage holds on average over units, not for each covariate value; for units seen in an "
                "arm, the interval is for the effect with their observed outcome plugged in",
            ),
            interference_check(prep),
        ]
        diag = Diagnostics()
        for c in checks:
            if c is not None:
                diag.add(c)
        assumptions = base_assumptions(prep, randomized=self.propensity_model is None) + [
            Assumption(
                "units are exchangeable (drawn independently from one population)",
                testable=False,
                status="assumed",
                note="the finite-sample guarantee rests on it",
            ),
            Assumption(
                "the propensity model is right (the weights are the true covariate shift)",
                testable=True,
                status="exact under randomisation" if self.propensity_model is None else "see overlap",
            ),
        ]

        def predictor(data: CausalData) -> np.ndarray:
            X = self._new_matrix(data)
            mu_new = self._mu(X)
            return mu_new[:, a] - mu_new[:, b]

        return CATEResult(
            query=query,
            estimate=est,
            uncertainty=Uncertainty(kind="conformal", interval=interval),
            diagnostics=diag,
            assumptions=tuple(assumptions),
            provenance=self._provenance(),
            predictor=predictor,
        )


def weighted_conformal_quantile(scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray, level: float) -> np.ndarray:
    """The weighted conformal quantile for each test point (Tibshirani et al., 2019).

    The calibration scores get weights ``w_cal`` and the test point a point
    mass at infinity with weight ``w_test``; the result is the smallest score
    at which the normalised cumulative weight reaches ``level`` (``inf`` when
    only the point at infinity reaches it).
    """
    scores, w_cal, w_test = np.asarray(scores, float), np.asarray(w_cal, float), np.asarray(w_test, float)
    if not 0 < level < 1:
        raise ValueError("level is between 0 and 1")
    order = np.argsort(scores, kind="stable")
    s, cum = scores[order], np.cumsum(w_cal[order])
    need = level * (cum[-1] + w_test)
    idx = np.searchsorted(cum, need * (1 - 1e-12), side="left")
    out = np.full(len(w_test), np.inf)
    ok = idx < len(s)
    out[ok] = s[idx[ok]]
    return out


def _kfold(n: int, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    assign = rng.permutation(n) % k
    return [(np.flatnonzero(assign != f), np.flatnonzero(assign == f)) for f in range(k)]
