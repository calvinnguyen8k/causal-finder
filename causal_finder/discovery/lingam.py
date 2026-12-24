#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (causalsim/discovery/__init__.py, CausalDiscovery._entropy
# and _lingam_algorithm). Modified for causal-finder: adaptive-lasso pruning
# (the lingam package's default) next to the t-test pruning, required and
# forbidden edges, weights on the result, ICA-LiNGAM and VAR-LiNGAM added.
"""The LiNGAM family: linear non-Gaussian acyclic models.

In a linear model whose noise terms are independent and **non-Gaussian**,
the whole DAG (not just its equivalence class) is identified (Shimizu et al.,
2006). With Gaussian noise it is not, and these methods then return a DAG
whose directions are arbitrary; a ``noise_gaussianity`` diagnostic flags it.

- :class:`DirectLiNGAM` (Shimizu et al., 2011): finds the causal order one
  variable at a time, by pairwise likelihood-ratio measures of independence
  between a variable and the residuals of the others regressed on it.
- :class:`ICALiNGAM` (Shimizu et al., 2006): independent component analysis,
  then the row permutation and scaling that make the mixing matrix acyclic.
- :class:`VARLiNGAM` (Hyvarinen et al., 2010): a vector autoregression for
  lagged effects, then DirectLiNGAM on its residuals for contemporaneous ones.

After the order is found, edges are pruned: ``prune="adaptive_lasso"``
(adaptive lasso with BIC, as in the ``lingam`` package) or ``"ttest"``
(ordinary least squares t-tests at ``alpha``, as in causalsim).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA
from sklearn.linear_model import LassoLarsIC

from ..core.base import Discoverer
from ..core.data import CausalData
from ..core.design import LinearRegression, gram_inverse, least_squares
from ..core.graph import DAG, Graph, TimeGraph
from ..core.query import Query, Structure
from ..core.random import check_random_state
from ..core.result import Assumption, Check, Diagnostics, GraphResult
from ._common import Knowledge, base_assumptions, graph_result, knowledge_of, prepare
from .granger import lag_matrices


# --------------------------------------------------------------------------- building blocks
def _entropy(u: np.ndarray) -> float:
    """Maximum-entropy approximation of the differential entropy of a standardised variable (Hyvarinen, 1998)."""
    k1, k2, gamma = 79.047, 7.4129, 0.37457
    return float(
        (1 + np.log(2 * np.pi)) / 2
        - k1 * (np.mean(np.log(np.cosh(u))) - gamma) ** 2
        - k2 * (np.mean(u * np.exp(-(u**2) / 2))) ** 2
    )


def _std(v: np.ndarray) -> np.ndarray:
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v - v.mean()


def direct_lingam_order(X: np.ndarray, must_precede: list[set[int]] | None = None) -> list[int]:
    """Causal order by DirectLiNGAM's pairwise measure.

    ``must_precede[i]`` lists variables that must come before ``i`` (from tiers
    and required edges); only variables whose predecessors are all placed are
    candidates.
    """
    n, d = X.shape
    R = X - X.mean(axis=0)
    remaining = list(range(d))
    order: list[int] = []
    while remaining:
        placed = set(order)
        cands = [i for i in remaining if must_precede is None or must_precede[i] <= placed]
        if not cands:
            raise ValueError("background knowledge is cyclic: no variable can come next")
        if len(cands) == 1 or len(remaining) == 1:
            best = cands[0]
        else:
            stdv = {j: _std(R[:, j]) for j in remaining}
            ent = {j: _entropy(stdv[j]) for j in remaining}
            scores = []
            for i in cands:
                xi = stdv[i]
                m = 0.0
                for j in remaining:
                    if j == i:
                        continue
                    xj = stdv[j]
                    rho = float(np.mean(xi * xj))
                    ri_j = _std(xi - rho * xj)
                    rj_i = _std(xj - rho * xi)
                    diff = (ent[j] + _entropy(ri_j)) - (ent[i] + _entropy(rj_i))
                    m -= min(0.0, diff) ** 2
                scores.append(m)
            best = cands[int(np.argmax(scores))]
        order.append(best)
        remaining.remove(best)
        xb = R[:, best]
        denom = float(xb @ xb)
        if denom > 0:
            for j in remaining:
                R[:, j] = R[:, j] - (float(R[:, j] @ xb) / denom) * xb
    return order


def prune(target: np.ndarray, predictors: np.ndarray, method: str, alpha: float) -> np.ndarray:
    """Coefficients of ``target`` on ``predictors`` after pruning (zeros for pruned edges)."""
    coef = np.zeros(predictors.shape[1])
    if predictors.shape[1] == 0:
        return coef
    if method == "adaptive_lasso":
        Zs = (predictors - predictors.mean(axis=0)) / predictors.std(axis=0)
        ys = (target - target.mean()) / target.std()
        w = np.abs(LinearRegression().fit(Zs, ys).coef_)
        reg = LassoLarsIC(criterion="bic").fit(Zs * w, ys)
        keep = np.abs(reg.coef_ * w) > 0
    elif method == "ttest":
        Z = np.column_stack([np.ones(len(target)), predictors])
        beta = least_squares(Z, target)
        resid = target - Z @ beta
        dof = max(len(target) - Z.shape[1], 1)
        cov = float(resid @ resid) / dof * gram_inverse(Z)
        se = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
        beta[np.abs(beta) * Z.std(axis=0) < 1e-10 * target.std()] = 0.0  # rounding, if the others fit exactly
        keep = (2 * stats.t.sf(np.abs(beta / se), dof) < alpha)[1:]
    else:
        raise ValueError("prune is 'adaptive_lasso' or 'ttest'")
    if keep.any():
        coef[keep] = LinearRegression().fit(predictors[:, keep], target).coef_
    return coef


def weights_from_order(X: np.ndarray, order: list[int], method: str, alpha: float, allowed=None) -> np.ndarray:
    """``W[i, j]``: effect of ``i`` on ``j`` (zero if pruned). ``allowed(i, j)`` vetoes edges."""
    d = X.shape[1]
    W = np.zeros((d, d))
    for pos in range(1, d):
        child = order[pos]
        preds = [p for p in order[:pos] if allowed is None or allowed(p, child)]
        if preds:
            W[preds, child] = prune(X[:, child], X[:, preds], method, alpha)
    return W


def _gaussian_check(residuals: np.ndarray, names: list, threshold: float = 0.05) -> Check:
    p = [stats.jarque_bera(residuals[:, k]).pvalue for k in range(residuals.shape[1])]
    gauss = [names[k] for k, pk in enumerate(p) if pk > threshold]
    if len(gauss) >= 2:
        return Check(
            "noise_gaussianity",
            "warn",
            value=gauss,
            threshold=threshold,
            message=f"the noise of {gauss} is consistent with a Gaussian (Jarque-Bera p > {threshold}); "
            "LiNGAM cannot identify the directions of edges among them, which may be arbitrary",
        )
    return Check(
        "noise_gaussianity",
        "pass",
        value=gauss,
        threshold=threshold,
        message="at most one noise term looks Gaussian, so directions are identified",
    )


def _lingam_assumptions(knowledge: Knowledge) -> tuple[Assumption, ...]:
    extra = [
        Assumption("linear relations", testable=True),
        Assumption(
            "independent non-Gaussian noise (at most one Gaussian term)", testable=True, status="see noise_gaussianity"
        ),
    ]
    if knowledge:
        extra.append(knowledge.assumption())
    return base_assumptions(*extra)


class _LiNGAMBase(Discoverer):
    def _check_query(self, query: Query) -> None:
        if not isinstance(query, Structure):
            raise TypeError(f"{type(self).__name__} answers Structure queries, not {type(query).__name__}")

    def _must_precede(self, names: list, knowledge: Knowledge) -> list[set[int]] | None:
        if not knowledge:
            return None
        idx = {v: k for k, v in enumerate(names)}
        out = [set() for _ in names]
        for a, b in knowledge.required:
            out[idx[b]].add(idx[a])
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if knowledge.tier(a) < knowledge.tier(b):
                    out[j].add(i)
        return out

    def _allowed(self, names: list, knowledge: Knowledge):
        if not knowledge:
            return None
        return lambda i, j: not knowledge.is_forbidden(names[i], names[j])

    def _finish(self, prep, X: np.ndarray, order: list[int], knowledge: Knowledge) -> None:
        names = prep.names
        W = weights_from_order(X, order, self.prune, self.alpha, self._allowed(names, knowledge))
        for a, b in knowledge.required:
            i, j = names.index(a), names.index(b)
            if W[i, j] == 0:
                preds = [p for p in order[: order.index(j)] if W[p, j] != 0 or p == i]
                W[preds, j] = LinearRegression().fit(X[:, preds], X[:, j]).coef_
        resid = X - X.mean(axis=0) - (X - X.mean(axis=0)) @ W
        self.names_ = names
        self.causal_order_ = [names[k] for k in order]
        self.weights_ = pd.DataFrame(W, index=names, columns=names)
        self.graph_ = DAG(names, [(names[i], names[j]) for i, j in zip(*np.nonzero(W), strict=True)])
        self._gauss = _gaussian_check(resid, names)
        self._knowledge = knowledge

    def _estimate(self, query: Query) -> GraphResult:
        self._check_query(query)
        diag = Diagnostics()
        diag.add(self._gauss)
        diag.add(Check("causal_order", "pass", value=self.causal_order_, message="estimated causal order"), warn=False)
        return graph_result(self, query, self.graph_, "dag", diag, _lingam_assumptions(self._knowledge))


class DirectLiNGAM(_LiNGAMBase):
    """DirectLiNGAM (Shimizu et al., 2011).

    Parameters
    ----------
    prune : {"adaptive_lasso", "ttest"}
    alpha : float
        Significance level for ``prune="ttest"``.
    variables, tiers, required, forbidden : as for :class:`PC`. Tiers and
        required edges constrain the causal order; forbidden edges are pruned.

    Notes
    -----
    Returns a DAG with edge weights in ``weights_`` (``weights_.loc[a, b]`` is
    the direct effect of ``a`` on ``b``).
    """

    def __init__(
        self,
        prune: str = "adaptive_lasso",
        alpha: float = 0.01,
        variables: Iterable[Hashable] | None = None,
        tiers: dict | None = None,
        required: Iterable | None = None,
        forbidden: Iterable | None = None,
    ) -> None:
        self.prune = prune
        self.alpha = alpha
        self.variables = variables
        self.tiers = tiers
        self.required = required
        self.forbidden = forbidden

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        prep = prepare(data, self.variables, numeric_only=True)
        knowledge = knowledge_of(self)
        knowledge.validate(prep.names)
        order = direct_lingam_order(prep.X, self._must_precede(prep.names, knowledge))
        self._finish(prep, prep.X, order, knowledge)


def _order_from_lower_triangular(B: np.ndarray) -> list[int] | None:
    """A causal order that makes ``B`` (``B[i, j]``: effect of j on i) strictly lower triangular, if one exists."""
    remaining = list(range(B.shape[0]))
    order = []
    M = B.copy()
    while remaining:
        sub = np.abs(M[np.ix_(remaining, remaining)]).sum(axis=1)
        zero = [remaining[k] for k in np.where(sub == 0)[0]]
        if not zero:
            return None
        order.append(zero[0])
        remaining.remove(zero[0])
    return order


def ica_lingam_order(X: np.ndarray, random_state=None, max_iter: int = 1000) -> list[int]:
    """Causal order from ICA (Shimizu et al., 2006)."""
    seed = (
        random_state if isinstance(random_state, int | None) else int(check_random_state(random_state).integers(2**31))
    )
    ica = FastICA(max_iter=max_iter, whiten="unit-variance", random_state=seed)
    ica.fit(X)
    W = ica.components_
    _, perm = linear_sum_assignment(1 / np.abs(W))
    PW = np.zeros_like(W)
    PW[perm] = W
    PW = PW / np.diag(PW)[:, None]
    B = np.eye(len(W)) - PW
    d = B.shape[0]
    flat = np.argsort(np.abs(B), axis=None)
    pos = np.column_stack(np.unravel_index(flat, B.shape))
    first = d * (d + 1) // 2
    for i, j in pos[:first]:
        B[i, j] = 0
    for i, j in pos[first:]:
        order = _order_from_lower_triangular(B)
        if order is not None:
            return order
        B[i, j] = 0
    return _order_from_lower_triangular(B) or list(range(d))


class ICALiNGAM(_LiNGAMBase):
    """ICA-LiNGAM (Shimizu et al., 2006).

    Parameters as for :class:`DirectLiNGAM`, plus ``random_state`` and
    ``max_iter`` for FastICA. Tiers and required edges are not supported (the
    ICA step cannot use them); forbidden edges are pruned.
    """

    def __init__(
        self,
        prune: str = "adaptive_lasso",
        alpha: float = 0.01,
        max_iter: int = 1000,
        random_state=None,
        variables: Iterable[Hashable] | None = None,
        forbidden: Iterable | None = None,
    ) -> None:
        self.prune = prune
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.variables = variables
        self.forbidden = forbidden

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        prep = prepare(data, self.variables, numeric_only=True)
        knowledge = knowledge_of(self)
        knowledge.validate(prep.names)
        X = (prep.X - prep.X.mean(axis=0)) / prep.X.std(axis=0)  # the order compares coefficients across columns
        order = ica_lingam_order(X, self.random_state, self.max_iter)
        self._finish(prep, prep.X, order, knowledge)


class VARLiNGAM(_LiNGAMBase):
    """VAR-LiNGAM (Hyvarinen, Zhang, Shimizu and Hoyer, 2010) for time series and panels.

    Fits a vector autoregression with ``lags`` lags by least squares (pooled
    over units in a panel), runs DirectLiNGAM on its residuals for the
    contemporaneous graph ``B0``, and sets the lagged effects to
    ``B_k = (I - B0) M_k``. Every effect is then pruned given the causal order.

    Needs ``CausalData`` with ``time`` (and ``unit`` for panels). Returns a
    :class:`TimeGraph` (``represents="time"``); ``weights_`` maps each lag to
    a weight matrix (``weights_[k].loc[a, b]``: effect of ``a`` at ``t - k``
    on ``b`` at ``t``).
    """

    def __init__(
        self,
        lags: int = 1,
        prune: str = "adaptive_lasso",
        alpha: float = 0.01,
        variables: Iterable[Hashable] | None = None,
    ) -> None:
        self.lags = lags
        self.prune = prune
        self.alpha = alpha
        self.variables = variables

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.lags < 1:
            raise ValueError("lags is at least 1")
        prep = prepare(data, self.variables, numeric_only=True)
        names, d = prep.names, len(prep.names)
        Y, lagged = lag_matrices(data, names, self.lags)
        Z = np.column_stack([np.ones(len(Y)), *lagged])
        coef = least_squares(Z, Y)
        resid = Y - Z @ coef
        M = [coef[1 + k * d : 1 + (k + 1) * d].T for k in range(self.lags)]  # M[k][i, j]: j at t-k-1 -> i
        order = direct_lingam_order(resid)
        # prune every effect given the order: contemporaneous parents earlier in the order, all lagged values
        W0 = np.zeros((d, d))
        Wk = [np.zeros((d, d)) for _ in range(self.lags)]
        L = np.column_stack(lagged)
        for pos, child in enumerate(order):
            earlier = order[:pos]
            P = np.column_stack([Y[:, earlier], L]) if earlier else L
            c = prune(Y[:, child], P, self.prune, self.alpha)
            W0[earlier, child] = c[: len(earlier)]
            for k in range(self.lags):
                Wk[k][:, child] = c[len(earlier) + k * d : len(earlier) + (k + 1) * d]
        B0 = W0.T
        unpruned = {k + 1: (np.eye(d) - B0) @ M[k] for k in range(self.lags)}
        edges = [(names[i], names[j], 0) for i, j in zip(*np.nonzero(W0), strict=True)]
        for k in range(self.lags):
            edges += [(names[i], names[j], k + 1) for i, j in zip(*np.nonzero(Wk[k]), strict=True)]
        self.names_ = names
        self.causal_order_ = [names[k] for k in order]
        self.weights_ = {0: pd.DataFrame(W0, index=names, columns=names)}
        self.weights_.update({k + 1: pd.DataFrame(Wk[k], index=names, columns=names) for k in range(self.lags)})
        self.var_coefficients_ = {k: pd.DataFrame(m.T, index=names, columns=names) for k, m in unpruned.items()}
        self.graph_ = TimeGraph(names, edges)
        res0 = resid - resid @ W0
        self._gauss = _gaussian_check(res0, names)
        self._knowledge = Knowledge()

    def _estimate(self, query: Query) -> GraphResult:
        self._check_query(query)
        diag = Diagnostics()
        diag.add(self._gauss)
        diag.add(
            Check("causal_order", "pass", value=self.causal_order_, message="estimated contemporaneous causal order"),
            warn=False,
        )
        extra = Assumption("stationarity and correct lag length", testable=True)
        return graph_result(self, query, self.graph_, "time", diag, (*_lingam_assumptions(self._knowledge), extra))
