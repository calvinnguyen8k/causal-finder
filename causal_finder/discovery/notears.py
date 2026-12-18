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
# Derived from PyCausalSim (causalsim/discovery/__init__.py,
# CausalDiscovery._notears_algorithm). Modified for causal-finder: convergence
# diagnostics on the result, forbidden edges, optional standardisation, the
# weight matrix kept on the fitted object, and the fit/estimate interface.
"""Linear NOTEARS (Zheng, Aragam, Ravikumar and Xing, 2018).

Minimises the least-squares loss of ``X = X W`` plus an L1 penalty, subject
to ``h(W) = trace(exp(W * W)) - d = 0``, which holds exactly when ``W`` is
acyclic. Solved by an augmented Lagrangian with L-BFGS-B; weights below
``w_threshold`` are then set to zero.

NOTEARS is a heuristic: the problem is non-convex and the returned DAG is a
local optimum. Its directions are reliable only when noise scales are
comparable. With raw data it tends to order variables by increasing variance
("varsortability", Reisach, Seiler and Weichwald, 2021), which inflates its
scores on simulated benchmarks; ``standardize=True`` removes that crutch.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from ..core.base import Discoverer
from ..core.data import CausalData
from ..core.graph import DAG, Graph
from ..core.query import Query, Structure
from ..core.result import Assumption, Check, Diagnostics, GraphResult
from ._common import base_assumptions, graph_result, knowledge_of, prepare


def notears_linear(
    X: np.ndarray,
    lambda1: float,
    max_iter: int,
    h_tol: float,
    rho_max: float,
    bounds_mask: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Return the unthresholded ``W`` (``W[i, j]``: effect of i on j) and convergence information."""
    n, d = X.shape

    def adj(w: np.ndarray) -> np.ndarray:
        return (w[: d * d] - w[d * d :]).reshape(d, d)

    def h_and_grad(W: np.ndarray) -> tuple[float, np.ndarray]:
        E = linalg.expm(W * W)
        return float(np.trace(E) - d), E.T * W * 2

    state = {"rho": 1.0, "alpha": 0.0}

    # The least-squares loss only needs the covariance: 0.5/n ||X - XW||^2 = 0.5 tr((I - W)' S (I - W)).
    S = X.T @ X / n
    eye = np.eye(d)

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        W = adj(w)
        SW = S @ (eye - W)
        loss = 0.5 * float(np.sum((eye - W) * SW))
        g_loss = -SW
        h, g_h = h_and_grad(W)
        obj = loss + 0.5 * state["rho"] * h * h + state["alpha"] * h + lambda1 * float(w.sum())
        g_smooth = g_loss + (state["rho"] * h + state["alpha"]) * g_h
        return obj, np.concatenate([g_smooth + lambda1, -g_smooth + lambda1], axis=None)

    allowed = bounds_mask.ravel()
    bounds = [(0, None) if a else (0, 0) for _ in range(2) for a in allowed]
    w_est = np.zeros(2 * d * d)
    h = np.inf
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        w_new, h_new = w_est, h
        while state["rho"] < rho_max:
            sol = optimize.minimize(objective, w_est, method="L-BFGS-B", jac=True, bounds=bounds)
            w_new = sol.x
            h_new, _ = h_and_grad(adj(w_new))
            if h_new > 0.25 * h:
                state["rho"] *= 10
            else:
                break
        w_est, h = w_new, h_new
        state["alpha"] += state["rho"] * h
        if h <= h_tol or state["rho"] >= rho_max:
            break
    info = {"h": float(h), "rho": float(state["rho"]), "iterations": iterations, "converged": bool(h <= h_tol)}
    return adj(w_est), info


def _break_cycles(W: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop the weakest edge until the graph is acyclic. Returns the matrix and how many edges were dropped."""
    dropped = 0
    while not Graph(range(W.shape[0]), list(zip(*np.nonzero(W), strict=True))).is_acyclic():
        nz = np.argwhere(W != 0)
        i, j = min(nz, key=lambda ij: abs(W[ij[0], ij[1]]))
        W[i, j] = 0.0
        dropped += 1
    return W, dropped


class NOTEARS(Discoverer):
    """Linear NOTEARS.

    Parameters
    ----------
    lambda1 : float
        L1 penalty.
    w_threshold : float
        Weights smaller than this in absolute value are dropped.
    standardize : bool
        Scale each column to unit variance first (removes the variance-order
        shortcut; see the module notes).
    max_iter, h_tol, rho_max : augmented Lagrangian settings.
    variables, tiers, forbidden : as for :class:`PC`. Required edges are not
        supported.

    Notes
    -----
    Returns a DAG with weights in ``weights_``.
    """

    def __init__(
        self,
        lambda1: float = 0.1,
        w_threshold: float = 0.3,
        standardize: bool = False,
        max_iter: int = 100,
        h_tol: float = 1e-8,
        rho_max: float = 1e16,
        variables: Iterable[Hashable] | None = None,
        tiers: dict | None = None,
        forbidden: Iterable | None = None,
    ) -> None:
        self.lambda1 = lambda1
        self.w_threshold = w_threshold
        self.standardize = standardize
        self.max_iter = max_iter
        self.h_tol = h_tol
        self.rho_max = rho_max
        self.variables = variables
        self.tiers = tiers
        self.forbidden = forbidden

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        prep = prepare(data, self.variables, numeric_only=True)
        knowledge = knowledge_of(self)
        knowledge.validate(prep.names)
        names, d = prep.names, len(prep.names)
        X = prep.X - prep.X.mean(axis=0)
        if self.standardize:
            X = X / X.std(axis=0)
        mask = np.array(
            [[i != j and not knowledge.is_forbidden(names[i], names[j]) for j in range(d)] for i in range(d)]
        )
        W, info = notears_linear(X, self.lambda1, self.max_iter, self.h_tol, self.rho_max, mask)
        W[np.abs(W) < self.w_threshold] = 0.0
        np.fill_diagonal(W, 0.0)
        W, dropped = _break_cycles(W)
        info["cycle_edges_dropped"] = dropped
        self.names_ = names
        self.weights_ = pd.DataFrame(W, index=names, columns=names)
        self.convergence_ = info
        self.graph_ = DAG(names, [(names[i], names[j]) for i, j in zip(*np.nonzero(W), strict=True)])
        self._knowledge = knowledge

    def _estimate(self, query: Query) -> GraphResult:
        if not isinstance(query, Structure):
            raise TypeError(f"NOTEARS answers Structure queries, not {type(query).__name__}")
        info = self.convergence_
        diag = Diagnostics()
        diag.add(
            Check(
                "convergence",
                "pass" if info["converged"] else "warn",
                value=info["h"],
                threshold=self.h_tol,
                message=f"acyclicity residual h={info['h']:.2e} after {info['iterations']} outer iterations "
                f"(rho={info['rho']:.1e})"
                + ("" if info["converged"] else "; the solution may be cyclic before thresholding"),
            )
        )
        diag.add(
            Check(
                "cycles_broken",
                "warn" if info["cycle_edges_dropped"] else "pass",
                value=info["cycle_edges_dropped"],
                threshold=0,
                message=f"{info['cycle_edges_dropped']} weakest edges dropped to remove cycles",
            ),
            warn=False,
        )
        extra = [
            Assumption("linear relations", testable=True),
            Assumption(
                "comparable noise scales",
                testable=False,
                status="directions unreliable otherwise; see varsortability in docs/discovery.md",
            ),
        ]
        if self._knowledge:
            extra.append(self._knowledge.assumption())
        return graph_result(self, query, self.graph_, "dag", diag, base_assumptions(*extra))
