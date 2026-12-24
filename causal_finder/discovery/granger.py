# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Time-series discovery: lag matrices and Granger causality.

Sequences come as ``CausalData`` with a ``time`` column, and a ``unit`` column
for panels (many short series). Lags never cross units: each unit's first
``lags`` rows only serve as history.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from ..core.base import Discoverer
from ..core.data import CausalData
from ..core.design import gram_inverse
from ..core.graph import Graph, TimeGraph
from ..core.query import Query, Structure
from ..core.result import Assumption, Check, Diagnostics, GraphResult
from ._common import graph_result, prepare


def lag_matrices(
    data: CausalData, names: list, lags: int, min_rows: int | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """``Y`` (values at ``t``) and ``[X(t-1), ..., X(t-lags)]``, stacked over units.

    Without a ``time`` column the rows are taken to be in time order.
    """
    frame = data.frame
    order_cols = [c for c in (data.unit, data.time) if c is not None]
    if order_cols:
        frame = frame.sort_values(order_cols, kind="stable")
    groups = [g for _, g in frame.groupby(data.unit, sort=False)] if data.unit is not None else [frame]
    ys, xs = [], [[] for _ in range(lags)]
    for g in groups:
        arr = g[names].to_numpy(dtype=float)
        T = len(arr)
        if T <= lags:
            continue
        ys.append(arr[lags:])
        for k in range(1, lags + 1):
            xs[k - 1].append(arr[lags - k : T - k])
    if not ys:
        raise ValueError(f"no series is longer than {lags} steps")
    Y = np.vstack(ys)
    lagged = [np.vstack(x) for x in xs]
    if len(Y) < (len(names) * lags + 5 if min_rows is None else min_rows):
        raise ValueError(f"too few time steps ({len(Y)} usable rows) for {len(names)} variables and {lags} lags")
    return Y, lagged


def _ols(y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    r = y - Z @ beta
    return beta, float(r @ r), r


class Granger(Discoverer):
    """Granger causality by F-tests on lagged regressions (Granger, 1969).

    ``x`` Granger-causes ``y`` when the past of ``x`` improves the prediction
    of ``y`` given the past of ``y`` (``conditional=False``, the bivariate test
    of ``statsmodels.grangercausalitytests``) or given the past of every
    variable (``conditional=True``, the default, which removes many indirect
    and common-cause links).

    Parameters
    ----------
    lags : int
        Number of lags in every regression.
    alpha : float
        Significance level of each F-test.
    conditional : bool
    include_self : bool
        Also test each variable's own past (autoregressive edges).
    variables : list, optional

    Notes
    -----
    Returns a :class:`TimeGraph`: for a significant pair, an edge at each lag
    whose coefficient is significant on its own, or at the most significant lag
    if none is. ``tests_`` holds every F-statistic and p-value.

    Granger causality is about prediction. It matches the causal graph only
    when there are no hidden common causes, no effects within a time step,
    the lag length is long enough and the sampling is fast enough.
    """

    def __init__(
        self,
        lags: int = 1,
        alpha: float = 0.05,
        conditional: bool = True,
        include_self: bool = True,
        variables: Iterable[Hashable] | None = None,
    ) -> None:
        self.lags = lags
        self.alpha = alpha
        self.conditional = conditional
        self.include_self = include_self
        self.variables = variables

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.lags < 1:
            raise ValueError("lags is at least 1")
        prep = prepare(data, self.variables, numeric_only=True)
        names, d, p = prep.names, len(prep.names), self.lags
        Y, lagged = lag_matrices(data, names, p)
        n = len(Y)
        rows, edges = [], []

        def cols(v: int) -> list[int]:
            return [1 + k * d + v for k in range(p)]

        full_all = np.column_stack([np.ones(n), *lagged])
        for j in range(d):
            for i in range(d):
                if i == j and not self.include_self:
                    continue
                keep_vars = list(range(d)) if self.conditional else sorted({i, j})
                full_cols = [0] + [c for v in keep_vars for c in cols(v)]
                full_cols.sort()
                Zf = full_all[:, full_cols]
                restricted = [c for c in full_cols if c not in cols(i)]
                beta, rss_f, _ = _ols(Y[:, j], Zf)
                _, rss_r, _ = _ols(Y[:, j], full_all[:, restricted])
                df_num, df_den = p, n - Zf.shape[1]
                F = ((rss_r - rss_f) / df_num) / (rss_f / df_den)
                pval = float(stats.f.sf(F, df_num, df_den))
                rows.append(
                    {
                        "cause": names[i],
                        "effect": names[j],
                        "F": float(F),
                        "df_num": df_num,
                        "df_den": df_den,
                        "p_value": pval,
                    }
                )
                if pval < self.alpha:
                    sigma2 = rss_f / df_den
                    cov = sigma2 * gram_inverse(Zf)
                    pos = [full_cols.index(c) for c in cols(i)]
                    tvals = beta[pos] / np.sqrt(np.clip(np.diag(cov)[pos], 1e-300, None))
                    lag_p = 2 * stats.t.sf(np.abs(tvals), df_den)
                    sig = [k + 1 for k in range(p) if lag_p[k] < self.alpha] or [int(np.argmin(lag_p)) + 1]
                    edges += [(names[i], names[j], k) for k in sig]
        self.names_ = names
        self.tests_ = pd.DataFrame(rows, columns=["cause", "effect", "F", "df_num", "df_den", "p_value"])
        self.graph_ = TimeGraph(names, edges)
        self.n_rows_used_ = n

    def _estimate(self, query: Query) -> GraphResult:
        if not isinstance(query, Structure):
            raise TypeError(f"Granger answers Structure queries, not {type(query).__name__}")
        diag = Diagnostics()
        k = len(self.tests_)
        diag.add(
            Check(
                "multiple_testing",
                "warn" if k > 20 else "pass",
                value=k,
                threshold=20,
                message=f"{k} F-tests at alpha={self.alpha} with no correction; expect about "
                f"{self.alpha * k:.1f} false edges among the null pairs",
            ),
            warn=False,
        )
        assumptions = (
            Assumption("no hidden common causes of the series", testable=False),
            Assumption("no effects within a time step (contemporaneous)", testable=False),
            Assumption("stationarity and a long enough lag length", testable=True),
            Assumption("linear relations", testable=True),
        )
        return graph_result(self, query, self.graph_, "time", diag, assumptions)
