# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Bootstrap edge stability and consensus graphs.

:class:`BootstrapEnsemble` refits a discoverer on bootstrap resamples and
reports how often each edge appears (Friedman, Goldszmidt and Wyner, 1999).
The frequencies are the uncertainty a single run of PC or GES lacks. They are
not posterior probabilities and not calibrated: an edge in 95% of resamples
can still be wrong if the method's assumptions fail (a hidden confounder makes
the same spurious edge appear in every resample).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.base import Discoverer
from ..core.data import CausalData
from ..core.exceptions import GraphError
from ..core.graph import DAG, PDAG, Graph, TimeGraph
from ..core.parallel import parallel_map
from ..core.query import Query, Structure
from ..core.random import check_random_state
from ..core.result import Check, Diagnostics, GraphResult
from ._common import graph_result


def _resample_plan(data: CausalData, rng: np.random.Generator) -> np.ndarray:
    """The draws of one bootstrap resample: units for a panel, rows otherwise."""
    frame = data.frame
    if data.time is not None:
        if data.unit is None:
            raise ValueError(
                "bootstrapping one time series is not supported; give a panel with unit= so whole "
                "series can be resampled"
            )
        n_units = len(pd.unique(frame[data.unit]))
        return rng.choice(n_units, size=n_units, replace=True)
    return rng.choice(len(frame), size=len(frame), replace=True)


def _apply_resample(data: CausalData, pick: np.ndarray) -> CausalData:
    frame = data.frame
    if data.time is not None:
        units = pd.unique(frame[data.unit])
        parts = []
        for new_id, k in enumerate(pick):
            part = frame[frame[data.unit] == units[k]].copy()
            part[data.unit] = new_id
            parts.append(part)
        new = pd.concat(parts, ignore_index=True)
    else:
        new = frame.iloc[pick].reset_index(drop=True)
    return data._with_frame(new, None)


def _edge_keys(g) -> list[tuple]:
    if isinstance(g, TimeGraph):
        return [(e.source, f"-({e.lag})->", e.target) for e in g.edges]
    return [(e.u, e.type, e.v) for e in g.edges]


class BootstrapEnsemble(Discoverer):
    """Refit ``base`` on ``n_bootstrap`` resamples and vote.

    Parameters
    ----------
    base : Discoverer
        Any discoverer; it is cloned for every resample.
    n_bootstrap : int
    threshold : float
        An adjacency enters the consensus graph if it appears in at least
        this share of resamples; it then takes its most frequent orientation.
    random_state : int, optional

    Notes
    -----
    Panels with ``time`` are resampled by whole unit. The result carries
    ``edge_confidence`` (``{(u, type, v): share}``) and ``edge_frequencies_``
    (a table with adjacency and orientation shares).
    """

    def __init__(self, base: Discoverer, n_bootstrap: int = 100, threshold: float = 0.5, random_state=None) -> None:
        self.base = base
        self.n_bootstrap = n_bootstrap
        self.threshold = threshold
        self.random_state = random_state

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.n_bootstrap < 2:
            raise ValueError("n_bootstrap is at least 2")
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold is in (0, 1]")
        rng = check_random_state(self.random_state)
        edges: Counter = Counter()
        pairs: Counter = Counter()
        represents, nodes, failures = None, None, 0
        is_time = False
        # draw every resample's randomness first, in the order of a sequential run, so the backend
        # (sequential, joblib or spark) cannot change the result
        seeded = "random_state" in self.base.get_params(deep=False)
        plans = []
        for _ in range(self.n_bootstrap):
            seed = int(rng.integers(2**31 - 1)) if seeded else None
            plans.append((seed, _resample_plan(data, rng)))
        base = self.base

        def fit_one(plan):
            seed, pick = plan
            m = clone(base)
            if seed is not None:
                m.set_params(random_state=seed)
            try:
                return m.fit(_apply_resample(data, pick)).estimate(Structure())
            except (ValueError, np.linalg.LinAlgError):
                return None

        for res in parallel_map(fit_one, plans):
            if res is None:
                failures += 1
                continue
            represents = res.represents
            self._assumptions = res.assumptions
            g = res.estimate
            is_time = isinstance(g, TimeGraph)
            nodes = list(g.variables) if is_time else list(g.nodes)
            keys = _edge_keys(g)
            edges.update(keys)
            pairs.update({(frozenset((u, v)), t.split(">")[0] if is_time else "") for u, t, v in keys})
        ok = self.n_bootstrap - failures
        if ok == 0:
            raise ValueError("the base method failed on every resample")
        self.n_successful_ = ok
        self.failures_ = failures
        rows = []
        for (u, t, v), c in sorted(edges.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            lagtag = t.split(">")[0] if is_time else ""
            rows.append(
                {
                    "u": u,
                    "type": t,
                    "v": v,
                    "frequency": c / ok,
                    "adjacency_frequency": pairs[(frozenset((u, v)), lagtag)] / ok,
                }
            )
        self.edge_frequencies_ = pd.DataFrame(rows, columns=["u", "type", "v", "frequency", "adjacency_frequency"])
        self.edge_confidence_ = {(r["u"], r["type"], r["v"]): r["frequency"] for r in rows}
        # consensus: per adjacency, the most frequent orientation
        chosen: dict[tuple, tuple] = {}
        for r in rows:
            key = (frozenset((r["u"], r["v"])), r["type"].split(">")[0] if is_time else "")
            if r["adjacency_frequency"] >= self.threshold and key not in chosen:
                chosen[key] = (r["u"], r["type"], r["v"])
        self._valid = True
        if is_time:
            lag_edges = [(u, v, int(t[2:-3])) for u, t, v in chosen.values()]
            try:
                self.graph_ = TimeGraph(nodes, lag_edges)
            except GraphError:
                self.graph_ = TimeGraph(nodes, [e for e in lag_edges if e[2] > 0])
                self._valid = False
            self.represents_ = "time"
            return
        g = Graph(nodes, [(u, v, t) for u, t, v in chosen.values()])
        view = {"cpdag": PDAG, "dag": DAG}.get(represents)
        if view is not None:
            try:
                g = view(g.nodes, [(e.u, e.v, e.type) for e in g.edges])
            except GraphError:
                self._valid = False
        self.graph_ = g
        self.represents_ = represents if self._valid else "graph"

    def _estimate(self, query: Query) -> GraphResult:
        if not isinstance(query, Structure):
            raise TypeError(f"BootstrapEnsemble answers Structure queries, not {type(query).__name__}")
        diag = Diagnostics()
        diag.add(
            Check(
                "resamples",
                "warn" if self.failures_ else "pass",
                value=self.n_successful_,
                message=f"{self.n_successful_} of {self.n_bootstrap} resamples fitted",
            ),
            warn=False,
        )
        diag.add(
            Check(
                "consensus_valid",
                "pass" if self._valid else "warn",
                value=self._valid,
                message="the consensus graph is a valid graph of the base method's kind"
                if self._valid
                else "the per-edge vote produced a cycle; the consensus is returned as a plain graph",
            ),
            warn=False,
        )
        return graph_result(
            self, query, self.graph_, self.represents_, diag, self._assumptions, edge_confidence=self.edge_confidence_
        )
