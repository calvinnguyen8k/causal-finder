# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Graph recovery metrics: SHD, adjacency and orientation precision/recall."""

from __future__ import annotations

from collections.abc import Hashable

from ..core.graph import Graph


def _edge_map(g: Graph) -> dict[frozenset, frozenset[tuple[Hashable, str, Hashable]]]:
    out: dict[frozenset, set] = {}
    for e in g.edges:
        out.setdefault(frozenset((e.u, e.v)), set()).add((e.u, e.type, e.v))
    return {k: frozenset(v) for k, v in out.items()}


def _check_nodes(estimated: Graph, true: Graph) -> None:
    if set(estimated.nodes) != set(true.nodes):
        raise ValueError("the two graphs must have the same nodes")


def shd(estimated: Graph, true: Graph) -> int:
    """Structural Hamming distance: pairs of nodes whose edges differ.

    A missing edge, an extra edge, and a wrong orientation or edge type each
    count once (a reversed edge is one error, not two). Compare like with
    like: a learned CPDAG against ``true.to_cpdag()``, a DAG against a DAG.
    """
    _check_nodes(estimated, true)
    a, b = _edge_map(estimated), _edge_map(true)
    return sum(1 for pair in set(a) | set(b) if a.get(pair) != b.get(pair))


def _prf(tp: int, n_pred: int, n_true: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 1.0
    r = tp / n_true if n_true else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def graph_metrics(estimated: Graph, true: Graph) -> dict[str, float]:
    """SHD plus adjacency and arrowhead precision, recall and F1.

    Arrowhead metrics count directed edges ``u -> v`` (and arrowheads of
    ``<->``): precision is the share of the estimate's arrowheads that are in
    the truth, recall the share of the truth's arrowheads that were found.
    """
    _check_nodes(estimated, true)
    a, b = _edge_map(estimated), _edge_map(true)
    adj_tp = len(set(a) & set(b))
    ap, ar, af = _prf(adj_tp, len(a), len(b))

    def heads(g: Graph) -> set[tuple]:
        h = set()
        for e in g.edges:
            if e.mark_v == ">":
                h.add((e.u, e.v))
            if e.mark_u == ">":
                h.add((e.v, e.u))
        return h

    ha, hb = heads(estimated), heads(true)
    op, orr, of = _prf(len(ha & hb), len(ha), len(hb))
    return {
        "shd": float(shd(estimated, true)),
        "adjacency_precision": ap,
        "adjacency_recall": ar,
        "adjacency_f1": af,
        "arrowhead_precision": op,
        "arrowhead_recall": orr,
        "arrowhead_f1": of,
        "n_edges_estimated": float(len(a)),
        "n_edges_true": float(len(b)),
    }
