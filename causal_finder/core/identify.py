# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Identification of total effects from a causal graph.

``identify(graph, treatment, outcome, hidden=...)`` returns a strategy: a
covariate adjustment set when one exists (the generalised adjustment
criterion of Perković et al., 2018, which is complete for DAGs and ADMGs), a
front-door set otherwise, or raises :class:`NotIdentified` naming an open
path.

Hidden variables in a DAG are handled by projecting to the ADMG over the
observed nodes first, which preserves every separation and adjustment
statement among observed variables.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from itertools import chain, combinations

from .exceptions import GraphError, NotIdentified
from .graph import ADMG, Graph


@dataclass(frozen=True)
class Identification:
    """How a total effect of ``treatment`` on ``outcome`` is identified.

    ``strategy`` is ``"backdoor"`` (adjust for ``adjustment``), ``"frontdoor"``
    (through ``mediators``) or ``"no_effect"`` (no directed path, so the
    effect is zero).
    """

    treatment: Hashable
    outcome: Hashable
    strategy: str
    adjustment: frozenset = frozenset()
    mediators: frozenset = frozenset()
    alternatives: dict[str, frozenset] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()

    def __str__(self) -> str:
        if self.strategy == "backdoor":
            return f"adjust for {sorted(map(str, self.adjustment))}"
        if self.strategy == "frontdoor":
            return f"front-door through {sorted(map(str, self.mediators))}"
        return "no directed path: the effect is zero"


def _observed_graph(graph: Graph, hidden: Iterable[Hashable]) -> Graph:
    hidden = set(hidden)
    if graph.edge_types - {"->", "<->"}:
        raise GraphError(
            "identify needs a DAG or an ADMG; for a CPDAG, pick a DAG in its class or wait for "
            "the PDAG-aware criterion (Phase 2)"
        )
    if not graph.is_acyclic():
        raise GraphError("the graph has a directed cycle")
    return graph.latent_projection(hidden) if hidden else graph


def proper_causal_path_nodes(graph: Graph, treatment: Hashable, outcome: Hashable) -> set[Hashable]:
    """Nodes other than the treatment on directed paths from treatment to outcome."""
    return (graph.descendants(treatment) & graph.ancestors(outcome, include_self=True)) - {treatment}


def forbidden_nodes(graph: Graph, treatment: Hashable, outcome: Hashable) -> set[Hashable]:
    """Treatment plus descendants of the nodes on proper causal paths."""
    cn = proper_causal_path_nodes(graph, treatment, outcome)
    return {treatment} | (graph.descendants(cn, include_self=True) if cn else set())


def _proper_backdoor_graph(graph: Graph, treatment: Hashable, outcome: Hashable) -> Graph:
    cn = proper_causal_path_nodes(graph, treatment, outcome)
    drop = [(treatment, c) for c in graph.children(treatment) if c in cn]
    return graph.remove_edges(drop).as_graph() if drop else graph


def is_valid_adjustment(
    graph: Graph, treatment: Hashable, outcome: Hashable, adjustment: Iterable[Hashable], hidden: Iterable = ()
) -> bool:
    """Whether ``adjustment`` satisfies the generalised adjustment criterion."""
    g = _observed_graph(graph, hidden)
    z = set(adjustment)
    missing = z - set(g.nodes)
    if missing:
        raise ValueError(f"adjustment set names variables not in the (observed) graph: {sorted(map(str, missing))}")
    if {treatment, outcome} & z:
        raise ValueError("the adjustment set cannot contain the treatment or the outcome")
    if z & forbidden_nodes(g, treatment, outcome):
        return False
    return g_sep(_proper_backdoor_graph(g, treatment, outcome), treatment, outcome, z)


def g_sep(g: Graph, x: Hashable, y: Hashable, z: set) -> bool:
    return g.m_separated(x, y, z)


def canonical_adjustment(graph: Graph, treatment: Hashable, outcome: Hashable, hidden: Iterable = ()) -> frozenset:
    """``An(treatment, outcome)`` minus the forbidden nodes. Valid whenever any set is."""
    g = _observed_graph(graph, hidden)
    an = g.ancestors({treatment, outcome})
    return frozenset(an - forbidden_nodes(g, treatment, outcome) - {outcome})


def optimal_adjustment(graph: Graph, treatment: Hashable, outcome: Hashable) -> frozenset | None:
    """``pa(cn) \\ forb`` (Henckel, Perković and Maathuis, 2022), the most efficient set in a DAG.

    Returns ``None`` when the graph has bidirected edges or the set is not valid.
    """
    if graph.edge_types != {"->"} and graph.edge_types:
        return None
    cn = proper_causal_path_nodes(graph, treatment, outcome)
    if not cn:
        return None
    pa = set(chain.from_iterable(graph.parents(c) for c in cn))
    o = frozenset(pa - forbidden_nodes(graph, treatment, outcome))
    return o if is_valid_adjustment(graph, treatment, outcome, o) else None


def minimal_adjustment(graph: Graph, treatment: Hashable, outcome: Hashable, start: Iterable[Hashable]) -> frozenset:
    """Drop nodes from a valid set while it stays valid (a minimal, not minimum, set)."""
    z = set(start)
    for n in sorted(z, key=str):
        if is_valid_adjustment(graph, treatment, outcome, z - {n}):
            z.discard(n)
    return frozenset(z)


def is_frontdoor(graph: Graph, treatment: Hashable, outcome: Hashable, mediators: Iterable[Hashable]) -> bool:
    """Pearl's front-door criterion for ``mediators``."""
    m = set(mediators)
    if not m or {treatment, outcome} & m:
        return False
    # 1. every directed path from treatment to outcome passes through m
    cut = graph.subgraph([n for n in graph.nodes if n not in m])
    if outcome in cut.descendants(treatment):
        return False
    if not (graph.descendants(treatment) & m):
        return False
    # 2. no open back-door path from treatment to m
    for node in m:
        if not _backdoor_blocked(graph, treatment, node, set()):
            return False
    # 3. treatment blocks every back-door path from m to outcome
    return all(_backdoor_blocked(graph, node, outcome, {treatment}) for node in m)


def _backdoor_blocked(graph: Graph, x: Hashable, y: Hashable, z: set) -> bool:
    """Every path from x to y that starts with an arrow into x is blocked by z."""
    out_edges = [(x, c) for c in graph.children(x)]
    g = graph.remove_edges(out_edges).as_graph() if out_edges else graph
    return g.m_separated(x, y, z)


def identify(
    graph: Graph,
    treatment: Hashable,
    outcome: Hashable,
    hidden: Iterable[Hashable] = (),
    max_frontdoor_size: int = 3,
) -> Identification:
    """Find how the total effect of ``treatment`` on ``outcome`` is identified.

    Tries covariate adjustment first, then a front-door set of at most
    ``max_frontdoor_size`` mediators. Raises :class:`NotIdentified` otherwise.
    """
    g = _observed_graph(graph, hidden)
    for n in (treatment, outcome):
        if n not in g:
            raise KeyError(f"{n!r} is not an observed node of the graph")
    if treatment == outcome:
        raise ValueError("treatment and outcome must differ")
    assumptions = ("the graph is correct", "no unmeasured confounding beyond what the graph shows")
    if outcome not in g.descendants(treatment):
        return Identification(treatment, outcome, "no_effect", assumptions=assumptions)

    if outcome not in g.parents(treatment):
        canon = canonical_adjustment(g, treatment, outcome)
        if is_valid_adjustment(g, treatment, outcome, canon):
            alternatives = {"canonical": canon}
            opt = optimal_adjustment(g, treatment, outcome)
            if opt is not None:
                alternatives["optimal"] = opt
            minimal = minimal_adjustment(g, treatment, outcome, opt if opt is not None else canon)
            alternatives["minimal"] = minimal
            chosen = opt if opt is not None else canon
            return Identification(
                treatment, outcome, "backdoor", adjustment=chosen, alternatives=alternatives, assumptions=assumptions
            )

    candidates = sorted(proper_causal_path_nodes(g, treatment, outcome) - {outcome}, key=str)
    for k in range(1, min(max_frontdoor_size, len(candidates)) + 1):
        for m in combinations(candidates, k):
            if is_frontdoor(g, treatment, outcome, m):
                return Identification(treatment, outcome, "frontdoor", mediators=frozenset(m), assumptions=assumptions)

    raise NotIdentified(
        f"the effect of {treatment!r} on {outcome!r} is not identified by adjustment or a front-door set "
        f"of up to {max_frontdoor_size} variables. {_open_path_hint(g, treatment, outcome)}"
    )


def _open_path_hint(g: Graph, t: Hashable, y: Hashable) -> str:
    bd = _proper_backdoor_graph(g, t, y)
    forb = forbidden_nodes(g, t, y)
    if t in g.spouses(y) or (isinstance(g, ADMG) and y in g.district(t)):
        return f"{t!r} and {y!r} share a hidden common cause (they are in the same district)."
    if y in g.parents(t):
        return f"{y!r} causes {t!r}."
    open_from_t = bd.m_connected(t, set(bd.nodes) - forb - {t, y})
    if y in open_from_t:
        return "Every candidate set leaves a back-door path open, typically through a hidden confounder."
    return ""
