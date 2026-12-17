# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Causal graphs.

One immutable :class:`Graph` with typed edge marks, plus views that check a
class of graph (:class:`DAG`, :class:`PDAG`, :class:`ADMG`), and
:class:`TimeGraph` for lagged structures. See Section 3.2 of docs/design.md.

Every edge has a mark at each end: ``"-"`` (tail), ``">"`` (arrowhead) or
``"o"`` (circle, for PAGs). So ``a -> b`` is tail at ``a`` and arrowhead at
``b``; ``a <-> b`` has arrowheads at both ends; ``a -- b`` is undirected.
An undirected edge is a different object from two directed edges, and a
directed cycle can only exist in a plain :class:`Graph`, never in a DAG.

Separation uses the walk criterion of Richardson (2003): a walk m-connects
two nodes given ``Z`` when every collider on it is in ``Z`` and no
non-collider is. On a DAG this is d-separation.

Portions of this file (``consistent_extension``, the Meek rule 4 check) are
Derived from PyCausalSim (Apache License 2.0, Copyright 2025-2026 Brian Curry /
Vector1 Research). Modified for causal-finder: rewritten over hashable node
sets for the immutable Graph types.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .exceptions import GraphError

TAIL, ARROW, CIRCLE = "-", ">", "o"
_MARKS = {TAIL, ARROW, CIRCLE}

# Edge spellings accepted in strings and tuples: (mark at u, mark at v).
_EDGE_TYPES: dict[str, tuple[str, str]] = {
    "->": (TAIL, ARROW),
    "<-": (ARROW, TAIL),
    "--": (TAIL, TAIL),
    "<->": (ARROW, ARROW),
    "o->": (CIRCLE, ARROW),
    "<-o": (ARROW, CIRCLE),
    "o-o": (CIRCLE, CIRCLE),
    "o--": (CIRCLE, TAIL),
    "--o": (TAIL, CIRCLE),
}
_TYPE_OF_MARKS = {marks: name for name, marks in _EDGE_TYPES.items()}
_BACKWARD = {(ARROW, TAIL), (ARROW, CIRCLE), (TAIL, CIRCLE)}


@dataclass(frozen=True, order=True)
class Edge:
    """An edge ``u ? v`` with a mark at each end."""

    u: Hashable
    v: Hashable
    mark_u: str = TAIL
    mark_v: str = ARROW

    def __post_init__(self) -> None:
        if self.u == self.v:
            raise GraphError(f"self-loop on {self.u!r}")
        if self.mark_u not in _MARKS or self.mark_v not in _MARKS:
            raise GraphError(f"unknown edge mark in {self!r}")

    @property
    def type(self) -> str:
        return _TYPE_OF_MARKS[(self.mark_u, self.mark_v)]

    def mark_at(self, node: Hashable) -> str:
        if node == self.u:
            return self.mark_u
        if node == self.v:
            return self.mark_v
        raise KeyError(node)

    def other(self, node: Hashable) -> Hashable:
        return self.v if node == self.u else self.u

    def canonical(self) -> Edge:
        """The same edge in a standard spelling.

        Asymmetric edges point forwards (``->``, ``o->``, ``o--``); symmetric
        ones (``--``, ``<->``, ``o-o``) list their endpoints in sorted order.
        """
        flipped = Edge(self.v, self.u, self.mark_v, self.mark_u)
        if (self.mark_u, self.mark_v) in _BACKWARD:
            return flipped
        if self.mark_u == self.mark_v and _key(self.v) < _key(self.u):
            return flipped
        return self

    @property
    def is_directed(self) -> bool:
        return {self.mark_u, self.mark_v} == {TAIL, ARROW}

    def __str__(self) -> str:
        return f"{self.u} {self.type} {self.v}"


def _key(node: Hashable) -> tuple[str, str]:
    return (type(node).__name__, str(node))


def _parse_edge(spec) -> Edge:
    if isinstance(spec, Edge):
        return spec
    if isinstance(spec, str):
        parts = spec.split()
        if len(parts) != 3 or parts[1] not in _EDGE_TYPES:
            raise GraphError(f"cannot parse edge {spec!r}; write e.g. 'a -> b' or 'a <-> b'")
        u, t, v = parts
        return Edge(u, v, *_EDGE_TYPES[t])
    if isinstance(spec, tuple) and len(spec) == 2:
        return Edge(spec[0], spec[1], TAIL, ARROW)
    if isinstance(spec, tuple) and len(spec) == 3:
        u, v, t = spec
        if t not in _EDGE_TYPES:
            raise GraphError(f"unknown edge type {t!r}; use one of {sorted(_EDGE_TYPES)}")
        return Edge(u, v, *_EDGE_TYPES[t])
    raise GraphError(f"cannot read edge {spec!r}")


class Graph:
    """An immutable graph with typed edge marks.

    >>> g = Graph(edges=["z -> t", "z -> y", "t -> y"])
    >>> sorted(g.parents("y"))
    ['t', 'z']
    >>> g.m_separated("t", "y", {"z"})
    False

    Two nodes may share more than one edge only when the edges have different
    types (as in the "bow" ``t -> y`` plus ``t <-> y``).
    """

    __slots__ = ("_nodes", "_edges", "_adj", "_hash")

    def __init__(self, nodes: Iterable[Hashable] = (), edges: Iterable = ()) -> None:
        node_list: list[Hashable] = []
        seen: set[Hashable] = set()
        for n in nodes:
            if n not in seen:
                node_list.append(n)
                seen.add(n)
        edge_set: set[Edge] = set()
        for spec in edges:
            e = _parse_edge(spec).canonical()
            for n in (e.u, e.v):
                if n not in seen:
                    node_list.append(n)
                    seen.add(n)
            edge_set.add(e)
        # Two edges between the same pair must differ in type.
        by_pair: dict[frozenset, set[str]] = {}
        for e in edge_set:
            by_pair.setdefault(frozenset((e.u, e.v)), set()).add(e.type)
        self._nodes: tuple[Hashable, ...] = tuple(node_list)
        self._edges: frozenset[Edge] = frozenset(edge_set)
        adj: dict[Hashable, list[tuple[Hashable, Edge]]] = {n: [] for n in self._nodes}
        for e in sorted(self._edges):
            adj[e.u].append((e.v, e))
            adj[e.v].append((e.u, e))
        self._adj = adj
        self._hash: int | None = None

    # ------------------------------------------------------------------ basics
    @property
    def nodes(self) -> tuple[Hashable, ...]:
        return self._nodes

    @property
    def edges(self) -> frozenset[Edge]:
        return self._edges

    def __contains__(self, node: Hashable) -> bool:
        return node in self._adj

    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._nodes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Graph):
            return NotImplemented
        return set(self._nodes) == set(other._nodes) and self._edges == other._edges

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash((frozenset(self._nodes), self._edges))
        return self._hash

    def __repr__(self) -> str:
        edges = ", ".join(str(e) for e in sorted(self._edges))
        return f"{type(self).__name__}(nodes={list(self._nodes)!r}, edges=[{edges}])"

    def _check(self, *nodes: Hashable) -> None:
        for n in nodes:
            if n not in self._adj:
                raise KeyError(f"node {n!r} is not in the graph")

    def edges_between(self, u: Hashable, v: Hashable) -> list[Edge]:
        self._check(u, v)
        return [e for (w, e) in self._adj[u] if w == v]

    def adjacent(self, u: Hashable, v: Hashable) -> bool:
        return bool(self.edges_between(u, v))

    def has_edge(self, u: Hashable, v: Hashable, type: str = "->") -> bool:
        """Whether ``u <type> v`` is an edge, e.g. ``has_edge("a", "b", "<->")``."""
        mu, mv = _EDGE_TYPES[type]
        return any(e.mark_at(u) == mu and e.mark_at(v) == mv for e in self.edges_between(u, v))

    def _neighbours(self, node: Hashable, mark_here: str, mark_there: str) -> set[Hashable]:
        self._check(node)
        return {w for (w, e) in self._adj[node] if e.mark_at(node) == mark_here and e.mark_at(w) == mark_there}

    def parents(self, node: Hashable) -> set[Hashable]:
        return self._neighbours(node, ARROW, TAIL)

    def children(self, node: Hashable) -> set[Hashable]:
        return self._neighbours(node, TAIL, ARROW)

    def spouses(self, node: Hashable) -> set[Hashable]:
        """Nodes joined to ``node`` by ``<->``."""
        return self._neighbours(node, ARROW, ARROW)

    def undirected_neighbours(self, node: Hashable) -> set[Hashable]:
        return self._neighbours(node, TAIL, TAIL)

    def neighbours(self, node: Hashable) -> set[Hashable]:
        """All adjacent nodes, whatever the edge type."""
        self._check(node)
        return {w for (w, _) in self._adj[node]}

    def _reach(self, sources: Iterable[Hashable], step) -> set[Hashable]:
        out: set[Hashable] = set()
        frontier = list(sources)
        while frontier:
            n = frontier.pop()
            for w in step(n):
                if w not in out:
                    out.add(w)
                    frontier.append(w)
        return out

    def ancestors(self, nodes: Hashable | Iterable[Hashable], include_self: bool = False) -> set[Hashable]:
        """Nodes with a directed path into ``nodes``."""
        src = _as_set(nodes)
        self._check(*src)
        out = self._reach(src, self.parents)
        return out | src if include_self else out - src

    def descendants(self, nodes: Hashable | Iterable[Hashable], include_self: bool = False) -> set[Hashable]:
        """Nodes reachable from ``nodes`` by a directed path."""
        src = _as_set(nodes)
        self._check(*src)
        out = self._reach(src, self.children)
        return out | src if include_self else out - src

    def has_directed_path(self, u: Hashable, v: Hashable) -> bool:
        return v in self.descendants(u)

    # ------------------------------------------------------------------ kinds
    @property
    def edge_types(self) -> set[str]:
        return {e.type for e in self._edges}

    def is_acyclic(self) -> bool:
        """No directed cycle (undirected, bidirected and circle edges are ignored)."""
        return self._topological_order() is not None

    def _topological_order(self) -> list[Hashable] | None:
        indeg = {n: len(self.parents(n)) for n in self._nodes}
        ready = deque(n for n in self._nodes if indeg[n] == 0)
        order: list[Hashable] = []
        while ready:
            n = ready.popleft()
            order.append(n)
            for c in sorted(self.children(n), key=_key):
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
        return order if len(order) == len(self._nodes) else None

    def topological_order(self) -> list[Hashable]:
        order = self._topological_order()
        if order is None:
            raise GraphError("the graph has a directed cycle")
        return order

    @property
    def kind(self) -> str:
        """``"dag"``, ``"pdag"``, ``"admg"``, ``"pag"``, ``"cyclic"`` or ``"mixed"``."""
        types = self.edge_types
        if not self.is_acyclic():
            return "cyclic"
        if types <= {"->"}:
            return "dag"
        if types <= {"->", "--"}:
            return "pdag"
        if types <= {"->", "<->"}:
            return "admg"
        if types & {"o->", "o-o", "o--"} and types <= {"->", "<->", "o->", "o-o", "--", "o--"}:
            return "pag"
        return "mixed"

    # ------------------------------------------------------------------ separation
    def m_connected(self, x: Hashable | Iterable[Hashable], z: Iterable[Hashable] = ()) -> set[Hashable]:
        """Nodes m-connected to ``x`` given ``z`` (d-connected, on a DAG).

        Defined for DAGs and ADMGs. Undirected and circle edges are rejected,
        because on a PDAG or PAG an unoriented edge does not say which walks
        are open.
        """
        xs, zs = _as_set(x), set(z)
        self._check(*xs, *zs)
        if xs & zs:
            raise ValueError(f"{sorted(xs & zs, key=_key)} are both a source and conditioned on")
        if self.edge_types - {"->", "<->"}:
            raise GraphError(
                "separation is defined here for DAGs and ADMGs only; this graph has "
                f"{sorted(self.edge_types - {'->', '<->'})} edges"
            )
        # States: (node, mark at the node on the edge used to arrive).
        out = set(xs)
        seen: set[tuple[Hashable, str]] = set()
        queue: deque[tuple[Hashable, str]] = deque()
        for s in xs:
            for w, e in self._adj[s]:
                queue.append((w, e.mark_at(w)))
        while queue:
            state = queue.popleft()
            if state in seen:
                continue
            seen.add(state)
            node, mark_in = state
            out.add(node)
            for w, e in self._adj[node]:
                collider = mark_in == ARROW and e.mark_at(node) == ARROW
                if collider == (node in zs):
                    queue.append((w, e.mark_at(w)))
        return out

    def m_separated(
        self, x: Hashable | Iterable[Hashable], y: Hashable | Iterable[Hashable], z: Iterable[Hashable] = ()
    ) -> bool:
        """Whether every node in ``x`` is m-separated from every node in ``y`` given ``z``."""
        ys = _as_set(y)
        self._check(*ys)
        zs = set(z)
        if ys & zs:
            raise ValueError("y and z overlap")
        return not (self.m_connected(x, zs) & ys)

    d_separated = m_separated

    # ------------------------------------------------------------------ edits
    def add_edges(self, edges: Iterable) -> Graph:
        return type(self)(self._nodes, [*self._edges, *edges])

    def remove_edges(self, edges: Iterable) -> Graph:
        drop = {_parse_edge(e).canonical() for e in edges}
        missing = drop - self._edges
        if missing:
            raise GraphError(f"edges not in the graph: {sorted(str(e) for e in missing)}")
        return type(self)(self._nodes, self._edges - drop)

    def subgraph(self, nodes: Iterable[Hashable]) -> Graph:
        keep = _as_set(nodes)
        self._check(*keep)
        return type(self)(
            [n for n in self._nodes if n in keep],
            [e for e in self._edges if e.u in keep and e.v in keep],
        )

    def as_graph(self) -> Graph:
        """This graph as a plain :class:`Graph` (no kind check)."""
        return Graph(self._nodes, self._edges)

    def latent_projection(self, hidden: Iterable[Hashable]) -> ADMG:
        """The ADMG over the observed nodes (Verma and Pearl, 1990).

        ``a -> b`` when a directed path runs from ``a`` to ``b`` through hidden
        nodes only; ``a <-> b`` when both have a hidden ancestor reached through
        hidden nodes only (or are already joined by ``<->``).
        """
        hid = _as_set(hidden)
        self._check(*hid)
        if self.edge_types - {"->", "<->"}:
            raise GraphError("latent projection needs a DAG or an ADMG")
        obs = [n for n in self._nodes if n not in hid]

        def hidden_children_closure(start: Hashable) -> set[Hashable]:
            # observed nodes reached by directed paths whose intermediate nodes are hidden
            reached: set[Hashable] = set()
            stack = list(self.children(start))
            seen: set[Hashable] = set()
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                if n in hid:
                    stack.extend(self.children(n))
                else:
                    reached.add(n)
            return reached

        edges: set[tuple] = set()
        for a in obs:
            for b in hidden_children_closure(a):
                edges.add((a, b, "->"))
        for h in hid:
            reached = hidden_children_closure(h)
            for a, b in combinations(sorted(reached, key=_key), 2):
                edges.add((a, b, "<->"))
        # Existing bidirected edges, extended through hidden descendants on both sides.
        for e in self._edges:
            if e.type != "<->":
                continue
            left = {e.u} if e.u not in hid else hidden_children_closure(e.u)
            right = {e.v} if e.v not in hid else hidden_children_closure(e.v)
            for a in left:
                for b in right:
                    if a != b:
                        edges.add((a, b, "<->"))
        return ADMG(obs, edges)

    def to_cpdag(self) -> PDAG:
        """The CPDAG (Markov equivalence class) of a DAG."""
        if self.kind != "dag":
            raise GraphError("to_cpdag needs a DAG")
        skeleton = {frozenset((e.u, e.v)) for e in self._edges}
        directed: set[tuple[Hashable, Hashable]] = set()
        # v-structures a -> c <- b with a, b not adjacent
        for c in self._nodes:
            for a, b in combinations(sorted(self.parents(c), key=_key), 2):
                if frozenset((a, b)) not in skeleton:
                    directed.add((a, c))
                    directed.add((b, c))
        undirected = {p for p in skeleton if not any((u, v) in directed for u, v in _pairs(p))}
        return PDAG(self._nodes, _pdag_edges(directed, undirected)).apply_meek_rules()

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict:
        """JSON-safe description (node names are converted with ``str``)."""
        return {
            "kind": self.kind,
            "nodes": [str(n) for n in self._nodes],
            "edges": [[str(e.u), e.type, str(e.v)] for e in sorted(self._edges)],
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> Graph:
        return cls(d["nodes"], [(u, v, t) for u, t, v in d["edges"]])

    @classmethod
    def from_parents(cls, parents: Mapping[Hashable, Iterable[Hashable]]) -> Graph:
        """From ``{node: [its parents]}`` (directed edges only)."""
        nodes = list(parents)
        for ps in parents.values():
            nodes.extend(ps)
        return cls(nodes, [(p, c) for c, ps in parents.items() for p in ps])

    @classmethod
    def from_adjacency(cls, matrix, nodes: Iterable[Hashable] | None = None) -> Graph:
        """From a matrix with ``matrix[i, j] != 0`` meaning ``i -> j``."""
        a = np.asarray(matrix)
        names = list(nodes) if nodes is not None else [f"x{i}" for i in range(a.shape[0])]
        if a.shape != (len(names), len(names)):
            raise GraphError("adjacency matrix must be square and match the node names")
        edges = []
        for i, j in zip(*np.nonzero(a), strict=True):
            if a[j, i] != 0 and i < j:
                edges.append((names[i], names[j], "--"))
            elif a[j, i] == 0:
                edges.append((names[i], names[j]))
        return cls(names, edges)

    def adjacency_matrix(self) -> np.ndarray:
        """``A[i, j] = 1`` for ``i -> j``; undirected edges are set both ways.

        Raises for bidirected or circle edges, which a 0/1 matrix cannot hold.
        """
        if self.edge_types - {"->", "--"}:
            raise GraphError("adjacency_matrix holds directed and undirected edges only")
        idx = {n: i for i, n in enumerate(self._nodes)}
        a = np.zeros((len(self._nodes),) * 2, dtype=int)
        for e in self._edges:
            i, j = idx[e.u], idx[e.v]
            if e.type == "->":
                a[i, j] = 1
            else:
                a[i, j] = a[j, i] = 1
        return a

    def to_networkx(self):
        """A ``networkx.MultiDiGraph`` (needs the ``viz`` extra)."""
        try:
            import networkx as nx
        except ImportError as err:  # pragma: no cover
            raise ImportError("to_networkx needs networkx: pip install 'causal-finder[viz]'") from err
        g = nx.MultiDiGraph()
        g.add_nodes_from(self._nodes)
        for e in self._edges:
            g.add_edge(e.u, e.v, type=e.type)
        return g


def _pairs(p: frozenset) -> list[tuple]:
    a, b = sorted(p, key=_key)
    return [(a, b), (b, a)]


def _pdag_edges(directed: set[tuple], undirected: set[frozenset]) -> list[tuple]:
    out: list[tuple] = [(u, v, "->") for u, v in directed]
    for p in undirected:
        a, b = sorted(p, key=_key)
        out.append((a, b, "--"))
    return out


def _as_set(x: Hashable | Iterable[Hashable]) -> set[Hashable]:
    if isinstance(x, str | int | tuple) or not isinstance(x, Iterable):
        return {x}
    return set(x)


# ---------------------------------------------------------------------- views
class DAG(Graph):
    """A directed acyclic graph. Raises :class:`GraphError` otherwise."""

    __slots__ = ()

    def __init__(self, nodes: Iterable[Hashable] = (), edges: Iterable = ()) -> None:
        super().__init__(nodes, edges)
        if self.edge_types - {"->"}:
            raise GraphError(f"a DAG has directed edges only, found {sorted(self.edge_types - {'->'})}")
        if not self.is_acyclic():
            raise GraphError("a DAG cannot have a directed cycle")


class PDAG(Graph):
    """A partially directed acyclic graph, such as a CPDAG."""

    __slots__ = ()

    def __init__(self, nodes: Iterable[Hashable] = (), edges: Iterable = ()) -> None:
        super().__init__(nodes, edges)
        if self.edge_types - {"->", "--"}:
            raise GraphError("a PDAG has directed and undirected edges only")
        if not self.is_acyclic():
            raise GraphError("a PDAG cannot have a directed cycle")

    def undirected_edges(self) -> list[tuple[Hashable, Hashable]]:
        return sorted((e.u, e.v) for e in self.edges if e.type == "--")

    def apply_meek_rules(self) -> PDAG:
        """Orient every edge that Meek's rules 1 to 4 compel.

        Rule 4 only fires when background knowledge has oriented edges that
        no collider explains; on a pattern built from colliders alone, rules
        1 to 3 are enough.
        """
        directed, undirected = _meek(
            self.nodes,
            {(e.u, e.v) for e in self.edges if e.type == "->"},
            {frozenset((e.u, e.v)) for e in self.edges if e.type == "--"},
        )
        return PDAG(self.nodes, _pdag_edges(directed, undirected))

    def consistent_extension(self) -> DAG | None:
        """A DAG that keeps every arrow, orients every undirected edge and adds no new collider.

        Uses the Dor and Tarsi (1992) algorithm. Returns ``None`` when no such
        DAG exists (the PDAG is not extendable).
        """
        directed = {(e.u, e.v) for e in self.edges if e.type == "->"}
        undirected = {frozenset((e.u, e.v)) for e in self.edges if e.type == "--"}
        parents = consistent_extension(self.nodes, directed, undirected)
        if parents is None:
            return None
        return DAG(self.nodes, [(p, c) for c, ps in parents.items() for p in ps])


def _meek(
    nodes: Iterable[Hashable], directed: set[tuple], undirected: set[frozenset]
) -> tuple[set[tuple], set[frozenset]]:
    """Apply Meek's rules 1 to 4 to sets of directed pairs and undirected pairs (copied, not changed)."""
    directed, undirected = set(directed), set(undirected)
    adj: dict[Hashable, set] = {n: set() for n in nodes}
    for a, b in directed:
        adj[a].add(b)
        adj[b].add(a)
    for p in undirected:
        a, b = tuple(p)
        adj[a].add(b)
        adj[b].add(a)

    def compelled(a: Hashable, b: Hashable) -> bool:
        others = adj[a] - {b}
        # R1: c -> a -- b, c and b not adjacent
        if any((c, a) in directed and c not in adj[b] for c in others):
            return True
        # R2: a -> c -> b
        if any((a, c) in directed and (c, b) in directed for c in others & adj[b]):
            return True
        # R3: a -- c1 -> b, a -- c2 -> b, c1 and c2 not adjacent
        mids = [c for c in others & adj[b] if frozenset((a, c)) in undirected and (c, b) in directed]
        if any(c2 not in adj[c1] for c1, c2 in combinations(mids, 2)):
            return True
        # R4: d -> c -> b, a adjacent to c and d, d and b not adjacent
        return any(
            (c, b) in directed and (d, c) in directed and d != b and d not in adj[b]
            for c in others & adj[b]
            for d in others - {c}
        )

    def reaches(start: Hashable, goal: Hashable) -> bool:
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if (u, w) in directed and w not in seen:
                    if w == goal:
                        return True
                    seen.add(w)
                    stack.append(w)
        return False

    changed = True
    while changed:
        changed = False
        for p in sorted(undirected, key=lambda q: sorted(map(_key, q))):
            a, b = sorted(p, key=_key)
            for x, y in ((a, b), (b, a)):
                # The rules never close a cycle on a valid pattern; on one built from conflicting sample
                # evidence they could, and such an orientation is skipped.
                if compelled(x, y) and not reaches(y, x):
                    undirected.discard(p)
                    directed.add((x, y))
                    changed = True
                    break
    return directed, undirected


def consistent_extension(
    nodes: Iterable[Hashable], directed: set[tuple], undirected: set[frozenset]
) -> dict[Hashable, set] | None:
    """Dor and Tarsi (1992): parents of each node in a consistent DAG extension, or ``None``.

    Repeatedly removes a node ``x`` that has no outgoing arrow among the
    remaining nodes and whose undirected neighbours are adjacent to all of
    ``x``'s other remaining neighbours, orienting its undirected edges into it.
    """
    nodes = list(nodes)
    adj: dict[Hashable, set] = {n: set() for n in nodes}
    children: dict[Hashable, set] = {n: set() for n in nodes}
    und: dict[Hashable, set] = {n: set() for n in nodes}
    result: dict[Hashable, set] = {n: set() for n in nodes}
    for a, b in directed:
        adj[a].add(b)
        adj[b].add(a)
        children[a].add(b)
        result[b].add(a)
    for p in undirected:
        a, b = tuple(p)
        adj[a].add(b)
        adj[b].add(a)
        und[a].add(b)
        und[b].add(a)
    remaining = set(nodes)
    while remaining:
        chosen = None
        for x in nodes:
            if x not in remaining or children[x] & remaining:
                continue
            around = adj[x] & remaining
            if all((around - {y}) <= adj[y] for y in und[x] & remaining):
                chosen = x
                break
        if chosen is None:
            return None
        result[chosen] |= und[chosen] & remaining
        remaining.discard(chosen)
    return result


class ADMG(Graph):
    """An acyclic directed mixed graph: directed and bidirected edges, no directed cycle."""

    __slots__ = ()

    def __init__(self, nodes: Iterable[Hashable] = (), edges: Iterable = ()) -> None:
        super().__init__(nodes, edges)
        if self.edge_types - {"->", "<->"}:
            raise GraphError("an ADMG has directed and bidirected edges only")
        if not self.is_acyclic():
            raise GraphError("an ADMG cannot have a directed cycle")

    def district(self, node: Hashable) -> set[Hashable]:
        """Nodes joined to ``node`` by bidirected paths (its c-component)."""
        return self._reach([node], self.spouses) | {node}


# ---------------------------------------------------------------------- time
@dataclass(frozen=True)
class LaggedEdge:
    source: str
    target: str
    lag: int

    def __post_init__(self) -> None:
        if self.lag < 0:
            raise GraphError("lags are 0 or more")
        if self.lag == 0 and self.source == self.target:
            raise GraphError(f"{self.source} cannot cause itself at lag 0")


class TimeGraph:
    """A lagged causal structure: ``source`` at time ``t - lag`` causes ``target`` at ``t``.

    Lag-0 edges must form a DAG; lagged edges may form cycles over variables,
    which is what keeps the unrolled graph acyclic.
    """

    def __init__(self, variables: Iterable[str], edges: Iterable[tuple[str, str, int] | LaggedEdge]) -> None:
        self.variables: tuple[str, ...] = tuple(dict.fromkeys(variables))
        es = [e if isinstance(e, LaggedEdge) else LaggedEdge(*e) for e in edges]
        for e in es:
            for v in (e.source, e.target):
                if v not in self.variables:
                    raise GraphError(f"unknown variable {v!r} in lagged edge")
        self.edges: frozenset[LaggedEdge] = frozenset(es)
        contemporaneous = Graph(self.variables, [(e.source, e.target) for e in es if e.lag == 0])
        if not contemporaneous.is_acyclic():
            raise GraphError("lag-0 edges form a cycle; break it with a lag")
        self._order = contemporaneous.topological_order()

    @property
    def max_lag(self) -> int:
        return max((e.lag for e in self.edges), default=0)

    def parents(self, variable: str) -> list[tuple[str, int]]:
        return sorted((e.source, e.lag) for e in self.edges if e.target == variable)

    def contemporaneous_order(self) -> list[str]:
        return list(self._order)

    def summary_graph(self) -> Graph:
        """Variable-level graph with an edge where any lag connects them (may be cyclic)."""
        return Graph(self.variables, {(e.source, e.target) for e in self.edges if e.source != e.target})

    def unroll(self, n_steps: int) -> DAG:
        """The DAG over nodes ``"x[t]"`` for ``t = 0 .. n_steps - 1``."""
        edges = []
        for t in range(n_steps):
            for e in self.edges:
                if t - e.lag >= 0:
                    edges.append((f"{e.source}[{t - e.lag}]", f"{e.target}[{t}]"))
        nodes = [f"{v}[{t}]" for t in range(n_steps) for v in self._order]
        return DAG(nodes, edges)

    def to_dict(self) -> dict:
        return {
            "kind": "time",
            "variables": [str(v) for v in self.variables],
            "edges": [[str(e.source), str(e.target), e.lag] for e in sorted(self.edges, key=str)],
        }

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, TimeGraph) and set(self.variables) == set(other.variables) and self.edges == other.edges
        )

    def __hash__(self) -> int:
        return hash((frozenset(self.variables), self.edges))

    def __repr__(self) -> str:
        es = ", ".join(f"{e.source} -({e.lag})-> {e.target}" for e in sorted(self.edges, key=str))
        return f"TimeGraph({list(self.variables)!r}, [{es}])"
