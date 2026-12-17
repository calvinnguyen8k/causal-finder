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
# Derived from PyCausalSim (causalsim/discovery/__init__.py, class _PDAG and
# _cpdag_from_dag). Modified for causal-finder: integer nodes, general
# background knowledge (tiers, required and forbidden edges) instead of tiers
# only, Meek rules shared with core.graph, conversion to the core PDAG type.
"""A small mutable partially directed graph used inside PC and GES."""

from __future__ import annotations

from itertools import combinations

from ..core.graph import PDAG, _meek, consistent_extension
from ._common import Knowledge


class MutablePDAG:
    """Nodes ``0 .. d-1``. ``adj[a]``: neighbours; ``arrows``: pairs ``(a, b)`` known to point ``a -> b``."""

    __slots__ = ("d", "adj", "arrows")

    def __init__(self, d: int) -> None:
        self.d = d
        self.adj: list[set[int]] = [set() for _ in range(d)]
        self.arrows: set[tuple[int, int]] = set()

    def copy(self) -> MutablePDAG:
        c = MutablePDAG(self.d)
        c.adj = [set(s) for s in self.adj]
        c.arrows = set(self.arrows)
        return c

    def add_edge(self, a: int, b: int) -> None:
        self.adj[a].add(b)
        self.adj[b].add(a)

    def remove_edge(self, a: int, b: int) -> None:
        self.adj[a].discard(b)
        self.adj[b].discard(a)
        self.arrows.discard((a, b))
        self.arrows.discard((b, a))

    def adjacent(self, a: int, b: int) -> bool:
        return b in self.adj[a]

    def directed(self, a: int, b: int) -> bool:
        return (a, b) in self.arrows

    def undirected(self, a: int, b: int) -> bool:
        return b in self.adj[a] and (a, b) not in self.arrows and (b, a) not in self.arrows

    def orient(self, a: int, b: int) -> bool:
        """Orient ``a - b`` as ``a -> b`` if it is still undirected."""
        if self.undirected(a, b):
            self.arrows.add((a, b))
            return True
        return False

    def parents(self, y: int) -> set[int]:
        return {a for a in self.adj[y] if (a, y) in self.arrows}

    def neighbours(self, y: int) -> set[int]:
        """Undirected neighbours."""
        return {u for u in self.adj[y] if self.undirected(y, u)}

    def n_edges(self) -> int:
        return sum(len(s) for s in self.adj) // 2

    def _undirected_pairs(self) -> set[frozenset]:
        return {frozenset((a, b)) for a in range(self.d) for b in self.adj[a] if a < b and self.undirected(a, b)}

    def apply_meek_rules(self) -> None:
        directed, _ = _meek(range(self.d), set(self.arrows), self._undirected_pairs())
        self.arrows = directed

    def apply_knowledge(self, knowledge: Knowledge, names: list) -> None:
        """Orient every adjacency whose direction the knowledge fixes, overriding the data."""
        if not knowledge:
            return
        for a in range(self.d):
            for b in self.adj[a]:
                if a < b:
                    fixed = knowledge.direction(names[a], names[b])
                    if fixed is not None:
                        u, v = (a, b) if fixed == (names[a], names[b]) else (b, a)
                        self.arrows.discard((v, u))
                        self.arrows.add((u, v))

    def consistent_extension(self) -> dict[int, set[int]] | None:
        return consistent_extension(range(self.d), self.arrows, self._undirected_pairs())

    def is_clique(self, nodes) -> bool:
        return all(b in self.adj[a] for a, b in combinations(nodes, 2))

    def to_pdag(self, names: list) -> PDAG:
        edges = []
        for a in range(self.d):
            for b in self.adj[a]:
                if (a, b) in self.arrows:
                    edges.append((names[a], names[b], "->"))
                elif a < b and (b, a) not in self.arrows:
                    edges.append((names[a], names[b], "--"))
        return PDAG(names, edges)

    @classmethod
    def from_parents(cls, d: int, parents: dict[int, set[int]]) -> MutablePDAG:
        g = cls(d)
        for c, ps in parents.items():
            for p in ps:
                g.add_edge(p, c)
                g.arrows.add((p, c))
        return g


def cpdag_from_parents(d: int, parents: dict[int, set[int]]) -> MutablePDAG:
    """The equivalence class of a DAG: its skeleton, its colliders, and what those force."""
    g = MutablePDAG(d)
    for child, ps in parents.items():
        for p in ps:
            g.add_edge(p, child)
    for child, ps in parents.items():
        for p, q in combinations(sorted(ps), 2):
            if not g.adjacent(p, q):
                g.arrows.add((p, child))
                g.arrows.add((q, child))
    g.apply_meek_rules()
    return g
