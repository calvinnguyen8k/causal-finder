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
# Derived from PyCausalSim (causalsim/discovery/__init__.py, CausalDiscovery._skeleton
# and _pc_algorithm). Modified for causal-finder: pluggable and mixed-type CI
# tests, required and forbidden edges, conservative and majority collider
# rules, diagnostics, and the fit/estimate interface.
"""The PC algorithm (Spirtes, Glymour and Scheines, 2000), in its order-independent PC-stable form.

1. Start from the complete graph and remove the edge ``x - y`` whenever ``x``
   and ``y`` are independent given some subset of ``x``'s neighbours. The
   neighbour sets are frozen for each subset size (Colombo and Maathuis,
   2014), so the skeleton does not depend on the column order.
2. For each unshielded triple ``x - y - z``, decide whether ``y`` is a
   collider. ``"majority"`` (Colombo and Maathuis, 2014, the default) and
   ``"conservative"`` (Ramsey, Zhang and Spirtes, 2006) look at every
   separating set among the neighbours, and leave ambiguous triples
   unoriented; ``collider_rule="standard"`` uses the one set that separated
   ``x`` and ``z``.
3. Orient what follows (Meek's rules 1 to 4).

Two colliders that disagree about an edge are both dropped: conflicting
evidence is treated as no evidence. That is causalsim's rule and is more
conservative than causal-learn's default, which keeps the first collider found.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from itertools import combinations
from typing import Literal

from ..core.base import Discoverer
from ..core.data import CausalData
from ..core.graph import Graph
from ..core.query import Query, Structure
from ..core.result import Assumption, Check, Diagnostics, GraphResult
from ._common import Knowledge, base_assumptions, graph_result, knowledge_of, prepare
from ._pdag import MutablePDAG
from .ci_tests import CITest, make_ci_test


def pc_skeleton(
    test: CITest,
    d: int,
    alpha: float,
    max_cond_size: int | None,
    names: list,
    knowledge: Knowledge,
) -> tuple[MutablePDAG, dict[frozenset, tuple[int, ...]], set[frozenset]]:
    """PC-stable skeleton search.

    Returns the undirected graph, the separating set of every pair removed by
    a test, and the pairs removed by background knowledge (which have no
    separating set, so no collider is read from them).
    """
    g = MutablePDAG(d)
    for a, b in combinations(range(d), 2):
        g.add_edge(a, b)
    banned: set[frozenset] = set()
    keep: set[frozenset] = set()
    for a, b in combinations(range(d), 2):
        if knowledge.adjacency_banned(names[a], names[b]):
            g.remove_edge(a, b)
            banned.add(frozenset((a, b)))
        elif knowledge.adjacency_required(names[a], names[b]):
            keep.add(frozenset((a, b)))
    sepset: dict[frozenset, tuple[int, ...]] = {}
    limit = d - 2 if max_cond_size is None else max_cond_size
    depth = 0
    while depth <= limit:
        frozen = [set(s) for s in g.adj]
        if all(len(frozen[v]) - 1 < depth for v in range(d)):
            break
        removals: dict[frozenset, tuple[int, ...]] = {}
        for x in range(d):
            for y in sorted(frozen[x]):
                pair = frozenset((x, y))
                if pair in keep or pair in removals:
                    continue
                others = sorted(frozen[x] - {y})
                if len(others) < depth:
                    continue
                for cond in combinations(others, depth):
                    if test.pvalue(x, y, cond) > alpha:
                        removals[pair] = cond
                        break
        for pair, cond in removals.items():
            a, b = tuple(pair)
            g.remove_edge(a, b)
            sepset[pair] = cond
        depth += 1
    return g, sepset, banned


def _all_sepsets(test: CITest, g: MutablePDAG, x: int, z: int, alpha: float, max_cond_size: int | None) -> list:
    """Every subset of the neighbours of ``x`` or of ``z`` that separates them."""
    found = []
    for base in (g.adj[x] - {z}, g.adj[z] - {x}):
        base = sorted(base)
        top = len(base) if max_cond_size is None else min(len(base), max_cond_size)
        for k in range(top + 1):
            for cond in combinations(base, k):
                if test.pvalue(x, z, cond) > alpha:
                    found.append(set(cond))
    return found


def orient_colliders(
    g: MutablePDAG,
    sepset: dict,
    banned: set,
    rule: str,
    test: CITest,
    alpha: float,
    max_cond_size: int | None,
    knowledge: Knowledge,
    names: list,
) -> tuple[int, int, int]:
    """Orient unshielded colliders in place. Returns (colliders, ambiguous triples, conflicts dropped)."""
    proposals: set[tuple[int, int]] = set()
    n_coll = n_amb = 0
    for y in range(g.d):
        for x, z in combinations(sorted(g.adj[y]), 2):
            if g.adjacent(x, z):
                continue
            pair = frozenset((x, z))
            if pair in banned:
                n_amb += 1
                continue
            if rule == "standard":
                is_collider = y not in sepset.get(pair, ())
            else:
                sets = _all_sepsets(test, g, x, z, alpha, max_cond_size)
                share = sum(y in s for s in sets) / len(sets) if sets else 0.0
                if rule == "conservative":
                    if 0 < share < 1:
                        n_amb += 1
                        continue
                    is_collider = share == 0
                else:  # majority
                    if share == 0.5:
                        n_amb += 1
                        continue
                    is_collider = share < 0.5
            if is_collider:
                n_coll += 1
                proposals.add((x, y))
                proposals.add((z, y))
    conflicts = 0
    for a, b in sorted(proposals):
        if (b, a) in proposals:
            conflicts += 1
            continue
        if knowledge and knowledge.is_forbidden(names[a], names[b]):
            continue
        if g.undirected(a, b) and _reaches(g, b, a):
            conflicts += 2  # would close a directed cycle: inconsistent evidence, leave undirected
            continue
        g.orient(a, b)
    return n_coll, n_amb, conflicts // 2


def _reaches(g: MutablePDAG, start: int, goal: int) -> bool:
    seen, stack = {start}, [start]
    while stack:
        u = stack.pop()
        for w in g.adj[u]:
            if (u, w) in g.arrows and w not in seen:
                if w == goal:
                    return True
                seen.add(w)
                stack.append(w)
    return False


class PC(Discoverer):
    """PC-stable causal discovery.

    Parameters
    ----------
    alpha : float
        Significance level of the independence tests.
    ci_test : {"auto", "fisherz", "gsq", "mixed"} or callable
        ``"auto"`` uses Fisher-z for numeric data, G-squared for categorical
        data and the mixed regression test otherwise.
    max_cond_size : int, optional
        Largest conditioning set tried. ``None`` means no limit.
    collider_rule : {"majority", "conservative", "standard"}
        How an unshielded triple ``x - y - z`` becomes a collider. The default
        ``"majority"`` reads it from every separating set of ``x`` and ``z``
        among their neighbours; ``"standard"`` trusts the one set that removed
        the edge, so a single misleading test can flip an orientation.
        ``benchmarks/results/pc_collider_rules.md`` compares them. The default
        was ``"standard"`` up to 0.2.0.
    variables : list, optional
        Columns to use; default all except ``unit`` and ``time``.
    tiers, required, forbidden : background knowledge, see :class:`Knowledge`.

    Notes
    -----
    Returns a CPDAG (``represents="cpdag"``): an undirected edge is one whose
    direction the data cannot determine.

    Assumptions: causal sufficiency, faithfulness, acyclicity, and a CI test
    that suits the data (Fisher-z: linear Gaussian relations).
    """

    def __init__(
        self,
        alpha: float = 0.05,
        ci_test: str = "auto",
        max_cond_size: int | None = None,
        collider_rule: Literal["standard", "conservative", "majority"] = "majority",
        variables: Iterable[Hashable] | None = None,
        tiers: dict | None = None,
        required: Iterable | None = None,
        forbidden: Iterable | None = None,
    ) -> None:
        self.alpha = alpha
        self.ci_test = ci_test
        self.max_cond_size = max_cond_size
        self.collider_rule = collider_rule
        self.variables = variables
        self.tiers = tiers
        self.required = required
        self.forbidden = forbidden

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha is between 0 and 1")
        if self.collider_rule not in ("standard", "conservative", "majority"):
            raise ValueError("collider_rule is 'standard', 'conservative' or 'majority'")
        prep = prepare(data, self.variables)
        knowledge = knowledge_of(self)
        knowledge.validate(prep.names)
        test = make_ci_test(self.ci_test, prep)
        d = len(prep.names)
        g, sepset, banned = pc_skeleton(test, d, self.alpha, self.max_cond_size, prep.names, knowledge)
        g.apply_knowledge(knowledge, prep.names)
        n_coll, n_amb, conflicts = orient_colliders(
            g, sepset, banned, self.collider_rule, test, self.alpha, self.max_cond_size, knowledge, prep.names
        )
        g.apply_meek_rules()
        self.names_ = prep.names
        self.ci_test_ = test.name
        self.sepsets_ = {frozenset(prep.names[i] for i in p): {prep.names[i] for i in s} for p, s in sepset.items()}
        self.graph_ = g.to_pdag(prep.names)
        self.n_tests_ = test.n_tests
        self._stats = {"colliders": n_coll, "ambiguous": n_amb, "conflicts": conflicts}
        self._knowledge = knowledge

    def _estimate(self, query: Query) -> GraphResult:
        if not isinstance(query, Structure):
            raise TypeError(f"{type(self).__name__} answers Structure queries, not {type(query).__name__}")
        diag = Diagnostics()
        diag.add(
            Check("ci_tests", "pass", value=self.n_tests_, message=f"{self.n_tests_} {self.ci_test_} tests"), warn=False
        )
        c = self._stats["conflicts"]
        diag.add(
            Check(
                "collider_conflicts",
                "warn" if c else "pass",
                value=c,
                threshold=0,
                message=f"{c} edges had colliders proposed in both directions and were left undirected"
                if c
                else "no conflicting colliders",
            ),
            warn=False,
        )
        diag.add(
            Check(
                "ambiguous_triples",
                "pass",
                value=self._stats["ambiguous"],
                message="unshielded triples left unoriented by the collider rule or by knowledge",
            ),
            warn=False,
        )
        extra = [
            Assumption("faithfulness", testable=False, status="near-violations show up as collider conflicts"),
            Assumption(f"the {self.ci_test_} test suits the data", testable=True),
        ]
        if self._knowledge:
            extra.append(self._knowledge.assumption())
        return graph_result(self, query, self.graph_, "cpdag", diag, base_assumptions(*extra))
