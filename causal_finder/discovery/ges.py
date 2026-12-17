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
# Derived from PyCausalSim (causalsim/discovery/__init__.py, CausalDiscovery._ges_search
# and _hybrid_algorithm). Modified for causal-finder: pluggable and mixed-type
# scores, required and forbidden edges, candidate moves ranked by gain before
# the equivalence class is rebuilt, diagnostics,
# and the fit/estimate interface.
"""Greedy equivalence search (Chickering, 2002) and a GES/PC hybrid.

GES moves between Markov equivalence classes. The forward phase inserts, one
at a time, the edge that most improves the score; the backward phase deletes
edges while that improves it. With a score-equivalent, consistent score and
enough data it returns the true class (Chickering, 2002).

Background knowledge shapes the search: a move is kept only if the class it
leads to has a member that respects the knowledge, which is then applied
before the next move.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from itertools import combinations

from ..core.base import Discoverer
from ..core.data import CausalData
from ..core.graph import Graph
from ..core.query import Query, Structure
from ..core.result import Assumption, Check, Diagnostics, GraphResult
from ._common import Knowledge, base_assumptions, graph_result, knowledge_of, prepare
from ._pdag import MutablePDAG, cpdag_from_parents
from .ci_tests import make_ci_test
from .pc import pc_skeleton
from .scores import Score, make_score


def _semi_directed_path(g: MutablePDAG, start: int, goal: int, blocked: set[int]) -> bool:
    """A path from ``start`` to ``goal`` that never goes against an arrow and avoids ``blocked``."""
    seen, stack = {start}, [start]
    while stack:
        node = stack.pop()
        for nxt in g.adj[node]:
            if (nxt, node) in g.arrows or nxt in blocked or nxt in seen:
                continue
            if nxt == goal:
                return True
            seen.add(nxt)
            stack.append(nxt)
    return False


def _rebuild(cand: MutablePDAG, knowledge: Knowledge, names: list) -> MutablePDAG | None:
    """The equivalence class of a consistent extension of ``cand``, with knowledge applied, or None."""
    if knowledge:
        cand.apply_knowledge(knowledge, names)
    dag = cand.consistent_extension()
    if dag is None:
        return None
    new = cpdag_from_parents(cand.d, dag)
    if knowledge:
        if any(knowledge.is_forbidden(names[a], names[b]) for a, b in new.arrows):
            return None
        new.apply_knowledge(knowledge, names)
        new.apply_meek_rules()
        if new.consistent_extension() is None:
            return None
    return new


def ges_search(
    score: Score, names: list, knowledge: Knowledge, max_parents: int | None = None
) -> tuple[MutablePDAG, dict]:
    d = len(names)
    g = MutablePDAG(d)
    required = [(names.index(a), names.index(b)) for a, b in knowledge.required]
    for a, b in required:
        g.add_edge(a, b)
        g.arrows.add((a, b))
    if required:
        g = _rebuild(g, knowledge, names) or g
    local = score.local
    stats = {"inserts": 0, "deletes": 0, "rejected_by_knowledge": 0}

    def forbidden(x: int, y: int) -> bool:
        return bool(knowledge) and knowledge.is_forbidden(names[x], names[y])

    # forward phase
    while True:
        moves = []
        for x in range(d):
            for y in range(d):
                if x == y or g.adjacent(x, y) or forbidden(x, y):
                    continue
                nb_y = g.neighbours(y)
                na = {u for u in nb_y if g.adjacent(u, x)}
                free = sorted(nb_y - na - {x})
                pa_y = g.parents(y)
                for size in range(len(free) + 1):
                    for T in combinations(free, size):
                        base = na | set(T)
                        if max_parents is not None and len(base | pa_y) + 1 > max_parents:
                            continue
                        gain = local(y, base | pa_y | {x}) - local(y, base | pa_y)
                        if gain <= 1e-9:
                            continue
                        moves.append((gain, x, y, T, base))
        moves.sort(key=lambda m: (-m[0], m[1], m[2], m[3]))
        applied = False
        for _gain, x, y, T, base in moves:
            if not g.is_clique(base) or _semi_directed_path(g, y, x, base):
                continue
            cand = g.copy()
            cand.add_edge(x, y)
            cand.arrows.add((x, y))
            for t in T:
                cand.arrows.add((t, y))
            new = _rebuild(cand, knowledge, names)
            if new is None:
                stats["rejected_by_knowledge"] += 1
                continue
            g, applied = new, True
            stats["inserts"] += 1
            break
        if not applied:
            break

    # backward phase
    keep = {frozenset(e) for e in required}
    while True:
        moves = []
        for x in range(d):
            for y in range(d):
                if x == y or not g.adjacent(x, y) or g.directed(y, x) or frozenset((x, y)) in keep:
                    continue
                na = {u for u in g.neighbours(y) if g.adjacent(u, x)}
                pa_y = g.parents(y) - {x}
                for size in range(len(na) + 1):
                    for H in combinations(sorted(na), size):
                        rest = na - set(H)
                        gain = local(y, rest | pa_y) - local(y, rest | pa_y | {x})
                        if gain <= 1e-9:
                            continue
                        moves.append((gain, x, y, H, rest))
        moves.sort(key=lambda m: (-m[0], m[1], m[2], m[3]))
        applied = False
        for _gain, x, y, H, rest in moves:
            if not g.is_clique(rest):
                continue
            cand = g.copy()
            cand.remove_edge(x, y)
            for h in H:
                if cand.undirected(y, h):
                    cand.arrows.add((y, h))
                if cand.undirected(x, h):
                    cand.arrows.add((x, h))
            new = _rebuild(cand, knowledge, names)
            if new is None:
                stats["rejected_by_knowledge"] += 1
                continue
            g, applied = new, True
            stats["deletes"] += 1
            break
        if not applied:
            break
    return g, stats


class _ScoreBased(Discoverer):
    def _check_query(self, query: Query) -> None:
        if not isinstance(query, Structure):
            raise TypeError(f"{type(self).__name__} answers Structure queries, not {type(query).__name__}")

    def _result(self, query: Query, diag: Diagnostics, extra) -> GraphResult:
        if not self.score_equivalent_:
            diag.add(
                Check(
                    "score_equivalence",
                    "warn",
                    message=f"the {self.score_} score is not score equivalent "
                    "(mixed data), so orientations are heuristic",
                ),
                warn=False,
            )
        diag.add(
            Check(
                "moves",
                "pass",
                value=dict(self.search_stats_),
                message=f"{self.search_stats_['inserts']} insertions, {self.search_stats_['deletes']} deletions",
            ),
            warn=False,
        )
        extra = [Assumption("the score's model family suits the data", testable=True), *extra]
        if self._knowledge:
            extra.append(self._knowledge.assumption())
        return graph_result(self, query, self.graph_, "cpdag", diag, base_assumptions(*extra))


class GES(_ScoreBased):
    """Greedy equivalence search.

    Parameters
    ----------
    score : {"auto", "bic", "bdeu", "mixed_bic"} or callable
        ``"auto"``: linear Gaussian BIC for numeric data, BDeu for categorical
        data, the regression BIC otherwise.
    penalty : float
        Multiplier on the BIC penalty (1 is standard BIC; larger is sparser).
        Ignored by BDeu.
    max_parents : int, optional
        Cap on the number of parents of any variable.
    variables, tiers, required, forbidden : as for :class:`PC`.

    Notes
    -----
    Returns a CPDAG. The search is exhaustive over the GES operators, so its
    cost grows quickly with the number of neighbours; use ``max_parents`` on
    dense or wide data.
    """

    def __init__(
        self,
        score: str = "auto",
        penalty: float = 1.0,
        max_parents: int | None = None,
        variables: Iterable[Hashable] | None = None,
        tiers: dict | None = None,
        required: Iterable | None = None,
        forbidden: Iterable | None = None,
    ) -> None:
        self.score = score
        self.penalty = penalty
        self.max_parents = max_parents
        self.variables = variables
        self.tiers = tiers
        self.required = required
        self.forbidden = forbidden

    def _make_score(self, prep) -> Score:
        if isinstance(self.score, str) and self.score in ("auto", "bic", "mixed_bic"):
            sc = make_score(self.score, prep)
            if hasattr(sc, "penalty"):
                sc.penalty = self.penalty
            return sc
        return make_score(self.score, prep)

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        prep = prepare(data, self.variables)
        knowledge = knowledge_of(self)
        knowledge.validate(prep.names)
        sc = self._make_score(prep)
        g, stats = ges_search(sc, prep.names, knowledge, self.max_parents)
        self.names_ = prep.names
        self.score_ = sc.name
        self.score_equivalent_ = sc.score_equivalent
        self.search_stats_ = stats
        self.graph_ = g.to_pdag(prep.names)
        self._knowledge = knowledge

    def _estimate(self, query: Query) -> GraphResult:
        self._check_query(query)
        return self._result(query, Diagnostics(), [Assumption("faithfulness", testable=False)])


class Hybrid(GES):
    """GES, then removal of every edge that PC's independence tests separate.

    An edge is kept only if both approaches support it, which makes the
    hybrid stricter about adding edges than either alone. The equivalence
    class of what remains is returned. Parameters are those of :class:`GES`
    plus ``alpha``, ``ci_test`` and ``max_cond_size`` of :class:`PC`.
    """

    def __init__(
        self,
        score: str = "auto",
        penalty: float = 1.0,
        max_parents: int | None = None,
        alpha: float = 0.05,
        ci_test: str = "auto",
        max_cond_size: int | None = None,
        variables: Iterable[Hashable] | None = None,
        tiers: dict | None = None,
        required: Iterable | None = None,
        forbidden: Iterable | None = None,
    ) -> None:
        super().__init__(score, penalty, max_parents, variables, tiers, required, forbidden)
        self.alpha = alpha
        self.ci_test = ci_test
        self.max_cond_size = max_cond_size

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        prep = prepare(data, self.variables)
        knowledge = knowledge_of(self)
        knowledge.validate(prep.names)
        sc = self._make_score(prep)
        g, stats = ges_search(sc, prep.names, knowledge, self.max_parents)
        test = make_ci_test(self.ci_test, prep)
        skeleton, _, _ = pc_skeleton(test, len(prep.names), self.alpha, self.max_cond_size, prep.names, knowledge)
        dag = g.consistent_extension() or {v: set() for v in range(g.d)}
        dag = {c: {p for p in ps if skeleton.adjacent(p, c)} for c, ps in dag.items()}
        removed = sum(len(ps) for ps in (g.consistent_extension() or {}).values()) - sum(len(ps) for ps in dag.values())
        new = cpdag_from_parents(g.d, dag)
        if knowledge:
            new.apply_knowledge(knowledge, prep.names)
            new.apply_meek_rules()
        self.names_ = prep.names
        self.score_ = sc.name
        self.score_equivalent_ = sc.score_equivalent
        self.search_stats_ = {**stats, "removed_by_pc": removed, "ci_tests": test.n_tests}
        self.graph_ = new.to_pdag(prep.names)
        self._knowledge = knowledge

    def _estimate(self, query: Query) -> GraphResult:
        self._check_query(query)
        return self._result(query, Diagnostics(), [Assumption("faithfulness", testable=False)])
