# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Structural causal models with stored noise.

An :class:`SCM` is a set of mechanisms, one per node; its graph is read off
the mechanisms' parents. ``sample_noise`` draws every unit's exogenous noise
once; ``evaluate(noise)`` pushes it through the mechanisms. An intervention
returns a new SCM, and evaluating it on the *same* noise gives each unit's
counterfactual: abduction is exact because the noise is known.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from copy import copy
from typing import Any

import numpy as np
import pandas as pd

from ..core.graph import DAG
from ..core.random import RandomState, check_random_state
from ..core.variables import VariableSpec, VarKind
from .mechanisms import Mechanism, Policy, Set, Shift, parse_parent

Values = dict[str, np.ndarray]
Noise = dict[str, np.ndarray | None]


class SCM:
    """A structural causal model.

    Parameters
    ----------
    mechanisms : mapping
        ``{node: Mechanism}``. Parents named in a mechanism must be nodes.
    hidden : nodes, optional
        Nodes that exist in the world but are left out of the data.
    interventions : mapping, optional
        Internal: built by :meth:`do`, :meth:`shift`, :meth:`policy`.
    cuts : mapping, optional
        Internal: built by :meth:`cut`.

    Notes
    -----
    >>> from causal_finder.simulate.mechanisms import Linear
    >>> scm = SCM({"z": Linear(), "t": Linear({"z": 1.0}), "y": Linear({"t": 2.0, "z": 1.0})})
    >>> sorted(scm.graph.parents("y"))
    ['t', 'z']
    """

    def __init__(
        self,
        mechanisms: Mapping[str, Mechanism],
        hidden: Iterable[str] = (),
        interventions: Mapping[str, Any] | None = None,
        cuts: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.mechanisms: dict[str, Mechanism] = dict(mechanisms)
        self.hidden: frozenset[str] = frozenset(hidden)
        self.interventions: dict[str, Any] = dict(interventions or {})
        self.cuts: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (cuts or {}).items()}
        unknown = self.hidden - set(self.mechanisms)
        if unknown:
            raise KeyError(f"hidden nodes not in the model: {sorted(unknown)}")
        for node, mech in self.mechanisms.items():
            for p in mech.parents:
                name, lag = parse_parent(p)
                if lag:
                    raise ValueError(f"{node}: lagged parent {p!r}; use TemporalSCM for lags")
                if name not in self.mechanisms:
                    raise KeyError(f"{node} has parent {name!r}, which has no mechanism")
        self.specs: dict[str, VariableSpec] = {
            n: VariableSpec(n, m.kind, levels=m.levels, observed=n not in self.hidden)
            for n, m in self.mechanisms.items()
        }
        self.mechanisms = {n: copy(m) for n, m in self.mechanisms.items()}  # another model may use the same objects
        for m in self.mechanisms.values():
            m.bind(self.specs)
        self._graph = DAG(list(self.mechanisms), [(p, n) for n, m in self.mechanisms.items() for p in m.parents])
        self._order = self._graph.topological_order()

    # ------------------------------------------------------------------ structure
    @property
    def graph(self) -> DAG:
        """The causal graph of the model as built (before interventions)."""
        return self._graph

    @property
    def nodes(self) -> list[str]:
        return list(self._order)

    @property
    def observed(self) -> list[str]:
        return [n for n in self._order if n not in self.hidden]

    def intervened_graph(self) -> DAG:
        """Graph after interventions: set nodes lose their parents, cut edges disappear."""
        edges = []
        for n in self._order:
            iv = self.interventions.get(n)
            if isinstance(iv, Set):
                continue
            if isinstance(iv, Policy):
                edges += [(p, n) for p in iv.parents]
                continue
            edges += [(p, n) for p in self.mechanisms[n].parents if p not in self.cuts.get(n, {})]
        return DAG(self._order, edges)

    def _copy(self, interventions=None, cuts=None) -> SCM:
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.interventions = dict(self.interventions if interventions is None else interventions)
        new.cuts = {k: dict(v) for k, v in (self.cuts if cuts is None else cuts).items()}
        return new

    # ------------------------------------------------------------------ interventions
    def _encode(self, node: str, value: Any) -> Any:
        spec = self.specs[node]
        if spec.levels is None or spec.kind is VarKind.BINARY:
            return value
        lv = {v: i for i, v in enumerate(spec.levels)}
        if np.ndim(value) == 0:
            if value not in lv:
                raise ValueError(f"{node} has no level {value!r}; levels are {list(spec.levels)}")
            return lv[value]
        return np.array([lv[v] for v in np.asarray(value)])

    def _check_nodes(self, nodes: Iterable[str]) -> None:
        missing = set(nodes) - set(self.mechanisms)
        if missing:
            raise KeyError(f"not nodes of the model: {sorted(missing)}")

    def do(self, assignments: Mapping[str, Any] | None = None, **kw: Any) -> SCM:
        """Hard interventions ``do(X = x)``. Values may be per-unit arrays; categorical values use level labels."""
        a = {**(assignments or {}), **kw}
        self._check_nodes(a)
        iv = dict(self.interventions)
        for k, v in a.items():
            spec = self.specs[k]
            if spec.kind is VarKind.BINARY and not pd.Series(np.ravel(v)).isin([0, 1, *(spec.levels or ())]).all():
                raise ValueError(f"{k} is binary: its values are {' and '.join(map(str, spec.levels or (0, 1)))}")
            iv[k] = Set(self._encode(k, v))
        return self._copy(interventions=iv)

    def _do_codes(self, assignments: Mapping[str, Any]) -> SCM:
        """Like :meth:`do`, with categorical values already given as codes."""
        self._check_nodes(assignments)
        iv = dict(self.interventions)
        iv.update({k: Set(v) for k, v in assignments.items()})
        return self._copy(interventions=iv)

    def shift(self, shifts: Mapping[str, Any] | None = None, **kw: Any) -> SCM:
        """Soft interventions: add a constant (or per-unit array), or apply a function, to the natural value."""
        s = {**(shifts or {}), **kw}
        self._check_nodes(s)
        iv = dict(self.interventions)
        for k, v in s.items():
            iv[k] = Shift(fn=v) if callable(v) else Shift(delta=v)
        return self._copy(interventions=iv)

    def policy(self, node: str, fn, parents: Iterable[str] = ()) -> SCM:
        """Stochastic intervention: ``node`` drawn by ``fn(values, rng)``."""
        self._check_nodes([node, *parents])
        iv = dict(self.interventions)
        iv[node] = Policy(fn, tuple(parents))
        return self._copy(interventions=iv)

    def cut(self, parent: str, child: str, value: Any = 0.0) -> SCM:
        """Structural intervention: ``child`` sees ``parent`` held at ``value`` (the edge is removed)."""
        if parent not in self.mechanisms[child].parents:
            raise ValueError(f"{parent} -> {child} is not an edge of the model")
        cuts = {k: dict(v) for k, v in self.cuts.items()}
        cuts.setdefault(child, {})[parent] = self._encode(parent, value)
        return self._copy(cuts=cuts)

    def replace(self, node: str, mechanism: Mechanism) -> SCM:
        """A new model with one mechanism swapped (rebuilds and re-checks the graph)."""
        self._check_nodes([node])
        mechs = dict(self.mechanisms)
        mechs[node] = mechanism
        return type(self)(mechs, hidden=self.hidden, interventions=self.interventions, cuts=self.cuts)

    def reset(self) -> SCM:
        """The model without interventions or cuts."""
        return self._copy(interventions={}, cuts={})

    # ------------------------------------------------------------------ simulation
    def sample_noise(self, n: int, random_state: RandomState = None) -> Noise:
        """Draw every node's exogenous noise for ``n`` units."""
        if n < 1:
            raise ValueError("n must be at least 1")
        rng = check_random_state(random_state)
        return {node: self.mechanisms[node].sample_noise(n, rng) for node in self._order}

    def evaluate(self, noise: Noise, random_state: RandomState = None) -> Values:
        """Values of every node given the noise, under this model's interventions.

        ``random_state`` is used only by stochastic (Policy) interventions. The
        same seed gives a policy the same draws whatever else is intervened on.
        """
        n = _n_units(noise)
        rng = check_random_state(random_state)
        has_policy = any(isinstance(iv, Policy) for iv in self.interventions.values())
        seeds = rng.integers(2**63, size=len(self._order)) if has_policy else np.zeros(len(self._order))
        values: Values = {}
        for node, seed in zip(self._order, seeds, strict=True):
            iv = self.interventions.get(node)
            if isinstance(iv, Set):
                values[node] = np.broadcast_to(np.asarray(iv.value), (n,)).copy()
                continue
            if isinstance(iv, Policy):
                values[node] = np.asarray(iv.fn({p: values[p] for p in iv.parents}, np.random.default_rng(seed)))
                continue
            mech = self.mechanisms[node]
            pa = {p: values[p] for p in mech.parents}
            for p, v in self.cuts.get(node, {}).items():
                pa[p] = np.broadcast_to(np.asarray(v), (n,))
            x = mech(pa, noise.get(node), n)
            if isinstance(iv, Shift):
                x = iv.fn(x) if iv.fn is not None else x + iv.delta
            values[node] = x
        return values

    def sample(self, n: int, random_state: RandomState = None, hidden: bool = True) -> pd.DataFrame:
        """``n`` units as a DataFrame (categorical levels as labels). ``hidden=False`` drops hidden nodes."""
        rng = check_random_state(random_state)
        noise = self.sample_noise(n, rng)
        return self.to_frame(self.evaluate(noise, rng), hidden=hidden)

    def to_frame(self, values: Values, index: pd.Index | None = None, hidden: bool = True) -> pd.DataFrame:
        cols = {}
        for node in self._order:
            if not hidden and node in self.hidden:
                continue
            cols[node] = self.decode(node, values[node])
        return pd.DataFrame(cols, index=index)

    def decode(self, node: str, codes: np.ndarray) -> Any:
        spec = self.specs[node]
        if spec.kind in (VarKind.CATEGORICAL, VarKind.ORDINAL) and spec.levels is not None:
            return pd.Categorical.from_codes(
                np.asarray(codes, dtype=int), categories=list(spec.levels), ordered=spec.kind is VarKind.ORDINAL
            )
        return codes

    def __repr__(self) -> str:
        extra = f", hidden={sorted(self.hidden)}" if self.hidden else ""
        ivs = f", interventions={sorted(self.interventions)}" if self.interventions else ""
        return f"{type(self).__name__}(nodes={self.nodes}{extra}{ivs})"


def _n_units(noise: Noise) -> int:
    for v in noise.values():
        if v is not None:
            return int(np.shape(v)[0])
    raise ValueError("cannot tell the number of units: no node has noise; pass n via a noise array")


def linear_total_effect(scm: SCM, treatment: Hashable, outcome: Hashable) -> float:
    """Total effect of ``treatment`` on ``outcome`` in a model whose mechanisms on the way are Linear.

    The sum over directed paths of the products of edge coefficients,
    computed as ``(I - B)^-1``.
    """
    from .mechanisms import Linear

    g = scm.graph
    on_paths = g.descendants(treatment, include_self=True) & g.ancestors(outcome, include_self=True)
    if outcome not in on_paths:
        return 0.0
    nodes = sorted(on_paths, key=scm.nodes.index)
    idx = {v: i for i, v in enumerate(nodes)}
    b = np.zeros((len(nodes), len(nodes)))
    for v in nodes:
        if v == treatment:
            continue
        m = scm.mechanisms[v]
        if not isinstance(m, Linear):
            raise TypeError(f"{v} is not Linear, so the total effect is not a single number")
        for p, c in m.coefs.items():
            if p in idx:
                if isinstance(c, Mapping):
                    raise TypeError(f"{v} has a categorical parent {p}")
                b[idx[p], idx[v]] = float(c)
    total = np.linalg.inv(np.eye(len(nodes)) - b)
    return float(total[idx[treatment], idx[outcome]])
