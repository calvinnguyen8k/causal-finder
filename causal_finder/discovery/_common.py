# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Shared pieces of the discoverers: background knowledge, data preparation, results."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.data import CausalData
from ..core.result import Assumption, Check, Diagnostics, GraphResult
from ..core.variables import VarKind


# --------------------------------------------------------------------------- knowledge
@dataclass(frozen=True)
class Knowledge:
    """Background knowledge about the graph.

    ``tiers``: ``{variable: tier}``. A variable cannot cause one in an earlier
    tier, so an edge between tiers points from the earlier to the later.
    Variables not listed are in tier 0.
    ``required``: directed edges ``(a, b)`` that must be in the graph.
    ``forbidden``: directed edges ``(a, b)`` that must not be. Forbidding both
    directions forbids the adjacency.
    """

    tiers: Mapping[Hashable, int] = field(default_factory=dict)
    required: frozenset = frozenset()
    forbidden: frozenset = frozenset()

    @classmethod
    def build(cls, tiers=None, required=None, forbidden=None) -> Knowledge:
        return cls(
            dict(tiers or {}),
            frozenset(tuple(e) for e in (required or ())),
            frozenset(tuple(e) for e in (forbidden or ())),
        )

    def __bool__(self) -> bool:
        return bool(self.tiers or self.required or self.forbidden)

    def validate(self, names: Iterable[Hashable]) -> None:
        names = set(names)
        unknown = {v for v in self.tiers if v not in names}
        unknown |= {v for e in self.required | self.forbidden for v in e if v not in names}
        if unknown:
            raise ValueError(
                f"background knowledge names variables that are not in the data: {sorted(map(str, unknown))}"
            )
        for a, b in self.required:
            if a == b:
                raise ValueError(f"a required edge cannot be a self-loop: {a!r}")
            if (b, a) in self.required:
                raise ValueError(f"both {a!r} -> {b!r} and {b!r} -> {a!r} are required")
            if self.is_forbidden(a, b, ignore_required=True):
                raise ValueError(f"{a!r} -> {b!r} is both required and forbidden (check the tiers)")

    def tier(self, v: Hashable) -> int:
        return int(self.tiers.get(v, 0))

    def is_forbidden(self, a: Hashable, b: Hashable, ignore_required: bool = False) -> bool:
        if not ignore_required and (a, b) in self.required:
            return False
        return (a, b) in self.forbidden or self.tier(a) > self.tier(b)

    def is_required(self, a: Hashable, b: Hashable) -> bool:
        return (a, b) in self.required

    def adjacency_banned(self, a: Hashable, b: Hashable) -> bool:
        return self.is_forbidden(a, b) and self.is_forbidden(b, a)

    def adjacency_required(self, a: Hashable, b: Hashable) -> bool:
        return self.is_required(a, b) or self.is_required(b, a)

    def direction(self, a: Hashable, b: Hashable) -> tuple[Hashable, Hashable] | None:
        """The direction knowledge imposes on an adjacency ``a``, ``b``, if any."""
        if self.is_required(a, b) or (self.is_forbidden(b, a) and not self.is_forbidden(a, b)):
            return (a, b)
        if self.is_required(b, a) or (self.is_forbidden(a, b) and not self.is_forbidden(b, a)):
            return (b, a)
        return None

    def assumption(self) -> Assumption:
        return Assumption("background knowledge is correct", testable=False, status="asserted by user")


def knowledge_of(method) -> Knowledge:
    return Knowledge.build(
        getattr(method, "tiers", None), getattr(method, "required", None), getattr(method, "forbidden", None)
    )


# --------------------------------------------------------------------------- data
_CATEGORIES = (VarKind.BINARY, VarKind.CATEGORICAL, VarKind.ORDINAL)


@dataclass
class Prepared:
    """Columns ready for a discoverer."""

    names: list
    frame: pd.DataFrame
    kinds: dict
    X: np.ndarray  # float matrix; discrete columns hold integer codes
    levels: dict  # discrete column -> number of levels

    @property
    def discrete(self) -> list[bool]:
        """Columns treated as categories by the tests and scores (counts are treated as numbers)."""
        return [v in self.levels for v in self.names]

    @property
    def n(self) -> int:
        return self.X.shape[0]


def prepare(
    data: CausalData,
    variables: Iterable[Hashable] | None = None,
    numeric_only: bool = False,
    min_rows_per_variable: int = 1,
) -> Prepared:
    """Select, check and encode the columns a discoverer will use.

    Binary, categorical and ordinal columns are coded ``0 .. k-1``; counts
    are kept as numbers.
    With ``numeric_only`` every column is used as a number, as the linear
    methods require; categorical columns with more than two levels are then
    refused, because their codes have no order.
    """
    exclude = {data.unit, data.time} - {None}
    names = list(variables) if variables is not None else [c for c in data.columns if c not in exclude]
    missing = [v for v in names if v not in data.columns]
    if missing:
        raise ValueError(f"variables not in the data: {missing}")
    if len(names) < 2:
        raise ValueError("discovery needs at least two variables")
    frame = data.frame[names]
    bad = [c for c in names if frame[c].isna().any()]
    if bad:
        raise ValueError(f"data contain missing values in {bad}; drop or impute them first")
    constant = [c for c in names if frame[c].nunique() < 2]
    if constant:
        raise ValueError(f"constant columns carry no information; remove them: {constant}")
    if len(frame) < len(names) + 4 or len(frame) < min_rows_per_variable * len(names):
        raise ValueError(f"too few rows ({len(frame)}) for {len(names)} variables")
    kinds = {v: data.kind(v) for v in names}
    cols, levels = [], {}
    for v in names:
        k = kinds[v]
        if k in _CATEGORIES:
            codes = pd.Categorical(frame[v]).codes.astype(float)
            levels[v] = int(codes.max()) + 1
            if numeric_only and k is VarKind.CATEGORICAL and levels[v] > 2:
                raise ValueError(
                    f"{v!r} is categorical with {levels[v]} levels; this method treats every column as a number. "
                    "Use a method with mixed-type support (PC or GES with ci_test/score='auto') or one-hot encode it."
                )
            cols.append(codes)
        elif k is VarKind.TIME_TO_EVENT:
            raise ValueError(f"{v!r} is a time-to-event variable; pass its duration and event columns instead")
        else:
            col = pd.to_numeric(frame[v], errors="coerce")
            if col.isna().any():
                raise ValueError(f"column {v!r} is not numeric")
            cols.append(col.to_numpy(dtype=float))
    return Prepared(names, frame, kinds, np.column_stack(cols), levels)


# --------------------------------------------------------------------------- results
def base_assumptions(*extra: Assumption) -> tuple[Assumption, ...]:
    return (
        Assumption(
            "causal sufficiency (no hidden common causes of measured variables)",
            testable=False,
            status="untestable: see failure modes in docs/discovery.md",
        ),
        Assumption("acyclicity (no feedback loops)", testable=False),
        Assumption("independent and identically distributed rows", testable=False),
        *extra,
    )


def graph_result(
    method, query, graph, represents: str, diagnostics: Diagnostics, assumptions, edge_confidence: dict | None = None
) -> GraphResult:
    if edge_confidence is None:
        diagnostics.add(
            Check(
                "uncertainty",
                "not_run",
                message="a single fit gives no edge uncertainty; "
                "wrap the method in BootstrapEnsemble for edge frequencies",
            ),
            warn=False,
        )
    return GraphResult(
        query=query,
        estimate=graph,
        diagnostics=diagnostics,
        assumptions=tuple(assumptions),
        provenance=method._provenance(),
        edge_confidence=edge_confidence,
        represents=represents,
    )
