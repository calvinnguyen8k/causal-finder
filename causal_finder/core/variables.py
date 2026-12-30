# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Variable types.

The kind of a variable chooses independence tests, scores, mechanisms and
nuisance models, and decides whether a unit-level counterfactual is
point-identified (Section 3.1 of docs/design.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd


class VarKind(StrEnum):
    """The kind of a variable, which decides the models and tests used for it."""

    CONTINUOUS = "continuous"
    BINARY = "binary"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    COUNT = "count"
    TIME_TO_EVENT = "time_to_event"

    @property
    def is_discrete(self) -> bool:
        return self in (VarKind.BINARY, VarKind.CATEGORICAL, VarKind.ORDINAL, VarKind.COUNT)


@dataclass(frozen=True)
class VariableSpec:
    """A variable's name, kind and, where needed, its levels.

    ``levels`` is required for categorical and ordinal variables (the order of
    ``levels`` is the order of an ordinal variable). A ``time_to_event``
    variable names two columns: ``duration`` and ``event`` (1 = event seen,
    0 = censored). In simulations, ``latent_time`` names the uncensored event
    time node, which the truth uses. ``observed=False`` marks a variable that
    exists in a simulation but is left out of the data.
    """

    name: str
    kind: VarKind | str = VarKind.CONTINUOUS
    levels: tuple | None = None
    observed: bool = True
    duration: str | None = None
    event: str | None = None
    latent_time: str | None = None

    def __post_init__(self) -> None:
        kind = VarKind(self.kind)
        object.__setattr__(self, "kind", kind)
        if self.levels is not None:
            object.__setattr__(self, "levels", tuple(self.levels))
        if kind in (VarKind.CATEGORICAL, VarKind.ORDINAL):
            if not self.levels or len(self.levels) < 2:
                raise ValueError(f"{self.name}: a {kind.value} variable needs at least two levels")
            if len(set(self.levels)) != len(self.levels):
                raise ValueError(f"{self.name}: levels must be distinct")
        if kind is VarKind.BINARY and self.levels is not None and len(self.levels) != 2:
            raise ValueError(f"{self.name}: a binary variable has exactly two levels")
        if kind is VarKind.TIME_TO_EVENT:
            if not self.duration or not self.event:
                raise ValueError(f"{self.name}: a time_to_event variable needs duration= and event=")
        elif self.duration or self.event:
            raise ValueError(f"{self.name}: duration and event apply to time_to_event variables only")

    @property
    def n_levels(self) -> int | None:
        if self.kind is VarKind.BINARY:
            return 2
        return len(self.levels) if self.levels is not None else None

    @property
    def columns(self) -> tuple[str, ...]:
        """Data columns this variable occupies."""
        if self.kind is VarKind.TIME_TO_EVENT:
            return (self.duration, self.event)  # type: ignore[return-value]
        return (self.name,)


def infer_kind(values: pd.Series) -> VarKind:
    """Best guess at a column's kind. Explicit types always win over this."""
    s = values.dropna()
    if isinstance(s.dtype, pd.CategoricalDtype):
        return VarKind.ORDINAL if s.dtype.ordered else VarKind.CATEGORICAL
    if pd.api.types.is_bool_dtype(s):
        return VarKind.BINARY
    if pd.api.types.is_numeric_dtype(s):
        uniq = np.unique(s.to_numpy())
        if len(uniq) <= 2 and set(uniq.tolist()) <= {0, 1}:
            return VarKind.BINARY
        return VarKind.CONTINUOUS
    return VarKind.CATEGORICAL
