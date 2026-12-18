# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""``CausalData``: a data frame with roles, variable types and structure.

It validates once, so methods do not each re-check, and it never changes the
caller's frame. See Section 3.1 of docs/design.md.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .random import RandomState, check_random_state
from .result import row_fingerprint
from .variables import VariableSpec, VarKind, infer_kind


class CausalData:
    """Data plus what the columns mean.

    Parameters
    ----------
    frame : DataFrame
        One row per unit (or per unit and time, with ``time=``).
    treatment, outcome : column name(s), optional
        Roles used as defaults by estimators. ``outcome`` may name a
        ``time_to_event`` variable declared in ``types``.
    covariates : columns, optional
        Pre-treatment variables available for adjustment.
    types : mapping, optional
        ``{column: kind}`` or ``{name: VariableSpec}``. Columns not listed are
        inferred (see :func:`~causal_finder.core.variables.infer_kind`).
    unit, time : column names, optional
        Identify units and time steps in panels and sequences.
    network : square matrix, optional
        Adjacency between rows (units), for interference and spillover.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        treatment: Hashable | None = None,
        outcome: Hashable | None = None,
        covariates: Iterable[Hashable] | None = None,
        types: Mapping[Hashable, Any] | None = None,
        unit: Hashable | None = None,
        time: Hashable | None = None,
        network: Any = None,
    ) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"frame must be a pandas DataFrame, not {type(frame).__name__}")
        if not frame.index.is_unique:
            raise ValueError("row labels must be unique; reset the index first")
        self._frame = frame.copy(deep=True)
        self.treatment = treatment
        self.outcome = outcome
        self.covariates: tuple = tuple(covariates) if covariates is not None else ()
        self.unit = unit
        self.time = time

        self.specs: dict[Hashable, VariableSpec] = {}
        for name, t in (types or {}).items():
            spec = t if isinstance(t, VariableSpec) else VariableSpec(name, t, levels=_levels_of(frame, name, t))
            if spec.name != name:
                raise ValueError(f"types[{name!r}] describes a variable named {spec.name!r}")
            self.specs[name] = spec
        covered = {c for s in self.specs.values() for c in s.columns}
        for col in self._frame.columns:
            if col not in covered and col not in self.specs:
                kind = infer_kind(self._frame[col])
                if _constant_label(self._frame[col], kind):
                    continue  # a text column with one value (e.g. only holdouts) carries no information
                self.specs[col] = VariableSpec(col, kind, levels=_levels_of(self._frame, col, kind))
        self._validate()
        self.network = _as_sparse(network, len(self._frame)) if network is not None else None

    # ------------------------------------------------------------------ checks
    def _validate(self) -> None:
        cols = set(self._frame.columns)
        for spec in self.specs.values():
            for c in spec.columns:
                if c not in cols:
                    raise KeyError(f"variable {spec.name!r} needs column {c!r}, which is not in the data")
            if spec.kind is VarKind.TIME_TO_EVENT:
                ev = self._frame[spec.event].dropna()
                if not set(np.unique(ev)) <= {0, 1}:
                    raise ValueError(f"{spec.name}: the event column must be 0/1")
                if (self._frame[spec.duration].dropna() < 0).any():
                    raise ValueError(f"{spec.name}: durations cannot be negative")
            elif spec.kind is VarKind.BINARY and spec.levels is None:
                vals = set(np.unique(self._frame[spec.name].dropna()))
                if not vals <= {0, 1}:
                    raise ValueError(f"{spec.name} is declared binary but holds {sorted(map(str, vals))[:5]}")
            elif spec.levels is not None and spec.kind in (VarKind.CATEGORICAL, VarKind.ORDINAL, VarKind.BINARY):
                extra = set(self._frame[spec.name].dropna().unique()) - set(spec.levels)
                if extra:
                    raise ValueError(f"{spec.name} has values outside its levels: {sorted(map(str, extra))[:5]}")
        for role in ("treatment", "outcome", "unit", "time"):
            name = getattr(self, role)
            if name is not None and name not in self.specs and name not in cols:
                raise KeyError(f"{role} {name!r} is not a column or declared variable")
        for c in self.covariates:
            if c not in self.specs:
                if c in cols:
                    raise ValueError(f"covariate {c!r} holds a single value, so it cannot be adjusted for")
                raise KeyError(f"covariate {c!r} is not in the data")
        if self.treatment is not None and self.treatment in self.covariates:
            raise ValueError("the treatment cannot also be a covariate")
        if self.outcome is not None and self.outcome in self.covariates:
            raise ValueError("the outcome cannot also be a covariate")

    # ------------------------------------------------------------------ access
    @property
    def frame(self) -> pd.DataFrame:
        """A copy of the data (changing it does not change this object)."""
        return self._frame.copy(deep=True)

    @property
    def index(self) -> pd.Index:
        return self._frame.index

    @property
    def columns(self) -> list:
        return list(self._frame.columns)

    def __len__(self) -> int:
        return len(self._frame)

    def __getitem__(self, column: Hashable) -> pd.Series:
        return self._frame[column].copy()

    def kind(self, name: Hashable) -> VarKind:
        return self.specs[name].kind

    @property
    def row_ids(self) -> np.ndarray:
        """Fingerprint of the row labels (see :func:`~causal_finder.core.result.row_fingerprint`)."""
        return row_fingerprint(self._frame.index)

    def __repr__(self) -> str:
        roles = ", ".join(
            f"{r}={getattr(self, r)!r}"
            for r in ("treatment", "outcome", "unit", "time")
            if getattr(self, r) is not None
        )
        return f"CausalData(n={len(self)}, columns={len(self._frame.columns)}{', ' + roles if roles else ''})"

    # ------------------------------------------------------------------ subsets
    def _with_frame(self, frame: pd.DataFrame, network=None) -> CausalData:
        new = object.__new__(CausalData)
        new.__dict__.update(self.__dict__)
        new._frame = frame
        new.network = network
        return new

    def with_columns(
        self,
        columns: Mapping[Hashable, Any],
        covariates: Iterable[Hashable] | None = None,
    ) -> CausalData:
        """A copy with columns replaced or added (and, optionally, new covariate roles).

        A replaced column keeps its declared type, so its values must fit it;
        a new column's type is inferred. Used by refuters (permuted treatment,
        placebo outcome, random common cause).
        """
        frame = self._frame.copy()
        new_specs = dict(self.specs)
        for name, values in columns.items():
            vals = np.asarray(values)
            if len(vals) != len(frame):
                raise ValueError(f"column {name!r} has {len(vals)} values for {len(frame)} rows")
            frame[name] = vals
            if name not in new_specs:
                kind = infer_kind(frame[name])
                if _constant_label(frame[name], kind):
                    continue
                new_specs[name] = VariableSpec(name, kind, levels=_levels_of(frame, name, kind))
        out = self._with_frame(frame, self.network)
        out.specs = new_specs
        if covariates is not None:
            out.covariates = tuple(covariates)
        out._validate()
        return out

    def with_roles(self, **roles: Any) -> CausalData:
        """A copy with some roles changed, for example ``data.with_roles(outcome="margin")``.

        Roles are ``treatment``, ``outcome``, ``covariates``, ``unit`` and ``time``.
        """
        bad = set(roles) - {"treatment", "outcome", "covariates", "unit", "time"}
        if bad:
            raise TypeError(f"unknown roles {sorted(bad)}")
        out = self._with_frame(self._frame, self.network)
        for role, value in roles.items():
            setattr(out, role, tuple(value) if role == "covariates" else value)
        out._validate()
        return out

    def subset(self, rows: Any) -> CausalData:
        """Rows by label, by boolean mask or by position array."""
        if isinstance(rows, pd.Series | np.ndarray) and np.asarray(rows).dtype == bool:
            pos = np.flatnonzero(np.asarray(rows))
        elif isinstance(rows, pd.Index | list | tuple) or (isinstance(rows, np.ndarray) and rows.dtype == object):
            pos = self._frame.index.get_indexer(list(rows))
            if (pos < 0).any():
                raise KeyError("some row labels are not in the data")
        else:
            pos = np.asarray(rows, dtype=int)
        net = self.network[pos][:, pos] if self.network is not None else None
        return self._with_frame(self._frame.iloc[pos].copy(), net)

    def split(
        self, test_size: float = 0.5, random_state: RandomState = None, stratify: Hashable | None = None
    ) -> tuple[CausalData, CausalData]:
        """Random train/test split (by unit when ``unit`` is set). Returns ``(train, test)``."""
        if not 0 < test_size < 1:
            raise ValueError("test_size is a fraction between 0 and 1")
        if self.network is not None:
            raise ValueError(
                "units on a network interact, so a row split leaks across the cut; use a cluster or "
                "graph-aware split instead"
            )
        rng = check_random_state(random_state)
        groups = self._groups()
        test_mask = np.zeros(len(self), dtype=bool)
        strata = self._frame[stratify].to_numpy() if stratify is not None else np.zeros(len(self))
        uniq_groups = pd.unique(groups)
        group_stratum = pd.Series(strata).groupby(groups).first().reindex(uniq_groups).to_numpy()
        for s in pd.unique(group_stratum):
            gs = uniq_groups[group_stratum == s]
            k = int(round(test_size * len(gs)))
            chosen = set(rng.choice(gs, size=k, replace=False).tolist())
            test_mask |= np.isin(groups, list(chosen))
        return self.subset(~test_mask), self.subset(test_mask)

    def folds(
        self, k: int = 5, random_state: RandomState = None, stratify: Hashable | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Cross-fitting folds as ``(train_positions, test_positions)``, grouped by ``unit``."""
        if k < 2:
            raise ValueError("need at least 2 folds")
        rng = check_random_state(random_state)
        groups = self._groups()
        uniq = pd.unique(groups)
        assign = np.empty(len(uniq), dtype=int)
        if stratify is None:
            assign[rng.permutation(len(uniq))] = np.arange(len(uniq)) % k
        else:
            st = pd.Series(self._frame[stratify].to_numpy()).groupby(groups).first().reindex(uniq).to_numpy()
            for s in pd.unique(st):
                idx = np.flatnonzero(st == s)
                assign[idx[rng.permutation(len(idx))]] = np.arange(len(idx)) % k
        fold_of_row = assign[pd.Index(uniq).get_indexer(groups)]
        for f in range(k):
            yield np.flatnonzero(fold_of_row != f), np.flatnonzero(fold_of_row == f)

    def _groups(self) -> np.ndarray:
        if self.unit is not None:
            return self._frame[self.unit].to_numpy()
        return np.arange(len(self))


def _constant_label(values: pd.Series, kind: VarKind) -> bool:
    """A non-numeric column with fewer than two distinct values: no categorical type fits it."""
    return kind is VarKind.CATEGORICAL and not isinstance(values.dtype, pd.CategoricalDtype) and values.nunique() < 2


def _levels_of(frame: pd.DataFrame, name: Hashable, kind: Any) -> tuple | None:
    kind = VarKind(kind)
    if kind not in (VarKind.CATEGORICAL, VarKind.ORDINAL) or name not in frame.columns:
        return None
    col = frame[name]
    if isinstance(col.dtype, pd.CategoricalDtype):
        return tuple(col.cat.categories)
    vals = col.dropna().unique()
    try:
        return tuple(sorted(vals))
    except TypeError:
        return tuple(vals)


def _as_sparse(network: Any, n: int) -> sparse.csr_matrix:
    m = sparse.csr_matrix(network)
    if m.shape != (n, n):
        raise ValueError(f"network must be {n} x {n} to match the rows, got {m.shape}")
    if m.diagonal().any():
        raise ValueError("network has self-loops; a unit is not its own neighbour")
    return m
