# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Shared pieces of the effect estimators: roles, adjustment sets, design matrices, results."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.data import CausalData
from ..core.exceptions import NotIdentified
from ..core.graph import Graph
from ..core.identify import Identification, canonical_adjustment, identify, is_valid_adjustment
from ..core.query import ATE, Query
from ..core.result import Assumption, Check, Diagnostics, EffectResult, Uncertainty
from ..core.variables import VarKind


@dataclass
class Prepared:
    """What the estimators need from the data, encoded once at fit time."""

    treatment: Hashable
    outcome: Hashable
    t: np.ndarray  # arm codes 0..K-1 for a discrete treatment, values for a continuous one
    arms: tuple  # arm labels (empty for a continuous treatment)
    y: np.ndarray
    outcome_kind: str  # "binary" or "continuous"
    X: np.ndarray
    feature_names: list[str]
    adjustment: tuple
    adjustment_source: str
    identification: Identification | None = None
    checks: list[Check] = field(default_factory=list)
    network: bool = False

    @property
    def discrete(self) -> bool:
        return bool(self.arms)

    def arm_code(self, label: Any) -> int:
        for i, a in enumerate(self.arms):
            if _same(a, label):
                return i
        raise ValueError(f"arm {label!r} of {self.treatment!r} is not in the fitted data; arms are {list(self.arms)}")


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def prepare(
    data: CausalData,
    graph: Graph | None,
    covariates: Iterable[Hashable] | None,
    *,
    adjust: bool = True,
    continuous_treatment: bool = False,
) -> Prepared:
    """Resolve roles and the adjustment set, then encode treatment, outcome and covariates.

    The adjustment set comes from, in order: the graph (through
    :func:`~causal_finder.core.identify.identify`; ``covariates``, if also
    given, must then be a valid adjustment set in it), ``covariates``, or the
    data's declared covariates.
    """
    t, y = data.treatment, data.outcome
    if t is None or y is None:
        raise ValueError("the data needs treatment= and outcome= roles: CausalData(df, treatment=..., outcome=...)")
    checks: list[Check] = []

    ident = None
    if not adjust:
        adj: tuple = tuple(covariates) if covariates is not None else tuple(data.covariates)
        source = "none needed (randomised); covariates used for balance checks only"
    elif graph is not None:
        observed = set(data.specs)
        hidden = [n for n in graph.nodes if n not in observed]
        ident = identify(graph, t, y, hidden=hidden)
        if ident.strategy == "frontdoor":
            raise NotIdentified(
                f"in this graph the effect of {t!r} on {y!r} is identified only by the front-door criterion "
                f"(through {sorted(map(str, ident.mediators))}); covariate adjustment would be biased. "
                "Front-door estimation is not implemented yet."
            )
        if covariates is not None:
            adj = tuple(covariates)
            if not is_valid_adjustment(graph, t, y, adj, hidden=hidden):
                raise NotIdentified(
                    f"{sorted(map(str, adj))} is not a valid adjustment set for {t!r} -> {y!r} in the given graph; "
                    f"{ident} would be"
                )
            source = "user, checked against the graph"
        elif ident.strategy == "no_effect":
            adj = tuple(sorted(canonical_adjustment(graph, t, y, hidden=hidden), key=str))
            source = "graph (canonical set; the graph implies no effect)"
            checks.append(
                Check(
                    "graph_implies_no_effect",
                    "pass",
                    True,
                    message=f"the graph has no directed path from {t!r} to {y!r}, so the true effect is zero",
                )
            )
        else:
            adj = tuple(sorted(ident.adjustment, key=str))
            source = "graph (identify: optimal set where it exists)"
    elif covariates is not None:
        adj, source = tuple(covariates), "user"
    else:
        adj, source = tuple(data.covariates), "data covariates"

    for c in adj:
        if c not in data.specs:
            raise KeyError(f"adjustment variable {c!r} is not in the data")
        if c in (t, y):
            raise ValueError("the adjustment set cannot contain the treatment or the outcome")

    frame = data.frame
    # treatment
    tspec = data.specs[t]
    if continuous_treatment and tspec.kind in (VarKind.CONTINUOUS, VarKind.COUNT):
        tv = frame[t].to_numpy(dtype=float)
        arms: tuple = ()
        if np.isnan(tv).any():
            raise ValueError(f"treatment {t!r} has missing values")
        tcodes = tv
    else:
        if tspec.kind in (VarKind.CONTINUOUS, VarKind.TIME_TO_EVENT):
            raise ValueError(
                f"treatment {t!r} is {tspec.kind.value}; these estimators need discrete arms "
                "(use DML(model='plr') for a continuous treatment)"
            )
        col = frame[t]
        if col.isna().any():
            raise ValueError(f"treatment {t!r} has missing values")
        present = list(pd.unique(col))
        if tspec.levels is not None:
            arms = tuple(a for a in tspec.levels if any(_same(a, p) for p in present))
        else:
            try:
                arms = tuple(sorted(present))
            except TypeError:
                arms = tuple(present)
        if len(arms) < 2:
            raise ValueError(f"treatment {t!r} takes only one value in the data")
        tcodes = np.empty(len(col), dtype=int)
        vals = col.to_numpy()
        for i, a in enumerate(arms):
            tcodes[vals == a] = i

    # outcome
    yspec = data.specs[y]
    ycol = frame[y]
    if ycol.isna().any():
        raise ValueError(
            f"outcome {y!r} is missing for {int(ycol.isna().sum())} rows (for example censored before the horizon). "
            "Dropping them would bias the estimate; use a time-to-event method (Phase 3b) or impute with care."
        )
    if yspec.kind is VarKind.BINARY:
        if yspec.levels is not None:
            yv = (ycol.to_numpy() == yspec.levels[1]).astype(float)
        else:
            yv = ycol.to_numpy(dtype=float)
        ykind = "binary"
    elif yspec.kind in (VarKind.CONTINUOUS, VarKind.COUNT):
        yv = ycol.to_numpy(dtype=float)
        ykind = "continuous"
    else:
        raise ValueError(
            f"outcome {y!r} is {yspec.kind.value}; effect estimators need a numeric or binary outcome "
            "(for time to event, see Phase 3b)"
        )

    X, names = design_matrix(data, adj)
    return Prepared(
        treatment=t,
        outcome=y,
        t=tcodes,
        arms=arms,
        y=yv,
        outcome_kind=ykind,
        X=X,
        feature_names=names,
        adjustment=adj,
        adjustment_source=source,
        identification=ident,
        checks=checks,
        network=data.network is not None,
    )


def design_matrix(data: CausalData, columns: Iterable[Hashable]) -> tuple[np.ndarray, list[str]]:
    """Numeric columns as they are, binary as 0/1, categorical and ordinal one-hot (first level dropped)."""
    frame = data.frame
    parts, names = [], []
    for c in columns:
        spec = data.specs[c]
        col = frame[c]
        if col.isna().any():
            raise ValueError(f"covariate {c!r} has missing values; impute or drop it first")
        if spec.kind in (VarKind.CONTINUOUS, VarKind.COUNT):
            parts.append(col.to_numpy(dtype=float)[:, None])
            names.append(str(c))
        elif spec.kind is VarKind.BINARY:
            v = (col.to_numpy() == spec.levels[1]) if spec.levels is not None else col.to_numpy(dtype=float)
            parts.append(np.asarray(v, dtype=float)[:, None])
            names.append(str(c))
        elif spec.kind in (VarKind.CATEGORICAL, VarKind.ORDINAL):
            levels = spec.levels if spec.levels is not None else tuple(pd.unique(col))
            vals = col.to_numpy()
            for lv in levels[1:]:
                parts.append((vals == lv).astype(float)[:, None])
                names.append(f"{c}={lv}")
        else:
            raise ValueError(f"covariate {c!r} is {spec.kind.value}, which cannot be used for adjustment")
    if not parts:
        return np.zeros((len(frame), 0)), []
    return np.hstack(parts), names


def check_query(query: Query, prep: Prepared, populations: tuple[str, ...] = ("all", "treated", "control")) -> ATE:
    if not isinstance(query, ATE):
        raise TypeError(f"this estimator answers ATE, ATT and ATC queries, not {type(query).__name__}")
    if query.treatment != prep.treatment or query.outcome != prep.outcome:
        raise ValueError(
            f"fitted for {prep.treatment!r} -> {prep.outcome!r}, but the query asks about "
            f"{query.treatment!r} -> {query.outcome!r}; fit again with those roles"
        )
    if query.population not in populations:
        raise ValueError(f"population {query.population!r} is not supported here; use one of {populations}")
    return query


def default_query(prep: Prepared) -> ATE:
    if not prep.discrete:
        return ATE(prep.treatment, prep.outcome, (1, 0))
    if len(prep.arms) > 2:
        raise ValueError(
            f"{prep.treatment!r} has {len(prep.arms)} arms {list(prep.arms)}; say which contrast you want, "
            f"for example estimate(cf.ATE({prep.treatment!r}, {prep.outcome!r}, contrast=({prep.arms[1]!r}, "
            f"{prep.arms[0]!r})))"
        )
    return ATE(prep.treatment, prep.outcome, (prep.arms[1], prep.arms[0]))


def base_assumptions(prep: Prepared, randomized: bool = False) -> list[Assumption]:
    out = []
    if randomized:
        out.append(
            Assumption(
                "treatment is randomised (independent of potential outcomes)",
                testable=False,
                status="asserted by user",
                note="covariate balance between arms is checked as a symptom",
            )
        )
    else:
        status = "from the graph" if prep.identification is not None else "asserted by user"
        out.append(
            Assumption(
                "no unmeasured confounding given the adjustment set",
                testable=False,
                status=status,
                note=f"adjustment set {list(map(str, prep.adjustment))} ({prep.adjustment_source}); "
                "probe it with a sensitivity analysis",
            )
        )
    out.append(
        Assumption(
            "consistency and no interference between units (SUTVA)",
            testable=False,
            status="doubtful: the data has a network" if prep.network else "assumed",
        )
    )
    return out


def interference_check(prep: Prepared) -> Check | None:
    if not prep.network:
        return None
    return Check(
        "interference",
        "warn",
        True,
        message="the data has a network, so units may affect each other; these estimators assume they do not",
    )


def effect_result(
    query: ATE,
    estimate: float,
    se: float | None,
    kind: str,
    checks: Iterable[Check],
    assumptions: Iterable[Assumption],
    provenance,
) -> EffectResult:
    diag = Diagnostics()
    for c in checks:
        if c is not None:
            diag.add(c)
    unc = None
    if se is not None and np.isfinite(se):
        unc = Uncertainty(se=float(se), kind=kind, estimate=float(estimate))
    else:
        diag.add(Check("uncertainty", "fail", None, message="no valid standard error could be computed"))
    return EffectResult(
        query=query,
        estimate=float(estimate),
        uncertainty=unc,
        diagnostics=diag,
        assumptions=tuple(assumptions),
        provenance=provenance,
    )


def population_mask(prep: Prepared, query: ATE, a: int, b: int) -> np.ndarray:
    if query.population == "all":
        return np.ones(len(prep.y), dtype=bool)
    return prep.t == (a if query.population == "treated" else b)
