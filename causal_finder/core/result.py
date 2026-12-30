# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Results: a point estimate with uncertainty, diagnostics, assumptions and provenance.

See Section 3.7 of docs/design.md. Every ``estimate`` returns a :class:`Result`.
"""

from __future__ import annotations

import json
import platform
import time
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .exceptions import AssumptionWarning, LeakageError
from .query import Query


class Status(StrEnum):
    """The outcome of one :class:`Check`."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    NOT_RUN = "not_run"


@dataclass(frozen=True)
class Check:
    """One diagnostic: what was measured, against what threshold, and what it means."""

    name: str
    status: Status | str
    value: Any = None
    threshold: Any = None
    message: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", Status(self.status))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status.value,
            "value": _jsonable(self.value),
            "threshold": _jsonable(self.threshold),
            "message": self.message,
        }


class Diagnostics:
    """An ordered collection of :class:`Check`, addressable by name."""

    def __init__(self, checks: Iterable[Check] = ()) -> None:
        self._checks: list[Check] = list(checks)

    def __iter__(self) -> Iterator[Check]:
        return iter(self._checks)

    def __len__(self) -> int:
        return len(self._checks)

    def __getitem__(self, name: str) -> Check:
        for c in self._checks:
            if c.name == name:
                return c
        raise KeyError(f"no diagnostic named {name!r}; have {[c.name for c in self._checks]}")

    def __contains__(self, name: str) -> bool:
        return any(c.name == name for c in self._checks)

    def add(self, check: Check, warn: bool = True) -> Diagnostics:
        """Append a check; a ``warn`` or ``fail`` check also raises a Python warning."""
        self._checks.append(check)
        if warn and check.status in (Status.WARN, Status.FAIL):
            warnings.warn(f"{check.name}: {check.message}", AssumptionWarning, stacklevel=3)
        return self

    @property
    def worst(self) -> Status:
        order = [Status.FAIL, Status.WARN, Status.PASS, Status.NOT_RUN]
        present = {c.status for c in self._checks}
        return next((s for s in order if s in present), Status.NOT_RUN)

    def failed(self) -> list[Check]:
        return [c for c in self._checks if c.status is Status.FAIL]

    def warnings(self) -> list[Check]:
        return [c for c in self._checks if c.status is Status.WARN]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [c.to_dict() for c in self._checks], columns=["name", "status", "value", "threshold", "message"]
        )

    def __repr__(self) -> str:
        return f"Diagnostics({', '.join(f'{c.name}={c.status.value}' for c in self._checks)})"


@dataclass(frozen=True)
class Assumption:
    """An assumption a result rests on.

    ``testable`` says whether data can speak to it at all; ``status`` is what
    was found (``checked``, ``doubtful``, ``untestable: see sensitivity``,
    ``asserted by user``...).
    """

    name: str
    testable: bool
    status: str = "not checked"
    note: str = ""


@dataclass(frozen=True)
class Uncertainty:
    """Sampling uncertainty of an estimate.

    ``kind`` names where it comes from: ``influence-function``, ``bootstrap``,
    ``analytic``, ``posterior``, ``conformal``, ``monte-carlo`` or
    ``anderson-rubin``. With ``interval`` (a function of the level), intervals
    come from it (for example test inversion); with ``draws`` (bootstrap or
    posterior draws), they are percentiles; otherwise they are normal
    intervals from ``se``.
    """

    se: Any = None
    kind: str = "analytic"
    draws: np.ndarray | None = None
    estimate: Any = None
    interval: Any = None  # optional callable level -> (lo, hi), for intervals that are not estimate +- z se

    def ci(self, level: float = 0.95) -> tuple[Any, Any]:
        if not 0 < level < 1:
            raise ValueError("level is between 0 and 1")
        if self.interval is not None:
            return self.interval(level)
        a = (1 - level) / 2
        if self.draws is not None:
            d = np.asarray(self.draws)
            return np.quantile(d, a, axis=0), np.quantile(d, 1 - a, axis=0)
        if self.se is None or self.estimate is None:
            raise ValueError("no standard error or draws to build an interval from")
        z = stats.norm.ppf(1 - a)
        est, se = np.asarray(self.estimate), np.asarray(self.se)
        lo, hi = est - z * se, est + z * se
        return (lo.item(), hi.item()) if lo.ndim == 0 else (lo, hi)

    def to_dict(self) -> dict:
        has = self.interval is not None or self.draws is not None or (self.se is not None and self.estimate is not None)
        lo, hi = self.ci() if has else (None, None)
        return {"kind": self.kind, "se": _jsonable(self.se), "ci95": [_jsonable(lo), _jsonable(hi)]}


def row_fingerprint(index: pd.Index) -> np.ndarray:
    """Sorted 64-bit hashes of row labels, used to detect evaluation on fitted rows."""
    return np.sort(pd.util.hash_pandas_object(pd.Series(index, dtype=object), index=False).to_numpy())


@dataclass(frozen=True)
class Provenance:
    """Where a result came from: method settings, seed, versions, rows fitted on, runtime."""

    method: str = ""
    params: dict = field(default_factory=dict)
    random_state: Any = None
    fit_rows: np.ndarray | None = None
    n_rows: int | None = None
    runtime_seconds: float | None = None
    versions: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    @staticmethod
    def collect_versions() -> dict:
        from .._version import __version__

        return {
            "causal_finder": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        }

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "params": {k: _jsonable(v) for k, v in self.params.items()},
            "random_state": _jsonable(self.random_state),
            "n_rows": self.n_rows,
            "runtime_seconds": self.runtime_seconds,
            "versions": self.versions,
            "created": self.created,
        }


def check_no_leakage(provenance: Provenance | None, index: pd.Index, allow_in_sample: bool = False) -> bool:
    """Raise :class:`LeakageError` if ``index`` shares rows with the rows a result was fitted on.

    Returns ``True`` when the evaluation is in-sample (only possible with
    ``allow_in_sample=True``), so the caller can label the metric.
    """
    if provenance is None or provenance.fit_rows is None:
        return False
    overlap = np.intersect1d(provenance.fit_rows, row_fingerprint(index), assume_unique=False)
    if overlap.size == 0:
        return False
    if not allow_in_sample:
        raise LeakageError(
            f"{overlap.size} of the {len(index)} rows being scored were used to fit the model. "
            "Score on held-out rows, or pass allow_in_sample=True to get an in-sample (optimistic) number."
        )
    return True


@dataclass(frozen=True)
class Result:
    """The answer to a query.

    ``uncertainty`` is ``None`` only when no valid interval exists, and then
    a diagnostic says why.
    """

    query: Query
    estimate: Any
    uncertainty: Uncertainty | None = None
    diagnostics: Diagnostics = field(default_factory=Diagnostics)
    assumptions: tuple[Assumption, ...] = ()
    provenance: Provenance = field(default_factory=Provenance)

    def ci(self, level: float = 0.95):
        if self.uncertainty is None:
            raise ValueError("this result has no uncertainty; see its diagnostics")
        return self.uncertainty.ci(level)

    def summary(self) -> str:
        what = getattr(self.query, "estimand", self.query.query_type)
        lines = [f"{type(self).__name__}: {what} by {self.provenance.method or 'unknown method'}"]
        lines.append(f"  estimate: {_short(self.estimate)}")
        if self.uncertainty is not None:
            try:
                lo, hi = self.ci()
                lines.append(f"  95% interval: [{_short(lo)}, {_short(hi)}] ({self.uncertainty.kind})")
            except ValueError:
                pass
        for c in self.diagnostics:
            lines.append(f"  [{c.status.value}] {c.name}: {c.message}")
        for a in self.assumptions:
            lines.append(f"  assumes {a.name} ({a.status})")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """JSON-safe dictionary (what MLflow logging will use)."""
        return {
            "type": type(self).__name__,
            "query": {"type": self.query.query_type, **{k: _jsonable(v) for k, v in vars(self.query).items()}},
            "estimate": _jsonable(self.estimate),
            "uncertainty": self.uncertainty.to_dict() if self.uncertainty else None,
            "diagnostics": [c.to_dict() for c in self.diagnostics],
            "assumptions": [vars(a) for a in self.assumptions],
            "provenance": self.provenance.to_dict(),
        }

    def to_json(self) -> str:
        """:meth:`to_dict` as JSON, which has no NaN or infinity: such numbers become null."""
        return json.dumps(_finite(self.to_dict()), allow_nan=False)


@dataclass(frozen=True)
class GraphResult(Result):
    """A learned graph, with optional bootstrap edge frequencies.

    ``represents`` says what the graph stands for, which decides what it is
    scored against: ``"cpdag"`` (a Markov equivalence class, from PC or GES),
    ``"dag"`` (one DAG, from LiNGAM or NOTEARS), ``"time"`` (a
    :class:`TimeGraph`) or ``"graph"`` (anything else, such as an ensemble
    vote that may not be a valid class).
    """

    edge_confidence: dict | None = None
    represents: str = "graph"

    def to_dict(self) -> dict:
        out = super().to_dict()
        out["represents"] = self.represents
        out["edge_confidence"] = (
            None
            if self.edge_confidence is None
            else [[_jsonable(u), t, _jsonable(v), float(f)] for (u, t, v), f in self.edge_confidence.items()]
        )
        return out


@dataclass(frozen=True)
class EffectResult(Result):
    """A scalar effect (ATE, ATT, ATC)."""


@dataclass(frozen=True)
class CATEResult(Result):
    """Conditional effects; ``predict`` gives them for new rows."""

    predictor: Any = None

    def predict(self, data) -> np.ndarray:
        if self.predictor is None:
            raise ValueError("this CATE result has no predictor for new rows")
        return self.predictor(data)


@dataclass(frozen=True)
class CounterfactualResult(Result):
    """Unit-level counterfactual outcomes, as points or ``(lower, upper)`` bounds."""

    bounds: tuple[Any, Any] | None = None

    def summary(self) -> str:
        text = super().summary()
        if self.bounds is None:
            return text
        lo, hi = self.bounds
        if np.ndim(lo) == 0:
            line = f"  bounds (identified set): [{_short(lo)}, {_short(hi)}]"
        else:
            line = "  bounds: per unit, see result.bounds"
        head, _, rest = text.partition("\n")
        first, _, tail = rest.partition("\n")
        return "\n".join([head, first, line, *([tail] if tail else [])])

    def to_dict(self) -> dict:
        out = super().to_dict()
        out["bounds"] = None if self.bounds is None else [_jsonable(b) for b in self.bounds]
        return out


def _short(x: Any) -> str:
    if isinstance(x, float | np.floating):
        return f"{x:.4g}"
    s = repr(x)
    return s if len(s) < 80 else s[:77] + "..."


def _finite(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def _jsonable(x: Any) -> Any:
    if x is None or isinstance(x, bool | int | float | str):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, pd.Series | pd.DataFrame):
        return json.loads(x.to_json())
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple | set | frozenset):
        return [_jsonable(v) for v in x]
    if hasattr(x, "to_dict"):
        return x.to_dict()
    return str(x)
