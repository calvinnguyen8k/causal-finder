# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""MLflow logging of results, coverage studies and benchmark runs (needs the ``mlflow`` extra).

Every result has ``to_dict()``, a JSON-safe record of the query, estimate,
uncertainty, diagnostics, assumptions and provenance. :func:`log_result`
stores that record as a run artifact and also logs the parts MLflow can
search and plot:

- params: the method, its settings, the seed and the query's fields;
- metrics: the estimate, its standard error and 95% interval (one metric
  per label when the estimate is a table, such as network effects), each
  numeric diagnostic value, and the number of warnings and failures;
- tags: the result type, the worst diagnostic and the library version.

:func:`load_result` reads the record back, so a run round-trips: the
loaded dictionary equals ``result.to_dict()``.

Several results can go into one run under different ``key`` values (for
example one per estimator in a comparison).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..core.result import _finite, _jsonable

__all__ = ["log_result", "load_result", "log_coverage_study", "load_coverage_study", "log_benchmark", "load_benchmark"]

ARTIFACT_DIR = "causal_finder"
_PARAM_MAX = 500  # characters kept per parameter value (MLflow stores up to 6000; long values clutter the UI)
_NAME_OK = re.compile(r"[^A-Za-z0-9_\-. /]")


def _mlflow():
    try:
        import mlflow
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("MLflow logging needs mlflow: pip install 'causal-finder[mlflow]'") from e
    return mlflow


def _name(*parts: Any) -> str:
    """An MLflow-safe metric or parameter name from dotted parts."""
    return ".".join(_NAME_OK.sub("_", str(p)) for p in parts if p not in (None, ""))


def _flat_numbers(prefix: str, value: Any, out: dict[str, float]) -> None:
    """Numeric leaves of a JSON-like value as ``prefix.key`` entries (booleans count as 0/1)."""
    if isinstance(value, bool):
        out[prefix] = float(value)
    elif isinstance(value, int | float):
        if not math.isnan(value):  # MLflow stores an infinite metric, such as F with perfect compliance
            out[prefix] = float(value)
    elif isinstance(value, Mapping):
        for k, v in value.items():
            _flat_numbers(_name(prefix, k), v, out)


def _param(value: Any) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    return s if len(s) <= _PARAM_MAX else s[: _PARAM_MAX - 3] + "..."


class _Run:
    """Use the active run, or start one (and end it afterwards)."""

    def __init__(self, run_id: str | None, run_name: str | None, experiment: str | None) -> None:
        self.mlflow = _mlflow()
        self.run_id, self.run_name, self.experiment = run_id, run_name, experiment
        self.started = False

    def __enter__(self):
        mlflow = self.mlflow
        active = mlflow.active_run()
        if self.run_id is not None:
            if active is not None and active.info.run_id == self.run_id:
                return active.info.run_id
            if active is not None:
                raise ValueError("another MLflow run is active; end it or leave run_id out")
            mlflow.start_run(run_id=self.run_id)
            self.started = True
        elif active is None:
            if self.experiment is not None:
                mlflow.set_experiment(self.experiment)
            mlflow.start_run(run_name=self.run_name)
            self.started = True
        return mlflow.active_run().info.run_id

    def __exit__(self, *exc):
        if self.started:
            self.mlflow.end_run("FAILED" if exc[0] is not None else "FINISHED")
        return False


def _artifact(key: str | None, kind: str) -> str:
    return f"{ARTIFACT_DIR}/{kind}{'' if key is None else '-' + _NAME_OK.sub('_', key)}.json"


def _estimate_metrics(prefix: str, record: dict, out: dict[str, float]) -> None:
    est = record.get("estimate")
    unc = record.get("uncertainty") or {}
    lo, hi = (unc.get("ci95") or [None, None])[:2]
    for name, value in (("estimate", est), ("se", unc.get("se")), ("ci95_lower", lo), ("ci95_upper", hi)):
        if isinstance(value, int | float) and not isinstance(value, bool):
            if math.isfinite(value):
                out[_name(prefix, name)] = float(value)
        elif isinstance(value, Mapping):  # a labelled estimate (a Series), e.g. direct/spillover/total/overall
            for label, v in value.items():
                if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
                    out[_name(prefix, name, label)] = float(v)


def log_result(
    result,
    key: str | None = None,
    run_id: str | None = None,
    run_name: str | None = None,
    experiment: str | None = None,
) -> str:
    """Log ``result`` to MLflow and return the run id.

    Logs into the active run, the run ``run_id``, or a new run (named
    ``run_name``, in ``experiment``) that is ended afterwards. With ``key``,
    every name is prefixed with it, so several results can share a run.
    """
    record = result.to_dict()
    prefix = key or ""
    with _Run(run_id, run_name, experiment) as rid:
        mlflow = _mlflow()
        prov = record.get("provenance") or {}
        query = record.get("query") or {}
        params = {
            _name(prefix, "method"): prov.get("method", ""),
            _name(prefix, "query"): query.get("type", ""),
            _name(prefix, "random_state"): prov.get("random_state"),
            _name(prefix, "n_rows"): prov.get("n_rows"),
        }
        for k, v in (prov.get("params") or {}).items():
            params[_name(prefix, "param", k)] = v
        for k, v in query.items():
            if k != "type":
                params[_name(prefix, "query", k)] = v
        mlflow.log_params({k: _param(v) for k, v in params.items()})

        metrics: dict[str, float] = {}
        _estimate_metrics(prefix, record, metrics)
        statuses = [c["status"] for c in record.get("diagnostics", [])]
        metrics[_name(prefix, "diagnostics", "n_warn")] = float(statuses.count("warn"))
        metrics[_name(prefix, "diagnostics", "n_fail")] = float(statuses.count("fail"))
        for c in record.get("diagnostics", []):
            _flat_numbers(_name(prefix, "check", c["name"]), c.get("value"), metrics)
        if prov.get("runtime_seconds") is not None:
            metrics[_name(prefix, "runtime_seconds")] = float(prov["runtime_seconds"])
        mlflow.log_metrics(metrics)

        worst = next((s for s in ("fail", "warn", "pass") if s in statuses), "not_run")
        mlflow.set_tags(
            {
                _name(prefix, "causal_finder.result_type"): record.get("type", ""),
                _name(prefix, "causal_finder.worst_check"): worst,
                "causal_finder.version": (prov.get("versions") or {}).get("causal_finder", ""),
            }
        )
        mlflow.log_dict(_finite(record), _artifact(key, "result"))
        return rid


def _load(run_id: str, path: str) -> Any:
    return _mlflow().artifacts.load_dict(f"runs:/{run_id}/{path}")


def load_result(run_id: str, key: str | None = None) -> dict:
    """The record of a logged result (equal to the ``result.to_dict()`` that was logged)."""
    return _load(run_id, _artifact(key, "result"))


def log_coverage_study(
    study,
    key: str | None = None,
    run_id: str | None = None,
    run_name: str | None = None,
    experiment: str | None = None,
) -> str:
    """Log a :class:`~causal_finder.validate.CoverageStudy`: its summary as metrics, its replicates as a table."""
    summary = study.summary()
    prefix = key or ""
    with _Run(run_id, run_name, experiment) as rid:
        mlflow = _mlflow()
        metrics: dict[str, float] = {}
        for k, v in summary.items():
            if k == "band":
                metrics[_name(prefix, "band_lower")], metrics[_name(prefix, "band_upper")] = map(float, v)
            elif isinstance(v, bool | int | float) and math.isfinite(float(v)):
                metrics[_name(prefix, k)] = float(v)
        mlflow.log_metrics(metrics)
        q = study.query
        mlflow.log_params(
            {
                _name(prefix, "query"): q.query_type,
                _name(prefix, "level"): str(study.level),
                _name(prefix, "truth_scope"): summary["truth_scope"],
            }
        )
        record = {
            "summary": {k: (list(v) if isinstance(v, tuple) else v) for k, v in summary.items()},
            "level": study.level,
            "query": q.query_type,
            "replicates": json.loads(study.frame.to_json(orient="records")),
        }
        mlflow.log_dict(record, _artifact(key, "coverage"))
        return rid


def load_coverage_study(run_id: str, key: str | None = None) -> dict:
    """``{"summary", "level", "query", "replicates"}`` of a logged coverage study."""
    return _load(run_id, _artifact(key, "coverage"))


def log_benchmark(
    results: Mapping[str, Any] | str | Path,
    name: str,
    metrics: Mapping[str, float] | None = None,
    run_id: str | None = None,
    run_name: str | None = None,
    experiment: str | None = None,
) -> str:
    """Log a benchmark's results (a JSON-like mapping, or the path of a JSON file such as
    ``benchmarks/results/policy.json``) as an artifact, with any headline ``metrics`` you pass and the
    mapping's numeric top-level entries as metrics."""
    if isinstance(results, str | Path):
        results = json.loads(Path(results).read_text(encoding="utf-8"))
    results = json.loads(json.dumps(results, default=_default))  # JSON-safe, so it loads back equal
    with _Run(run_id, run_name or name, experiment) as rid:
        mlflow = _mlflow()
        out: dict[str, float] = {}
        for k, v in results.items():
            if isinstance(v, bool | int | float):
                _flat_numbers(_name(name, k), v, out)
        for k, v in (metrics or {}).items():
            out[_name(name, k)] = float(v)
        if out:
            mlflow.log_metrics(out)
        mlflow.set_tag(_name("causal_finder.benchmark", name), "1")
        mlflow.log_dict(results, _artifact(name, "benchmark"))
        return rid


def load_benchmark(run_id: str, name: str) -> dict:
    """The results of a logged benchmark."""
    return _load(run_id, _artifact(name, "benchmark"))


def _default(x: Any) -> Any:
    return _jsonable(x)
