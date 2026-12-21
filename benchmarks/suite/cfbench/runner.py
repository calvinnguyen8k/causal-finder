# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Run methods on tasks and seeds; collect scored records with library versions and hardware."""

from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import json
import math
import multiprocessing
import os
import platform
import subprocess
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import causal_finder

from . import SUITE_VERSION
from .adapters import _MODULES, methods
from .scoring import score
from .tasks import all_tasks, make

DISTRIBUTIONS = {
    "causal-finder": "causal-finder",
    "econml": "econml",
    "causalml": "causalml",
    "dowhy": "dowhy",
    "causal-learn": "causal-learn",
    "lingam": "lingam",
}
SUPPORT = ("numpy", "pandas", "scipy", "scikit-learn")


def versions(libraries) -> dict[str, str]:
    """Versions of the libraries run, of causal-finder (which makes the data, even when none of its methods run)
    and of the support libraries."""
    # the imported package's own version: an editable install's metadata can be stale
    out = {"causal-finder": causal_finder.__version__}
    for name in dict.fromkeys((*libraries, *SUPPORT)):
        if name in out:
            continue
        dist = DISTRIBUTIONS.get(name, name)
        try:
            out[name] = _md.version(dist)
        except _md.PackageNotFoundError:
            out[name] = "not installed"
    return out


def git_commit() -> str | None:
    """The checkout's short commit, with "-dirty" if the package or the suite has uncommitted changes."""
    root = Path(__file__).resolve().parents[3]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "causal_finder", "benchmarks/suite"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


def hardware() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "cpus": str(os.cpu_count()),
        "os": platform.platform(),
        "python": platform.python_version(),
        "threads_per_method": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def _clean(x):
    """JSON-friendly: NaN becomes None; floats keep 6 significant digits."""
    if isinstance(x, float):
        return None if not math.isfinite(x) else float(f"{x:.6g}")
    return x


def run_unit(task: str, seed: int, libraries: tuple[str, ...], only: tuple[str, ...] = ()) -> list[dict]:
    """Every method of the given libraries on one seed of one task (the data are drawn once)."""
    warnings.simplefilter("ignore")
    td = make(task, seed)
    out = []
    for m in methods(libraries):
        if task not in m.tasks or (only and m.key not in only):
            continue
        rec = {"task": task, "seed": seed, "method": m.key}
        t0 = time.perf_counter()
        try:
            raw = m.run(td, seed)
            rec["runtime"] = time.perf_counter() - t0
            rec.update(score(raw, td))
            rec["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - a failure is a result, recorded and counted
            rec.setdefault("runtime", time.perf_counter() - t0)
            rec["status"] = "failed"
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            rec["traceback"] = traceback.format_exc(limit=3)[-1000:]
        out.append({k: _clean(v) for k, v in rec.items()})
    return out


def _load_checkpoint(path: Path | None) -> dict[tuple[str, int], list[dict]]:
    """Units already run, from a checkpoint file (one JSON line per finished task and seed)."""
    done: dict[tuple[str, int], list[dict]] = {}
    if path is None or not path.exists():
        return done
    for line in path.read_text().splitlines():
        if line.strip():
            unit = json.loads(line)
            done[(unit["task"], unit["seed"])] = unit["records"]
    return done


def run(
    tasks,
    seeds,
    libraries,
    jobs: int = 1,
    only=(),
    progress=None,
    suite_version: str = SUITE_VERSION,
    checkpoint: Path | None = None,
) -> dict:
    """Run and return the results document (see ``benchmarks/suite/README.md`` for its layout).

    A real-data task with ``full_data`` also runs seed 0, the full dataset; the leaderboard reports it
    beside the subsample seeds and leaves it out of their averages.

    With ``checkpoint``, each finished task and seed is appended to that file as it completes, and units
    already in it are not run again: a run that stops (a crash, a killed worker) resumes where it was.
    With ``jobs > 1`` each worker process runs one unit and is replaced, so memory does not build up."""
    libraries = tuple(libraries)
    unknown = set(libraries) - set(_MODULES)
    if unknown:
        raise ValueError(f"unknown libraries {sorted(unknown)}; known: {list(_MODULES)}")
    tasks = list(tasks)
    registry = all_tasks()
    units = [(t, s) for t in tasks for s in ((0,) if registry[t].full_data else ()) + tuple(seeds)]
    done = _load_checkpoint(checkpoint)
    todo = [u for u in units if u not in done]
    started = time.perf_counter()

    def finished(unit, records, i):
        done[unit] = records
        if checkpoint is not None:
            with open(checkpoint, "a") as fh:
                fh.write(json.dumps({"task": unit[0], "seed": unit[1], "records": records}) + "\n")
        if progress:
            progress(len(units) - len(todo) + i + 1, len(units), *unit)

    if jobs == 1:
        for i, (t, s) in enumerate(todo):
            finished((t, s), run_unit(t, s, libraries, tuple(only)), i)
    elif todo:
        ctx = multiprocessing.get_context("forkserver" if os.name == "posix" else "spawn")
        with ProcessPoolExecutor(jobs, mp_context=ctx, max_tasks_per_child=1) as pool:
            futs = {pool.submit(run_unit, t, s, libraries, tuple(only)): (t, s) for t, s in todo}
            for i, f in enumerate(as_completed(futs)):
                finished(futs[f], f.result(), i)
    results = [r for u in units for r in done[u]]
    meta: dict[str, dict] = {}
    for m in methods(libraries):  # one method key can have one adapter per task family
        for t in m.tasks:
            if t in tasks:
                entry = meta.setdefault(
                    m.key, {"library": m.library, "name": m.name, "config": m.config, "notes": {}, "tasks": []}
                )
                entry["tasks"].append(t)
                if m.note:
                    entry["notes"][t] = m.note
    return {
        "suite_version": suite_version,
        "created": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": versions(libraries),
        "commit": git_commit(),
        "hardware": hardware(),
        "seeds": list(seeds),
        "tasks": {
            t: {
                "family": registry[t].family,
                "description": registry[t].description,
                "primary": registry[t].primary,
                "lower_is_better": registry[t].lower_is_better,
                **({"full_data": True} if registry[t].full_data else {}),
                **({"seed_correlation": registry[t].seed_correlation} if registry[t].seed_correlation else {}),
            }
            for t in tasks
        },
        "methods": meta,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
        "results": results,
    }
