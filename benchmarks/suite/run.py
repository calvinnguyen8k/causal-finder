# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Run the benchmark suite and write the results and the leaderboard.

    python benchmarks/suite/run.py                                  # every task, seed and installed library
    python benchmarks/suite/run.py --tasks ate-weak-overlap --seeds 2 --libraries cf,econml
    python benchmarks/suite/run.py --leaderboard-only results.json  # regenerate LEADERBOARD.md

Results go to ``benchmarks/results/suite/<suite version>/<causal-finder version>+<commit>.json`` and
``LEADERBOARD.md`` next to it, unless ``--out`` says otherwise.
"""

from __future__ import annotations

import os

# one thread per method, set before numpy and scikit-learn load
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cfbench import SEEDS, SUITE_VERSION  # noqa: E402
from cfbench.adapters import LIBRARIES  # noqa: E402
from cfbench.leaderboard import to_markdown  # noqa: E402
from cfbench.runner import run  # noqa: E402
from cfbench.tasks import TASKS  # noqa: E402

ALIASES = {"cf": "causal-finder", "causallearn": "causal-learn"}
IMPORT_NAME = {"causal-finder": "causal_finder", "causal-learn": "causallearn"}
ROOT = Path(__file__).resolve().parents[2]


def _installed(lib: str) -> bool:
    return importlib.util.find_spec(IMPORT_NAME.get(lib, lib)) is not None


def dump(doc: dict) -> str:
    """JSON with one line per run, so diffs and file sizes stay small."""
    head = {k: v for k, v in doc.items() if k != "results"}
    rows = ",\n".join("  " + json.dumps(r) for r in doc["results"])
    return json.dumps(head, indent=1)[:-2] + ',\n "results": [\n' + rows + "\n ]\n}\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all", help="comma-separated task names, or all")
    ap.add_argument(
        "--libraries",
        default="installed",
        help="comma-separated (cf, econml, causalml, dowhy, causal-learn, lingam), all, or installed",
    )
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="use the first N frozen seeds")
    ap.add_argument("--methods", default="", help="comma-separated method keys library/name/config (default all)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes (each runs one task and seed)")
    ap.add_argument("--out", type=Path, help="results JSON path")
    ap.add_argument("--fail-on-error", action="store_true", help="exit with status 1 if any run failed")
    ap.add_argument("--leaderboard-only", type=Path, metavar="RESULTS", help="only regenerate LEADERBOARD.md")
    a = ap.parse_args(argv)

    if a.leaderboard_only:
        doc = json.loads(a.leaderboard_only.read_text())
        (a.leaderboard_only.parent / "LEADERBOARD.md").write_text(to_markdown(doc))
        return 0

    tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
    unknown = set(tasks) - set(TASKS)
    if unknown:
        ap.error(f"unknown tasks {sorted(unknown)}; known: {list(TASKS)}")
    if a.libraries in ("all", "installed"):
        libs = [lib for lib in LIBRARIES if a.libraries == "all" or _installed(lib)]
    else:
        libs = [ALIASES.get(x, x) for x in a.libraries.split(",")]
    if not 1 <= a.seeds <= len(SEEDS):
        ap.error(f"--seeds must be between 1 and {len(SEEDS)}")
    only = tuple(x for x in a.methods.split(",") if x)

    def progress(i, n, task, seed):
        print(f"[{i}/{n}] {task} seed {seed}", file=sys.stderr, flush=True)

    doc = run(tasks, SEEDS[: a.seeds], libs, jobs=a.jobs, only=only, progress=progress)
    name = doc["versions"]["causal-finder"] + (f"+{doc['commit']}" if doc.get("commit") else "")
    out = a.out or ROOT / "benchmarks" / "results" / "suite" / SUITE_VERSION / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump(doc))
    (out.parent / "LEADERBOARD.md").write_text(to_markdown(doc))
    failed = sum(r["status"] != "ok" for r in doc["results"])
    print(f"{len(doc['results'])} runs, {failed} failed, {doc['wall_clock_seconds']} s; wrote {out}", file=sys.stderr)
    return 1 if failed and a.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
