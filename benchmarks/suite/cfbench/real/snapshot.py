# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The real-data track's index snapshot: what is ours to publish, without any third-party data.

Layout (one folder, ``r1``)::

    <task>/seed-<seed>/rows.csv.gz   which rows of the source files the seed uses ("file" and "row" for
                                     LaLonde; "row" of the Hillstrom or Sachs file; plus "split" where
                                     scored on held-out rows). IHDP needs none: seed s is realisation
                                     s - 999, and its split ships with the files.
    <task>/seed-<seed>/truth.json    the benchmark values (experimental ATT and its SE, the randomised
                                     ATE, ...) and, for Sachs, the reference graphs
    sources.json                     every source file: URL, SHA-256, size, licence, citation
    manifest.json                    SHA-256 of every file above
    README.md                        dataset card

With the source files (``fetch.py``) and these indices, anyone can rebuild every seed of every task
without causal-finder. The card's licence (CC-BY-4.0) covers these files only.
"""

from __future__ import annotations

import json

import pandas as pd

from ..snapshot import _csv, _gz, _num, sha256
from . import TRACK_VERSION, sources
from .tasks import IHDP_FIRST_SEED, REAL_TASKS

LICENCE = "CC-BY-4.0"


def _graph_csv(g) -> str:
    rows = sorted((str(e.u), str(e.v), e.type) for e in g.edges)
    return _csv(pd.DataFrame(rows, columns=["from", "to", "type"]))


def files(td) -> dict[str, bytes]:
    base = f"{td.task}/seed-{td.seed}/"
    out = {}
    truth = {}
    for k, v in td.truth.items():
        if k == "source_rows":
            out[base + "rows.csv.gz"] = _gz(_csv(v))
        elif k == "graph_alt":
            out[base + "graph-groundtruth.csv"] = _graph_csv(v).encode()
        elif k == "rows":  # IHDP's per-row truth comes with the source files
            continue
        elif k == "two_way_pairs":
            truth[k] = [list(p) for p in v]
        else:
            truth[k] = _num(v)
    if td.task.startswith("ihdp-"):
        truth["realisation"] = td.seed - IHDP_FIRST_SEED + 1
    if td.graph is not None:
        out[base + "graph-consensus.csv"] = _graph_csv(td.graph).encode()
    out[base + "truth.json"] = (json.dumps(truth, indent=1, sort_keys=True) + "\n").encode()
    return out


def seeds_of(task: str, seeds) -> tuple[int, ...]:
    return ((0,) if REAL_TASKS[task].full_data else ()) + tuple(seeds)


def build(seeds, tasks=None, write=None) -> dict[str, str]:
    """SHA-256 of every index file, writing each through ``write(path, bytes)`` if given."""
    sums = {}
    for task in tasks or REAL_TASKS:
        for seed in seeds_of(task, seeds):
            for path, b in files(REAL_TASKS[task].make(seed)).items():
                sums[path] = sha256(b)
                if write:
                    write(path, b)
    return sums


def sources_json() -> str:
    doc = {
        s.name: {
            "title": s.title,
            "licence": s.licence,
            "citation": s.citation,
            "homepage": s.homepage,
            "optional": s.optional,
            "files": [{"name": f.name, "url": f.url, "sha256": f.sha256, "bytes": f.bytes} for f in s.files],
        }
        for s in sources.SOURCES.values()
    }
    return json.dumps(doc, indent=1) + "\n"


def manifest(checksums: dict[str, str], cf_version: str, seeds) -> dict:
    return {
        "track": TRACK_VERSION,
        "made_with": {"causal-finder": cf_version},
        "seeds": list(seeds),
        "tasks": {t: REAL_TASKS[t].description for t in REAL_TASKS},
        "licence": LICENCE + " (these index files only; each source dataset keeps its own terms, sources.json)",
        "sha256": dict(sorted(checksums.items())),
    }


def dataset_card(cf_version: str, seeds) -> str:
    rows = "\n".join(f"| `{t}` | {REAL_TASKS[t].description} |" for t in REAL_TASKS)
    srcs = "\n".join(
        f"- **{s.name}**: {s.title}. Licence: {s.licence} Cite: {s.citation} Source: {s.homepage}"
        for s in sources.SOURCES.values()
    )
    return f"""# cfbench {TRACK_VERSION}: the real-data track of the causal-finder benchmark suite (indices)

This archive holds **no third-party data**. It holds, for every task and seed of the real-data track, which
rows of the public source datasets the seed uses, the benchmark values each task is scored against, and the
checksums of the source files. Download the sources with `python benchmarks/suite/fetch.py` (causal-finder
repository) or from the URLs in `sources.json`, check their SHA-256, then select the rows listed here.

Made with causal-finder {cf_version}; seeds {seeds[0]} to {seeds[-1]}, plus seed 0 (the full dataset) for
the LaLonde and Sachs tasks. Design and caveats: docs/design.md, Section 9.2, of the causal-finder repository.

| Task | Description |
|---|---|
{rows}

## Sources

{srcs}

## Licence

These index files: {LICENCE}. Each source dataset keeps its own terms; this archive does not redistribute
any of them.
"""
