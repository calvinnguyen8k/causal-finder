# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Dataset snapshots: each task's data and truth per seed as files, with SHA-256 checksums.

Layout of a snapshot (one folder per suite version)::

    <task>/seed-<seed>/data.csv.gz    observed data in the canonical layout (plus "split" where scored on
                                      held-out rows)
    <task>/seed-<seed>/truth.json     true effects (ATE, ITT, CACE, model effect) and the discovery target
    <task>/seed-<seed>/rows.csv.gz    per-row truth for CATE and uplift tasks (aligned with data.csv.gz)
    <task>/seed-<seed>/graph.csv      true edges of a discovery task (from, to, type "->" or "--")
    manifest.json                     checksums, tasks, versions
    README.md                         dataset card

Files are byte-for-byte reproducible on one platform: numbers are written with
10 significant digits, and gzip headers carry no time stamp or file name. The
manifest also keeps a *fingerprint* per file (the SHA-256 of the same content
with 6 significant digits, uncompressed), and ``--check`` compares
fingerprints: numpy's vectorised ``exp`` and ``sin`` can differ in the last bit
between CPUs, which changes a 10-digit file now and then but not the
fingerprint, while any real change to a task changes both.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math

import pandas as pd

from . import SEEDS, SUITE_VERSION
from .tasks import TASKS, TaskData, make

FLOAT_FORMAT = "%.10g"
FINGERPRINT_FORMAT = "%.6g"
LICENCE = "CC-BY-4.0"
# Zenodo DOI of each published suite version. An archive's own card predates its DOI (the v1 zip says
# "add the DOI", the v2 zip "not yet archived"); cards built from this checkout carry it.
DOIS = {"v1": "10.5281/zenodo.25471833", "v2": "10.5281/zenodo.25481018"}


def _gz(text: str) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as fh:
        fh.write(text.encode())
    return buf.getvalue()


def _csv(df: pd.DataFrame, fmt: str = FLOAT_FORMAT) -> str:
    return df.to_csv(index=False, float_format=fmt, lineterminator="\n")


def _num(x, fmt: str = FLOAT_FORMAT):
    if isinstance(x, float):
        return None if not math.isfinite(x) else float(fmt % x)
    return x


def files(td: TaskData, fmt: str = FLOAT_FORMAT, compress: bool = True) -> dict[str, bytes]:
    """The snapshot files of one seed of one task, by path relative to the snapshot folder.

    ``fmt`` and ``compress=False`` give the fingerprint's content (same paths)."""
    gz = _gz if compress else str.encode
    base = f"{td.task}/seed-{td.seed}/"
    out = {base + "data.csv.gz": gz(_csv(td.frame, fmt))}
    scalars = {k: _num(v, fmt) for k, v in td.truth.items() if k != "rows"}
    meta = {"task": td.task, "seed": td.seed, "family": td.family, "covariates": td.covariates, "arms": td.arms}
    out[base + "truth.json"] = (json.dumps({**meta, "truth": scalars}, indent=1, sort_keys=True) + "\n").encode()
    if "rows" in td.truth:
        out[base + "rows.csv.gz"] = gz(_csv(td.truth["rows"], fmt))
    if td.graph is not None:
        edges = sorted(
            (str(e.u), str(e.v), "->" if e.mark_v == ">" and e.mark_u == "-" else "--") for e in td.graph.edges
        )
        out[base + "graph.csv"] = _csv(pd.DataFrame(edges, columns=["from", "to", "type"])).encode()
    return out


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def manifest(checksums: dict[str, str], prints: dict[str, str], cf_version: str, seeds=SEEDS) -> dict:
    return {
        "suite_version": SUITE_VERSION,
        "made_with": {"causal-finder": cf_version},
        "licence": LICENCE,
        "float_format": FLOAT_FORMAT,
        "fingerprint": f"SHA-256 of the uncompressed file with numbers written as {FINGERPRINT_FORMAT}",
        "seeds": list(seeds),
        "tasks": {
            t.name: {
                "family": t.family,
                "description": t.description,
                "primary_score": t.primary,
                "lower_is_better": t.lower_is_better,
                "generator": f"benchmarks/suite/cfbench/tasks.py:{t.make.__name__}",
            }
            for t in TASKS.values()
        },
        "sha256": dict(sorted(checksums.items())),
        "fingerprints": dict(sorted(prints.items())),
    }


def build(seeds=SEEDS, tasks=None, write=None) -> tuple[dict[str, str], dict[str, str]]:
    """Checksums and fingerprints of every file; ``write(path, bytes)`` is called for each file when given."""
    sums, prints = {}, {}
    for name in tasks or TASKS:
        for seed in seeds:
            td = make(name, seed)
            for path, b in files(td).items():
                sums[path] = sha256(b)
                if write:
                    write(path, b)
            for path, b in files(td, FINGERPRINT_FORMAT, compress=False).items():
                prints[path] = sha256(b)
    return sums, prints


DATASET_CARD = """\
# causal-finder benchmark suite, {version}

Simulated datasets with known causal truth: {n_tasks} tasks, {n_seeds} seeds each
(seeds {first} to {last}). Made with causal-finder {cf_version} by
`python benchmarks/suite/build.py --version {version}`; regenerating them gives
the same bytes (checked against `manifest.json`).

Licence: {licence} (https://creativecommons.org/licenses/by/4.0/). The code that
makes and scores them is Apache-2.0: https://github.com/calvinnguyen8k/causal-finder.

## Tasks

| task | family | what is estimated | primary score |
|---|---|---|---|
{task_rows}

## Files, per task and seed

- `data.csv.gz`: covariates, treatment `t` (0 = control; CATE task: 0 = none and 1 to 3 the offers in
  `arms` order), outcome `y`. The campaign task also has `arm` (rule or model) and `z` (assigned to the
  campaign; `t` is actual contact). CATE and uplift tasks have `split`: fit on `train`, score on `test`.
- `truth.json`: true effects, covariates and arms.
- `rows.csv.gz` (CATE and uplift): per-row true effects, in the same row order as `data.csv.gz`.
- `graph.csv` (discovery): true edges; the Gaussian task's target is the CPDAG (`--` is undirected).

## How to score

Use `benchmarks/suite/cfbench/scoring.py`, or see `benchmarks/suite/README.md`: ATE tasks by error and
95% interval coverage; CATE by PEHE and policy regret on the test rows; uplift by the Qini of the true
uplift on the test rows (1 = perfect ranking, 0 = random); campaign by the model-effect error and
coverage; discovery by structural Hamming distance. The ATO task (`ato-weak-overlap`, from v2) is scored
like an ATE task against `truth.json`'s `ato`: the effect averaged with weights e (1 - e), e the true
propensity.

## Caveats

The worlds are causal-finder's own simulators. Results on them say how methods behave on these
data-generating processes, not on real data.

## Citation

{citation}
"""


def dataset_card(cf_version: str, seeds=SEEDS) -> str:
    rows = "\n".join(f"| `{t.name}` | {t.family} | {t.description} | {t.primary} |" for t in TASKS.values())
    return DATASET_CARD.format(
        version=SUITE_VERSION,
        n_tasks=len(TASKS),
        n_seeds=len(seeds),
        first=seeds[0],
        last=seeds[-1],
        cf_version=cf_version,
        licence=LICENCE,
        task_rows=rows,
        citation=citation(),
    )


def citation(version: str = SUITE_VERSION) -> str:
    """How to cite a suite version: its Zenodo DOI once published, else the repository."""
    repo = "https://github.com/calvinnguyen8k/causal-finder"
    doi = DOIS.get(version)
    if doi is None:
        return f"causal-finder benchmark suite {version}. {repo}\n(not yet archived on Zenodo)."
    return f"causal-finder benchmark suite {version}. Zenodo. https://doi.org/{doi}\nCode: {repo}"
