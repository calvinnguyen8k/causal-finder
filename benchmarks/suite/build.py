# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Write the suite's dataset snapshot (CSV.gz per task and seed, manifest, dataset card), or check it.

    python benchmarks/suite/build.py --version v1                 # write benchmarks/suite/data/v1/
    python benchmarks/suite/build.py --version v1 --archive       # also cfbench-v1.zip, for Zenodo
    python benchmarks/suite/build.py --version v1 --check         # regenerate, compare with manifest-v1.json
    python benchmarks/suite/build.py --version v1 --update-manifest  # after a deliberate change (new version!)
    python benchmarks/suite/build.py --version r1 --archive       # real-data track: indices only (run fetch.py)

The data are not committed (too large for git); the checksums are, in ``manifest-v1.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cfbench import SEEDS, SUITE_VERSION  # noqa: E402
from cfbench.real import TRACK_VERSION  # noqa: E402
from cfbench.snapshot import build, dataset_card, manifest  # noqa: E402

import causal_finder as cf  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=SUITE_VERSION, help="suite version (only the current one can be built)")
    ap.add_argument("--out", type=Path, help="output folder (default benchmarks/suite/data/<version>)")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="first N seeds (for a quick look)")
    ap.add_argument("--check", action="store_true", help="compare with the committed manifest; write nothing")
    ap.add_argument("--update-manifest", action="store_true", help="rewrite the committed manifest")
    ap.add_argument("--archive", action="store_true", help="also write a zip of the folder")
    a = ap.parse_args(argv)
    if a.version == TRACK_VERSION:
        return build_real(a)
    if a.version != SUITE_VERSION:
        ap.error(f"this checkout builds suite {SUITE_VERSION}; check out the release that made {a.version}")
    seeds = SEEDS[: a.seeds]
    committed = HERE / f"manifest-{SUITE_VERSION}.json"

    if a.check:
        want = json.loads(committed.read_text())["fingerprints"]
        _, got = build(seeds)
        bad = sorted(p for p, h in got.items() if want.get(p) != h)
        for p in bad[:20]:
            print(f"differs: {p}", file=sys.stderr)
        print(f"{len(got) - len(bad)} of {len(got)} files match the manifest's fingerprints", file=sys.stderr)
        return 1 if bad else 0

    out = a.out or HERE / "data" / SUITE_VERSION

    def write(path: str, b: bytes) -> None:
        p = out / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)

    sums, prints = build(seeds, write=write)
    man = manifest(sums, prints, cf.__version__, seeds)
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (out / "README.md").write_text(dataset_card(cf.__version__, seeds))
    if a.update_manifest:
        if len(seeds) != len(SEEDS):
            ap.error("--update-manifest needs every seed")
        committed.write_text(json.dumps(man, indent=1) + "\n")
    if a.archive:
        shutil.make_archive(str(out.parent / f"cfbench-{SUITE_VERSION}"), "zip", out.parent, out.name)
    print(f"wrote {len(sums)} files to {out}", file=sys.stderr)
    return 0


def build_real(a) -> int:
    """The real-data track: row indices, benchmark values and source checksums; never the data themselves."""
    from cfbench.real import snapshot as rs

    seeds = SEEDS[: a.seeds]
    committed = HERE / f"manifest-{TRACK_VERSION}.json"
    if a.check:
        want = json.loads(committed.read_text())["sha256"]
        got = rs.build(seeds)
        bad = sorted(p for p, h in got.items() if want.get(p) != h)
        for p in bad[:20]:
            print(f"differs: {p}", file=sys.stderr)
        print(f"{len(got) - len(bad)} of {len(got)} files match the manifest", file=sys.stderr)
        return 1 if bad else 0
    out = a.out or HERE / "data" / TRACK_VERSION
    if out.exists():
        shutil.rmtree(out)

    def write(path: str, b: bytes) -> None:
        p = out / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)

    sums = rs.build(seeds, write=write)
    write("sources.json", rs.sources_json().encode())
    man = rs.manifest(sums, cf.__version__, seeds)
    write("manifest.json", (json.dumps(man, indent=1) + "\n").encode())
    write("README.md", rs.dataset_card(cf.__version__, seeds).encode())
    if a.update_manifest:
        if len(seeds) != len(SEEDS):
            raise SystemExit("--update-manifest needs every seed")
        committed.write_text(json.dumps(man, indent=1) + "\n")
    if a.archive:
        shutil.make_archive(str(out.parent / f"cfbench-{TRACK_VERSION}"), "zip", out.parent, out.name)
    print(f"wrote {len(sums) + 3} files to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
