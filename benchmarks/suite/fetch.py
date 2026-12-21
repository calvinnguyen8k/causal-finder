# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Download the real-data track's datasets from their sources and verify their checksums.

    python benchmarks/suite/fetch.py                     # every default source (about 20 MB)
    python benchmarks/suite/fetch.py --sources lalonde,sachs
    python benchmarks/suite/fetch.py --list              # sources, sizes, licences, citations

Files go to ``benchmarks/suite/data/real/<source>/`` (git-ignored; ``CFBENCH_REAL_DATA`` overrides the
folder). Nothing is redistributed: each file comes from its source and must match the SHA-256 committed in
``cfbench/real/sources.py``. Read each dataset's terms (``--list``) before you use it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cfbench.real.sources import DATA_DIR, SOURCES, fetch, is_fetched  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="default", help="comma-separated source names, or default")
    ap.add_argument("--force", action="store_true", help="download again even if a verified copy exists")
    ap.add_argument("--list", action="store_true", help="list the sources and exit")
    a = ap.parse_args(argv)

    if a.list:
        for s in SOURCES.values():
            state = "fetched" if is_fetched(s.name) else "not fetched"
            print(f"{s.name} ({s.size / 1e6:.1f} MB, {state}{', opt-in' if s.optional else ''}): {s.title}")
            print(f"  licence: {s.licence}\n  cite: {s.citation}\n  source: {s.homepage}")
        return 0
    names = [s.name for s in SOURCES.values() if not s.optional] if a.sources == "default" else a.sources.split(",")
    unknown = set(names) - set(SOURCES)
    if unknown:
        ap.error(f"unknown sources {sorted(unknown)}; known: {list(SOURCES)}")
    for n in names:
        s = SOURCES[n]
        print(f"{n}: {s.licence}", file=sys.stderr)
        fetch(n, force=a.force, log=lambda msg: print("  " + msg, file=sys.stderr))
        print(f"  verified in {DATA_DIR / n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
