"""Licence headers and NOTICE: every source file is marked, every ported file is listed."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "causal_finder").rglob("*.py"))
DERIVED_CANDIDATES = SOURCES + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "benchmarks").glob("*.py"))


def test_every_source_file_has_an_apache_header():
    missing = [
        p.relative_to(ROOT).as_posix()
        for p in SOURCES
        if "Apache-2.0" not in p.read_text(encoding="utf-8")[:400]
        and "Licensed under the Apache License, Version 2.0" not in p.read_text(encoding="utf-8")[:1500]
    ]
    assert not missing, f"add the licence header to: {missing}"


def test_ported_files_keep_their_attribution_and_are_listed_in_notice():
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    for p in DERIVED_CANDIDATES:
        head = p.read_text(encoding="utf-8")[:1500]
        for origin in ("PyCausalSim", "pgmpy"):
            if f"Derived from {origin}" in head:
                rel = p.relative_to(ROOT).as_posix()
                assert "Modified for causal-finder" in head, f"{rel} must say how it was modified"
                assert rel in notice, f"{rel} is derived from {origin} but is not listed in NOTICE"


def test_licence_files_exist():
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")[:200]
    assert "causal-finder" in (ROOT / "NOTICE").read_text(encoding="utf-8")
