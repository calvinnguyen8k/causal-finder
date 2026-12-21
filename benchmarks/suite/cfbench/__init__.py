# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""causal-finder benchmark suite (docs/design.md, Section 9.1).

Named, versioned tasks with frozen seeds (``tasks``), adapters that run
causal-finder and reference libraries on them (``adapters``), scoring against
known truth (``scoring``), and dataset snapshots (``snapshot``). Not part of
the installed package: library code never imports it.
"""

# v2 (2026-12-21) = every v1 task, unchanged, plus ato-weak-overlap. v1 stays reproducible from
# causal-finder 0.2.0 (manifest-v1.json; Zenodo 10.5281/zenodo.25471833). v2 on Zenodo: 10.5281/zenodo.25481018.
SUITE_VERSION = "v2"
SEEDS = tuple(range(1000, 1050))
