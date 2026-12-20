# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""causal-finder benchmark suite (docs/design.md, Section 9.1).

Named, versioned tasks with frozen seeds (``tasks``), adapters that run
causal-finder and reference libraries on them (``adapters``), scoring against
known truth (``scoring``), and dataset snapshots (``snapshot``). Not part of
the installed package: library code never imports it.
"""

SUITE_VERSION = "v1"
SEEDS = tuple(range(1000, 1050))
