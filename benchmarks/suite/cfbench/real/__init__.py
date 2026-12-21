# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The real-data track of the benchmark suite (docs/design.md, Section 9.2).

Public datasets whose answer is known some other way: from a randomised
experiment on the same people (LaLonde, Hillstrom), from a simulated outcome
on real covariates (IHDP), or from a reference graph (Sachs). The data are
downloaded from their sources and checked against committed checksums
(``sources``), never bundled. Versioned separately from the simulated suite:
``r1`` sits next to ``v1`` and ``v2``, which stay frozen.
"""

TRACK_VERSION = "r1"
