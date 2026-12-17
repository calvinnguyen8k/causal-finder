# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Agents and networks: randomised designs, exposure mappings and network-effect estimators.

(docs/design.md, Section 4.7 and Phase 6.)

- Designs: :class:`Bernoulli`, :class:`CompleteRandomization`,
  :class:`ClusterRandomization`, :class:`TwoStageSaturation`. A drawn
  assignment is read-only.
- Exposure mappings: :class:`NeighbourCount`,
  :class:`FractionTreatedNeighbours`, :class:`AnyTreatedNeighbour`.
- Estimators of direct, spillover, total and overall effects
  (``NetworkEffects`` queries): :class:`HajekExposure` (design-based) and
  :class:`ExposureRegression` (model-based), with standard errors that
  allow for dependence between neighbouring units.
- Dynamics: :class:`NetworkDynamics` runs agent update rules over steps
  with the treatment frozen, and computes exact effects even with
  contagion; :func:`contagion_world` is a ready-made example.
- Networks: re-exported from :mod:`causal_finder.simulate.networks`
  (all undirected).

See docs/agents.md.
"""

from ..simulate.networks import barabasi_albert, erdos_renyi, grid, stochastic_block, watts_strogatz
from .designs import (
    Assignment,
    Bernoulli,
    ClusterRandomization,
    CompleteRandomization,
    Design,
    ExposureTable,
    TwoStageSaturation,
)
from .dynamics import Context, NetworkDynamics, TreatmentWriteError, contagion_world
from .estimators import ExposureRegression, HajekExposure, NetworkEffectsResult, dependency_matrix
from .exposure import AnyTreatedNeighbour, ExposureMapping, FractionTreatedNeighbours, NeighbourCount

__all__ = [
    "Design",
    "Bernoulli",
    "CompleteRandomization",
    "ClusterRandomization",
    "TwoStageSaturation",
    "Assignment",
    "ExposureTable",
    "ExposureMapping",
    "NeighbourCount",
    "FractionTreatedNeighbours",
    "AnyTreatedNeighbour",
    "HajekExposure",
    "ExposureRegression",
    "NetworkEffectsResult",
    "dependency_matrix",
    "NetworkDynamics",
    "Context",
    "TreatmentWriteError",
    "contagion_world",
    "erdos_renyi",
    "watts_strogatz",
    "barabasi_albert",
    "grid",
    "stochastic_block",
]
