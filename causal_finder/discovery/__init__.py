# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Causal discovery: learn a graph from data.

Every discoverer follows ``Method(config).fit(data).estimate()`` and returns a
:class:`~causal_finder.core.result.GraphResult` whose ``represents`` says what
the graph stands for:

============== ============ ==================================================
Method         Returns      Identifies the true graph when
============== ============ ==================================================
PC             CPDAG        faithfulness + a CI test that suits the data
GES            CPDAG        a consistent, score-equivalent score (BIC, BDeu)
Hybrid         CPDAG        both of the above (stricter about edges)
DirectLiNGAM   DAG          linear relations, independent non-Gaussian noise
ICALiNGAM      DAG          as DirectLiNGAM; ICA may stop at a local optimum
NOTEARS        DAG          heuristic; directions need comparable noise scales
VARLiNGAM      TimeGraph    linear VAR with non-Gaussian noise, right lag length
Granger        TimeGraph    no hidden common causes, no within-step effects
============== ============ ==================================================

All of them assume no hidden common causes of the measured variables. See
docs/discovery.md for the failure modes and the benchmark.
"""

from ._common import Knowledge
from .ci_tests import CITest, FisherZ, GSquared, MixedLRT
from .ensemble import BootstrapEnsemble
from .ges import GES, Hybrid
from .granger import Granger
from .lingam import DirectLiNGAM, ICALiNGAM, VARLiNGAM
from .notears import NOTEARS
from .pc import PC
from .scores import BDeu, GaussianBIC, MixedBIC, Score

__all__ = [
    "PC",
    "GES",
    "Hybrid",
    "DirectLiNGAM",
    "ICALiNGAM",
    "VARLiNGAM",
    "NOTEARS",
    "Granger",
    "BootstrapEnsemble",
    "Knowledge",
    "CITest",
    "FisherZ",
    "GSquared",
    "MixedLRT",
    "Score",
    "GaussianBIC",
    "BDeu",
    "MixedBIC",
]
