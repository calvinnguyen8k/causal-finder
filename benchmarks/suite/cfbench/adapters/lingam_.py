# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The lingam package's DirectLiNGAM on the non-Gaussian discovery task (reference library)."""

from __future__ import annotations

import lingam
import numpy as np

import causal_finder as cf

from . import Method
from .common import DISCOVERY_NONGAUSSIAN

LIB = "lingam"


def _direct(td, seed):
    names = list(td.frame.columns)
    B = lingam.DirectLiNGAM().fit(td.frame.to_numpy(float)).adjacency_matrix_  # B[i, j] != 0: j -> i
    edges = [(names[j], names[i], "->") for i, j in zip(*np.nonzero(B), strict=True)]
    return {"graph": cf.DAG(names, edges) if hasattr(cf, "DAG") else cf.Graph(names, edges)}


METHODS = [Method(LIB, "DirectLiNGAM", "default", DISCOVERY_NONGAUSSIAN, _direct)]
