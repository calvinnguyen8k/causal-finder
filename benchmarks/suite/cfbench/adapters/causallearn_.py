# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""causal-learn's PC and GES on the suite's discovery tasks (reference library; ``reference`` extra)."""

from __future__ import annotations

import contextlib
import io

import numpy as np
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges

import causal_finder as cf

from . import Method
from .common import DISCOVERY_GAUSSIAN

LIB = "causal-learn"


def from_causallearn(G: np.ndarray, names: list) -> cf.Graph:
    """causal-learn's endpoint matrix (G[i, j] = -1 and G[j, i] = 1 means i -> j) as a Graph."""
    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = G[i, j], G[j, i]
            if a == -1 and b == 1:
                edges.append((names[i], names[j], "->"))
            elif a == 1 and b == -1:
                edges.append((names[j], names[i], "->"))
            elif a == -1 and b == -1:
                edges.append((names[i], names[j], "--"))
            elif a != 0 or b != 0:
                edges.append((names[i], names[j], "<->"))
    return cf.Graph(names, edges)


def _pc(td, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        cg = pc(td.frame.to_numpy(float), 0.05, "fisherz", show_progress=False)
    return {"graph": from_causallearn(cg.G.graph, list(td.frame.columns))}


def _ges(td, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        r = ges(td.frame.to_numpy(float), score_func="local_score_BIC")
    return {"graph": from_causallearn(r["G"].graph, list(td.frame.columns))}


METHODS = [
    Method(LIB, "pc", "default", DISCOVERY_GAUSSIAN, _pc),
    Method(LIB, "ges", "default", DISCOVERY_GAUSSIAN, _ges),
]
