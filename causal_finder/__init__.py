# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""causal-finder: find causes, measure effects, simulate what's next.

>>> import causal_finder as cf
>>> ds = cf.simulate.worlds.churn(n=2_000, random_state=0)
>>> round(ds.truth.answer(cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))), 2) < 0
True
"""

from . import (
    agents,
    counterfactual,
    discovery,
    estimation,
    evaluate,
    experiments,
    futures,
    simulate,
    tracking,
    validate,
)
from ._version import __version__
from .core import *  # noqa: F403
from .core import __all__ as _core_all

__all__ = [
    "__version__",
    "simulate",
    "discovery",
    "estimation",
    "validate",
    "evaluate",
    "experiments",
    "counterfactual",
    "futures",
    "agents",
    "tracking",
    *_core_all,
]
