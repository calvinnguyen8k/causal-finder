# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Core types: variables, data, graphs, identification, queries, results and the method interface."""

from .base import CausalMethod, Discoverer, Estimator
from .campaign import FactorialCampaign
from .data import CausalData
from .exceptions import (
    AssumptionWarning,
    CausalFinderError,
    CausalFinderWarning,
    GraphError,
    LeakageError,
    NotFittedError,
    NotIdentified,
    OverlapWarning,
)
from .graph import ADMG, DAG, PDAG, Edge, Graph, TimeGraph
from .identify import Identification, identify, is_frontdoor, is_valid_adjustment
from .parallel import (
    Backend,
    JoblibBackend,
    SequentialBackend,
    SparkBackend,
    get_backend,
    parallel_backend,
    parallel_map,
    set_backend,
)
from .query import (
    ATC,
    ATE,
    ATT,
    CATE,
    ITE,
    CampaignEffects,
    Counterfactual,
    NetworkEffects,
    Policy,
    ProbabilityOfCausation,
    Query,
    Ramp,
    Scenario,
    Structure,
    SurvivalEffect,
    Uplift,
)
from .random import check_random_state
from .result import (
    Assumption,
    CATEResult,
    Check,
    CounterfactualResult,
    Diagnostics,
    EffectResult,
    GraphResult,
    Provenance,
    Result,
    Status,
    Uncertainty,
    check_no_leakage,
)
from .variables import VariableSpec, VarKind

__all__ = [name for name in dir() if not name.startswith("_")]
