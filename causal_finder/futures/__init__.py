# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Futures: scenarios over time, fitted or declared, with backtests (docs/design.md, Sections 4.5 and Phase 5).

- :class:`TemporalSCM`: a declared temporal model (equations, parameter
  priors, levers, declared mechanisms with valid ranges, structural rules),
  run under :class:`~causal_finder.core.query.Scenario` plans with common
  random numbers. Ported from PyCausalSim's futures engine (see NOTICE).
- :class:`ScenarioSimulator`: a linear temporal model fitted to a panel of
  history, forecasting scenarios with parameter and noise uncertainty.
- :func:`rolling_origin`, :func:`backtest`: backtests; the rolling one
  refits at each origin on pre-origin rows only.
- :class:`ScenarioResult`: trajectories per draw, intervals and paired contrasts.
- :class:`DRPolicyLearner`, :class:`PolicyTree`: policies that give each unit
  one arm, under an average budget and per-arm shares
  (:class:`~causal_finder.core.query.Policy` queries).
- :func:`evaluate_policies`: doubly robust values of fixed policies on
  held-out rows, with intervals and paired differences.

See docs/futures.md and docs/policy.md.
"""

from .backtest import BacktestResult, backtest, rolling_backtest, rolling_origin
from .mechanism import MechanismPrior, OutOfSupport, SupportReport
from .policy import (
    Assignment,
    DRPolicyLearner,
    PolicyEvaluation,
    PolicyResult,
    PolicyRule,
    PolicyTree,
    evaluate_policies,
    solve_assignment,
)
from .result import ScenarioResult
from .simulator import ScenarioSimulator
from .structural import StructuralIntervention, StructuralRule
from .temporal import Context, TemporalSCM

__all__ = [
    "backtest",
    "rolling_backtest",
    "rolling_origin",
    "BacktestResult",
    "TemporalSCM",
    "Context",
    "ScenarioResult",
    "ScenarioSimulator",
    "MechanismPrior",
    "SupportReport",
    "OutOfSupport",
    "StructuralIntervention",
    "StructuralRule",
    "DRPolicyLearner",
    "PolicyTree",
    "PolicyResult",
    "PolicyRule",
    "PolicyEvaluation",
    "evaluate_policies",
    "solve_assignment",
    "Assignment",
]
