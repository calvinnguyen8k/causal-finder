# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Experiments: designs with randomised assignment, and their estimators (docs/design.md, Section 10)."""

from ..core.campaign import FactorialCampaign
from .ab import ABResult, ABTest, Metric, Ratio
from .campaign import CampaignEstimator, CampaignResult
from .cuped import CupedResult, cuped
from .monitor import MonitorResult
from .power import CampaignPlan, PowerResult, power, power_curve, simulate_plan
from .report import CampaignReport, ReportSection, report

__all__ = [
    "ABTest",
    "ABResult",
    "MonitorResult",
    "Metric",
    "Ratio",
    "FactorialCampaign",
    "CampaignEstimator",
    "CampaignResult",
    "CampaignPlan",
    "PowerResult",
    "power",
    "power_curve",
    "simulate_plan",
    "cuped",
    "CupedResult",
    "report",
    "CampaignReport",
    "ReportSection",
]
