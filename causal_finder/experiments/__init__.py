# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Experiments: designs with randomised assignment, and their estimators (docs/design.md, Section 10)."""

from ..core.campaign import FactorialCampaign
from .campaign import CampaignEstimator, CampaignResult

__all__ = ["FactorialCampaign", "CampaignEstimator", "CampaignResult"]
