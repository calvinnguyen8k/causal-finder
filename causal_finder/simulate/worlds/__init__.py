# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Synthetic worlds with known truth. All are invented; none uses real bank data."""

from .campaign import CampaignDataset, CampaignTruth, campaign_2x2
from .churn import churn, churn_scm
from .nba_nbo import nba_nbo, nba_scm

__all__ = ["churn", "churn_scm", "nba_nbo", "nba_scm", "campaign_2x2", "CampaignDataset", "CampaignTruth"]
