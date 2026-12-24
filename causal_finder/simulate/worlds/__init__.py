# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Synthetic banking worlds with known truth. All are invented; none uses real bank data.

- :func:`churn`: does a retention offer stop customers leaving the bank
  (churn), measured yes/no and as time to churn?
- :func:`nba_nbo`: next best offer (NBO, the product-offer case of next best
  action, NBA): which of several offers, or none, should each customer get?
- :func:`campaign_2x2`: a campaign test with holdouts, comparing customers
  picked by a business rule with customers picked by a model.
- :func:`ab_test`: a plain A/B test of one or more variants, with rates,
  counts, amounts and a ratio.
"""

from .ab_test import ABDataset, ABTruth, ab_test
from .campaign import CampaignDataset, CampaignTruth, campaign_2x2
from .churn import churn, churn_scm
from .nba_nbo import OFFERS as NBA_OFFERS
from .nba_nbo import expected_outcomes as nba_expected_outcomes
from .nba_nbo import nba_nbo, nba_scm

__all__ = [
    "churn",
    "churn_scm",
    "nba_nbo",
    "nba_scm",
    "nba_expected_outcomes",
    "NBA_OFFERS",
    "campaign_2x2",
    "CampaignDataset",
    "CampaignTruth",
    "ab_test",
    "ABDataset",
    "ABTruth",
]
