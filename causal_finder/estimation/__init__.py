# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Effect estimation: average effects of a treatment, with diagnostics.

- ``DifferenceInMeans``: randomised treatment; no models.
- ``RegressionAdjustment``: least squares per arm; right if the outcome is
  linear within each arm, or under randomisation.
- ``IPW``: propensity model; right if that model is.
- ``AIPW``: outcome model per arm and propensity model, cross-fitted;
  consistent if either is right, valid intervals when both are learned well.
- ``DML(model="irm")``: the same score as AIPW.
- ``DML(model="plr")``: partially linear model for binary, multi-arm or
  continuous treatments; the ATE only if the effect is constant.

The first five answer the ATE, ATT and ATC.

Heterogeneous effects (``Uplift`` and ``CATE`` queries): ``SLearner``,
``TLearner``, ``XLearner``, ``RLearner`` and ``DRLearner``, for every arm
against a control arm.

Time to event (``SurvivalEffect`` queries, with censoring):
``KaplanMeierEffect``, ``SurvivalIPW`` and ``SurvivalAIPW``.

Instrumental variables: ``TwoStageLS`` and ``Wald`` (the compliers' effect
for a binary instrument), with Anderson-Rubin intervals for weak instruments.

The backdoor estimators need no unmeasured confounding given the adjustment
set (``DifferenceInMeans`` needs randomisation); the instrumental-variable
estimators need a valid instrument instead. Pass ``graph=`` to ``fit``
to have the adjustment set chosen by :func:`causal_finder.identify`.
See docs/estimation.md.
"""

from .ate import AIPW, IPW, DifferenceInMeans, RegressionAdjustment, aipw_score, ipw_score
from .calibration import CalibrationReport, cate_calibration
from .cate import DRLearner, RLearner, SLearner, TLearner, XLearner
from .dml import DML, plr_score
from .iv import ARSet, TwoStageLS, Wald, anderson_rubin
from .nuisance import make_model
from .survival import KaplanMeierEffect, SurvivalAIPW, SurvivalCurve, SurvivalIPW, kaplan_meier

__all__ = [
    "DifferenceInMeans",
    "RegressionAdjustment",
    "IPW",
    "AIPW",
    "DML",
    "SLearner",
    "TLearner",
    "XLearner",
    "RLearner",
    "DRLearner",
    "KaplanMeierEffect",
    "SurvivalIPW",
    "SurvivalAIPW",
    "kaplan_meier",
    "SurvivalCurve",
    "TwoStageLS",
    "Wald",
    "anderson_rubin",
    "ARSet",
    "cate_calibration",
    "CalibrationReport",
    "aipw_score",
    "ipw_score",
    "plr_score",
    "make_model",
]
