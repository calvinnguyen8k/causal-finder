# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Counterfactuals: what would have happened to these units under another action (docs/design.md, Section 4.4).

- :class:`FittedSCM`: unit-level counterfactuals by abduction, action and
  prediction in a structural causal model learned from data. Points for
  additive-noise continuous variables; bounds, or probabilities under an
  asserted noise model, for binary and categorical ones.
- :class:`PNSBounds`: Tian-Pearl bounds on the probabilities of causation
  (necessity and sufficiency, necessity, sufficiency) for a binary treatment
  and outcome, from experimental (or adjusted) and observational quantities.
- :class:`ConformalITE`: intervals for individual treatment effects with
  finite-sample coverage (weighted split conformal, Lei and Candes 2021).

See docs/counterfactuals.md.
"""

from .bounds import PNSBounds
from .conformal import ConformalITE, weighted_conformal_quantile
from .fitted_scm import FittedSCM

__all__ = ["FittedSCM", "PNSBounds", "ConformalITE", "weighted_conformal_quantile"]
