# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Errors and warnings raised by causal-finder."""

from __future__ import annotations


class CausalFinderError(Exception):
    """Base class for causal-finder errors."""


class NotIdentified(CausalFinderError):
    """The requested causal quantity is not identified from the given graph."""


class LeakageError(CausalFinderError):
    """A unit-level metric was asked to score rows the model was fitted on."""


class NotFittedError(CausalFinderError):
    """``estimate`` was called before ``fit``."""


class GraphError(CausalFinderError, ValueError):
    """A graph is malformed or of the wrong kind for the operation."""


class CausalFinderWarning(UserWarning):
    """Base class for causal-finder warnings."""


class AssumptionWarning(CausalFinderWarning):
    """An assumption a result relies on looks doubtful."""


class OverlapWarning(AssumptionWarning):
    """Some units have extreme propensity scores or weights."""
