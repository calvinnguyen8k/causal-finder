# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Validation: overlap and balance diagnostics, coverage studies, sensitivity analysis, refutation tests and
adjusted p-values."""

from .balance import balance_check, standardized_mean_differences
from .coverage import CoverageStudy, binomial_band, coverage_study
from .multiplicity import adjust
from .overlap import effective_sample_size, overlap_checks, overlap_population_check, overlap_weights
from .refute import Refutation, data_subset, placebo_outcome, placebo_treatment, random_common_cause, refute
from .sensitivity import (
    ScoreElements,
    Sensitivity,
    benchmark_strength,
    confounding_strength,
    e_value,
    linear_sensitivity,
    omitted_variable_bounds,
    ovb_bias,
    robustness_value,
)

__all__ = [
    "adjust",
    "balance_check",
    "standardized_mean_differences",
    "effective_sample_size",
    "overlap_checks",
    "overlap_weights",
    "overlap_population_check",
    "coverage_study",
    "CoverageStudy",
    "binomial_band",
    "linear_sensitivity",
    "omitted_variable_bounds",
    "benchmark_strength",
    "confounding_strength",
    "robustness_value",
    "ovb_bias",
    "e_value",
    "Sensitivity",
    "ScoreElements",
    "refute",
    "placebo_treatment",
    "placebo_outcome",
    "random_common_cause",
    "data_subset",
    "Refutation",
]
