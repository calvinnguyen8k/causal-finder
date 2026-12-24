# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Adjusting p-values when many effects are tested at once.

With ten independent tests at 5% and no effect anywhere, at least one looks
like a finding 40% of the time. Two kinds of protection:

- **Any false finding** (family-wise error rate): ``"holm"`` (Holm, 1979) and
  the plainer ``"bonferroni"``. For the few effects a decision rests on.
- **Share of false findings** among those reported (false discovery rate):
  ``"bh"`` (Benjamini and Hochberg, 1995), for independent or positively
  related tests, and ``"by"`` (Benjamini and Yekutieli, 2001), for any
  dependence. For exploring many effects.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

METHODS = ("holm", "bonferroni", "bh", "by")


def adjust(p_values: Any, method: str = "holm") -> Any:
    """Adjusted p-values: an effect is a finding at level ``alpha`` when its adjusted p-value is at most ``alpha``.

    Parameters
    ----------
    p_values : Series or array-like
        One p-value per effect tested, all of them, not only the small ones.
        A missing value stays missing but counts as a test.
    method : "holm", "bonferroni", "bh" or "by"
        See the module's description.

    Returns
    -------
    Series (with the input's index) or array
    """
    if method not in METHODS:
        raise ValueError(f"method is one of {', '.join(METHODS)}")
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values is a one-dimensional list of p-values")
    known = ~np.isnan(p)
    if ((p[known] < 0) | (p[known] > 1)).any():
        raise ValueError("p-values lie between 0 and 1")
    m = len(p)
    order = np.argsort(np.where(known, p, 1.0), kind="stable")
    s = np.where(known, p, 1.0)[order]
    rank = np.arange(1, m + 1)
    if method == "bonferroni":
        adjusted = m * s
    elif method == "holm":
        adjusted = np.maximum.accumulate((m - rank + 1) * s)
    else:
        factor = np.sum(1 / rank) if method == "by" else 1.0
        adjusted = np.minimum.accumulate((factor * m * s / rank)[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    out[~known] = np.nan
    return pd.Series(out, index=p_values.index, name=p_values.name) if isinstance(p_values, pd.Series) else out
