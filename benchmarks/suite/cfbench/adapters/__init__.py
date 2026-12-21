# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Adapters: one function per (library, method, configuration), returning the same record.

Records by task family:

- ``ate``: ``estimate``, ``ci_low``, ``ci_high`` (and, where offered,
  ``sens_low``, ``sens_high``: sensitivity bounds);
- ``ato``: as ``ate``, for the overlap-weighted effect (``ci_low`` and
  ``ci_high`` NaN where a method gives no interval for it);
- ``cate``: ``cate``, an array of shape (test rows, arms - 1), arms in the
  task's order without the control;
- ``uplift``: ``uplift``, an array over the test rows;
- ``campaign``: ``est_<q>``, ``lo_<q>``, ``hi_<q>`` for ``q`` in ``itt_rule``,
  ``itt_model``, ``cace_rule``, ``cace_model``, ``model_effect`` (what the
  method reports);
- ``discovery``: ``graph``, a :class:`causal_finder.Graph`.

``config`` is ``"default"`` (the library's defaults) or ``"shared"`` (the
same scikit-learn gradient boosting for every nuisance model, see
:func:`shared_regressor`).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    library: str
    name: str
    config: str
    tasks: tuple[str, ...]
    run: Callable
    note: str = ""  # what the method estimates, where it differs from the task's estimand

    @property
    def key(self) -> str:
        return f"{self.library}/{self.name}/{self.config}"


LIBRARIES = ("causal-finder", "econml", "causalml", "dowhy", "causal-learn", "lingam")
_MODULES = {
    "causal-finder": "cf",
    "econml": "econml_",
    "causalml": "causalml_",
    "dowhy": "dowhy_",
    "causal-learn": "causallearn_",
    "lingam": "lingam_",
}


def methods(libraries=LIBRARIES) -> list[Method]:
    """Every method of the given libraries; a library that cannot be imported raises ImportError."""
    out = []
    for lib in libraries:
        mod = importlib.import_module(f"{__name__}.{_MODULES[lib]}")
        out += mod.METHODS
    return out
