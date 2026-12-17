# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The one interface: ``Method(config).fit(data).estimate(query)``.

Rules (Section 4 of docs/design.md):

- the constructor stores configuration only;
- ``fit`` learns from data (structure, nuisance models, mechanisms) and sets
  attributes ending in ``_``;
- ``estimate`` answers a query from the fitted state and never refits;
- ``estimate()`` with no query answers the method's default query.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Self

from sklearn.base import BaseEstimator

from .data import CausalData
from .exceptions import NotFittedError
from .graph import Graph
from .query import Query, Structure
from .result import Provenance, Result


class CausalMethod(BaseEstimator, ABC):
    """Base class of every discoverer, estimator, engine and simulator in causal-finder.

    Subclassing scikit-learn's ``BaseEstimator`` gives ``get_params``,
    ``set_params`` and ``clone`` for free, so methods can be cloned per fold.
    """

    default_query: type[Query] | None = None

    def fit(self, data: CausalData, /, *, graph: Graph | None = None) -> Self:
        if not isinstance(data, CausalData):
            raise TypeError("fit takes a CausalData; wrap a DataFrame with cf.CausalData(df, ...)")
        start = time.perf_counter()
        self._fit(data, graph)
        self.fit_rows_ = data.row_ids
        self.n_fit_rows_ = len(data)
        self.fit_seconds_ = time.perf_counter() - start
        return self

    def estimate(self, query: Query | None = None) -> Result:
        self._check_fitted()
        if query is None:
            query = self._default_query()
        return self._estimate(query)

    def fit_estimate(self, data: CausalData, query: Query | None = None, *, graph: Graph | None = None) -> Result:
        return self.fit(data, graph=graph).estimate(query)

    # -- to implement ---------------------------------------------------------
    @abstractmethod
    def _fit(self, data: CausalData, graph: Graph | None) -> None: ...

    @abstractmethod
    def _estimate(self, query: Query) -> Result: ...

    def _default_query(self) -> Query:
        if self.default_query is None:
            raise ValueError(f"{type(self).__name__} has no default query; pass one to estimate()")
        return self.default_query()

    # -- helpers --------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not hasattr(self, "fit_rows_"):
            raise NotFittedError(f"call {type(self).__name__}.fit(data) before estimate()")

    def _provenance(self, **extra: Any) -> Provenance:
        return Provenance(
            method=f"{type(self).__name__}",
            params=self.get_params(deep=False),
            random_state=getattr(self, "random_state", None),
            fit_rows=getattr(self, "fit_rows_", None),
            n_rows=getattr(self, "n_fit_rows_", None),
            runtime_seconds=getattr(self, "fit_seconds_", None),
            versions=Provenance.collect_versions(),
            **extra,
        )


class Discoverer(CausalMethod):
    """Learns a causal graph. ``estimate()`` returns a GraphResult."""

    default_query = Structure


class Estimator(CausalMethod):
    """Estimates causal effects (ATE, CATE, ...)."""
