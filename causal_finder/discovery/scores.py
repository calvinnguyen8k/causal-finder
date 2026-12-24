# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Decomposable scores for score-based discovery (higher is better).

- :class:`GaussianBIC`: linear Gaussian BIC (Schwarz, 1978; Chickering, 2002).
- :class:`BDeu`: Bayesian Dirichlet equivalent uniform score for categorical
  data (Heckerman, Geiger and Chickering, 1995).
- :class:`MixedBIC`: BIC of a regression per variable for mixed data: linear
  regression for a numeric child, multinomial logit for a categorical child,
  categorical parents entering as indicator columns.

GaussianBIC and BDeu are score equivalent (Markov equivalent DAGs score the
same), which GES's guarantees rely on. MixedBIC is not: with mixed data GES
then searches equivalence classes with a score that can prefer one member of
a class, so treat its orientations as heuristic.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import special

from ._common import Prepared
from .ci_tests import _strata, multinomial_loglik


class Score:
    """Base class. ``local(child, parents)`` is cached."""

    name = "score"
    score_equivalent = True

    def __init__(self, prep: Prepared) -> None:
        self.prep = prep
        self.n = prep.n
        self._cache: dict[tuple, float] = {}

    def local(self, child: int, parents) -> float:
        key = (child, tuple(sorted(parents)))
        if key not in self._cache:
            self._cache[key] = float(self._local(child, key[1]))
        return self._cache[key]

    def _local(self, child: int, parents: tuple[int, ...]) -> float:  # pragma: no cover
        raise NotImplementedError


class GaussianBIC(Score):
    """``-n/2 log(residual variance) - penalty * (|parents| + 1) * log(n) / 2``."""

    name = "bic"

    def __init__(self, prep: Prepared, penalty: float = 1.0) -> None:
        super().__init__(prep)
        X = prep.X - prep.X.mean(axis=0)
        sd = X.std(axis=0)
        self.log_var = 2 * np.log(np.where(sd > 0, sd, 1.0))
        X = X / np.where(sd > 0, sd, 1.0)  # so that the cutoffs below do not depend on units
        self.cov = X.T @ X / self.n
        self.penalty = penalty

    def _local(self, child: int, parents: tuple[int, ...]) -> float:
        var = self.cov[child, child]
        if parents:
            ps = list(parents)
            spp = self.cov[np.ix_(ps, ps)]
            spc = self.cov[np.ix_(ps, [child])]
            var = var - (spc.T @ np.linalg.solve(spp + 1e-12 * np.eye(len(ps)), spc)).item()
        var = max(var, 1e-12)
        log_var = np.log(var) + self.log_var[child]
        return -0.5 * self.n * log_var - 0.5 * self.penalty * np.log(self.n) * (len(parents) + 1)


class BDeu(Score):
    """BDeu with equivalent sample size ``ess`` (default 1)."""

    name = "bdeu"

    def __init__(self, prep: Prepared, ess: float = 1.0) -> None:
        super().__init__(prep)
        bad = [v for v, d in zip(prep.names, prep.discrete, strict=True) if not d]
        if bad:
            raise ValueError(f"BDeu needs categorical columns; {bad} are numeric (use score='mixed')")
        self.codes = prep.X.astype(np.int64)
        self.k = [prep.levels[v] for v in prep.names]
        self.ess = ess

    def _local(self, child: int, parents: tuple[int, ...]) -> float:
        r = self.k[child]
        q = int(np.prod([self.k[p] for p in parents])) if parents else 1
        s, ns = _strata(self.codes[:, list(parents)])
        counts = np.bincount(s * r + self.codes[:, child], minlength=ns * r).reshape(ns, r)
        a_j, a_jk = self.ess / q, self.ess / (q * r)
        n_j = counts.sum(axis=1)
        return float(
            np.sum(special.gammaln(a_j) - special.gammaln(a_j + n_j))
            + np.sum(special.gammaln(a_jk + counts) - special.gammaln(a_jk))
        )


class MixedBIC(Score):
    """Regression BIC for mixed continuous and categorical columns (not score equivalent)."""

    name = "mixed_bic"
    score_equivalent = False

    def __init__(self, prep: Prepared, penalty: float = 1.0) -> None:
        super().__init__(prep)
        self.cat = prep.discrete
        self.k = [prep.levels.get(v, 0) for v in prep.names]
        self.codes = np.where(np.array(self.cat)[None, :], prep.X, 0).astype(np.int64)
        X = prep.X.copy()
        num = ~np.array(self.cat)
        X[:, num] = (X[:, num] - X[:, num].mean(axis=0)) / X[:, num].std(axis=0)
        self.X = X
        self.penalty = penalty

    def _design(self, cols) -> np.ndarray:
        parts = [np.ones((self.n, 1))]
        for c in cols:
            parts.append(np.eye(self.k[c])[self.codes[:, c]][:, 1:] if self.cat[c] else self.X[:, [c]])
        return np.hstack(parts)

    def _local(self, child: int, parents: tuple[int, ...]) -> float:
        Z = self._design(parents)
        logn = np.log(self.n)
        if not self.cat[child]:
            y = self.X[:, child]
            beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
            r = y - Z @ beta
            var = max(float(r @ r) / self.n, 1e-12)
            return -0.5 * self.n * np.log(var) - 0.5 * self.penalty * logn * Z.shape[1]
        k = self.k[child]
        ll = multinomial_loglik(self.codes[:, child], Z, k)
        return ll - 0.5 * self.penalty * logn * Z.shape[1] * (k - 1)


SCORES: dict[str, type[Score]] = {"bic": GaussianBIC, "bdeu": BDeu, "mixed_bic": MixedBIC}


def make_score(spec: str | Callable[[Prepared], Score], prep: Prepared) -> Score:
    """Build the score named by ``spec``; ``"auto"`` picks one from the column types."""
    if callable(spec) and not isinstance(spec, str):
        return spec(prep)
    if spec == "auto":
        cat = prep.discrete
        spec = "bdeu" if all(cat) else "bic" if not any(cat) else "mixed_bic"
    if spec not in SCORES:
        raise ValueError(f"unknown score {spec!r}; choose from {['auto', *SCORES]} or pass a Score subclass")
    return SCORES[spec](prep)
