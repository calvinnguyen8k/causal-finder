# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Conditional independence tests for constraint-based discovery.

Each test answers ``pvalue(i, j, S)``: the p-value of the hypothesis that
columns ``i`` and ``j`` are independent given the columns in ``S``. Results
are cached, so PC never runs the same test twice.

- :class:`FisherZ`: partial correlation, for continuous (linear Gaussian) data.
- :class:`GSquared`: likelihood-ratio test on stratified contingency tables,
  for categorical data.
- :class:`MixedLRT`: regression likelihood-ratio test for any mix of
  continuous and categorical columns (linear regression when one of the pair
  is continuous, multinomial logistic regression when both are categorical
  and some conditioning variable is continuous, G-squared otherwise).

All three test linear (or log-linear) dependence. A non-linear dependence with
no linear component, such as ``y = x**2`` with symmetric ``x``, is invisible
to them; see the failure modes in docs/discovery.md.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize, special, stats

from ._common import Prepared


class CITest:
    """Base class. Subclasses implement :meth:`_pvalue`."""

    name = "ci_test"

    def __init__(self, prep: Prepared) -> None:
        self.prep = prep
        self.n = prep.n
        self._cache: dict[tuple, float] = {}
        self.n_tests = 0

    def pvalue(self, i: int, j: int, S: tuple[int, ...] = ()) -> float:
        key = (min(i, j), max(i, j), tuple(sorted(S)))
        if key not in self._cache:
            self.n_tests += 1
            self._cache[key] = float(self._pvalue(key[0], key[1], key[2]))
        return self._cache[key]

    def _pvalue(self, i: int, j: int, S: tuple[int, ...]) -> float:  # pragma: no cover
        raise NotImplementedError


class FisherZ(CITest):
    """Fisher's z test of zero partial correlation (Fisher, 1924)."""

    name = "fisherz"

    def __init__(self, prep: Prepared) -> None:
        super().__init__(prep)
        bad = [v for v in prep.names if prep.kinds[v] == "categorical" and prep.levels.get(v, 0) > 2]
        if bad:
            raise ValueError(
                f"Fisher-z treats every column as numeric, but {bad} are categorical with more than "
                "two levels; use ci_test='mixed' or 'auto'"
            )
        self.corr = np.corrcoef(prep.X, rowvar=False)

    def partial_correlation(self, i: int, j: int, S: tuple[int, ...]) -> float:
        idx = [i, j, *S]
        sub = self.corr[np.ix_(idx, idx)]
        try:
            prec = np.linalg.inv(sub)
        except np.linalg.LinAlgError:
            prec = np.linalg.pinv(sub)
        denom = prec[0, 0] * prec[1, 1]
        if denom <= 0:
            return 1.0
        return float(np.clip(-prec[0, 1] / np.sqrt(denom), -0.9999999, 0.9999999))

    def _pvalue(self, i: int, j: int, S: tuple[int, ...]) -> float:
        dof = self.n - len(S) - 3
        if dof <= 0:
            return 0.0  # too little data to claim independence
        z = np.arctanh(self.partial_correlation(i, j, S)) * np.sqrt(dof)
        return 2 * stats.norm.sf(abs(z))


def _strata(codes: np.ndarray) -> tuple[np.ndarray, int]:
    if codes.shape[1] == 0:
        return np.zeros(codes.shape[0], dtype=np.int64), 1
    _, inv = np.unique(codes, axis=0, return_inverse=True)
    inv = inv.ravel()
    return inv, int(inv.max()) + 1


def g_squared(x: np.ndarray, y: np.ndarray, s: np.ndarray, kx: int, ky: int, ns: int) -> tuple[float, int]:
    """G-squared statistic and degrees of freedom of ``x`` independent of ``y`` within strata ``s``.

    Degrees of freedom are summed over strata, counting only the levels seen
    in each stratum, so sparse tables are not over-penalised.
    """
    counts = np.bincount(s * kx * ky + x * ky + y, minlength=ns * kx * ky).reshape(ns, kx, ky).astype(float)
    total = counts.sum(axis=(1, 2), keepdims=True)
    rows = counts.sum(axis=2, keepdims=True)
    cols = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = rows * cols / total
        terms = np.where(counts > 0, counts * np.log(counts / expected), 0.0)
    g = 2.0 * float(np.nansum(terms))
    nr = (rows[:, :, 0] > 0).sum(axis=1)
    nc = (cols[:, 0, :] > 0).sum(axis=1)
    dof = int(np.sum(np.maximum(nr - 1, 0) * np.maximum(nc - 1, 0)))
    return g, dof


class GSquared(CITest):
    """G-squared (likelihood-ratio) test on contingency tables stratified by ``S``."""

    name = "gsq"

    def __init__(self, prep: Prepared) -> None:
        super().__init__(prep)
        bad = [v for v, d in zip(prep.names, prep.discrete, strict=True) if not d]
        if bad:
            raise ValueError(f"the G-squared test needs categorical columns; {bad} are numeric (use ci_test='mixed')")
        self.codes = prep.X.astype(np.int64)
        self.k = [prep.levels[v] for v in prep.names]

    def _pvalue(self, i: int, j: int, S: tuple[int, ...]) -> float:
        s, ns = _strata(self.codes[:, list(S)])
        g, dof = g_squared(self.codes[:, i], self.codes[:, j], s, self.k[i], self.k[j], ns)
        if dof == 0:
            return 1.0
        return stats.chi2.sf(g, dof)


# --------------------------------------------------------------------------- mixed
def multinomial_loglik(y: np.ndarray, Z: np.ndarray, k: int, ridge: float = 1e-6) -> float:
    """Maximised log-likelihood of a multinomial logit of ``y`` (codes ``0..k-1``) on ``Z`` (with intercept)."""
    n, p = Z.shape
    Y = np.eye(k)[y]

    def nll(w: np.ndarray) -> tuple[float, np.ndarray]:
        W = np.column_stack([np.zeros(p), w.reshape(p, k - 1)])
        eta = Z @ W
        lse = special.logsumexp(eta, axis=1)
        P = np.exp(eta - lse[:, None])
        f = -(float(np.sum(Y * eta)) - float(lse.sum())) + 0.5 * ridge * float(w @ w)
        g = -(Z.T @ (Y - P))[:, 1:].ravel() + ridge * w
        return f, g

    sol = optimize.minimize(nll, np.zeros(p * (k - 1)), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return -float(sol.fun)


class MixedLRT(CITest):
    """Regression likelihood-ratio test for mixed continuous and categorical data.

    Categorical predictors enter as indicator columns. For a pair with a
    continuous member, that member is regressed on the conditioning set with
    and without the other (Gaussian likelihood ratio). For two categorical
    columns, G-squared is used when the conditioning set is categorical too,
    and a multinomial logit otherwise.
    """

    name = "mixed"

    def __init__(self, prep: Prepared) -> None:
        super().__init__(prep)
        self.cat = prep.discrete
        self.k = [prep.levels.get(v, 0) for v in prep.names]
        self.codes = np.where(np.array(self.cat)[None, :], prep.X, 0).astype(np.int64)
        X = prep.X.copy()
        num = ~np.array(self.cat)
        X[:, num] = (X[:, num] - X[:, num].mean(axis=0)) / X[:, num].std(axis=0)
        self.X = X
        self._design: dict[int, np.ndarray] = {}

    def design(self, cols) -> np.ndarray:
        parts = [np.ones((self.n, 1))]
        for c in cols:
            if c not in self._design:
                if self.cat[c]:
                    self._design[c] = np.eye(self.k[c])[self.codes[:, c]][:, 1:]
                else:
                    self._design[c] = self.X[:, [c]]
            parts.append(self._design[c])
        return np.hstack(parts)

    def _rss(self, y: np.ndarray, Z: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        r = y - Z @ beta
        return float(r @ r)

    def _pvalue(self, i: int, j: int, S: tuple[int, ...]) -> float:
        if not self.cat[i] or not self.cat[j]:
            y, x = (i, j) if not self.cat[i] else (j, i)
            Z0 = self.design(S)
            Z1 = np.hstack([Z0, self.design([x])[:, 1:]])
            df = Z1.shape[1] - Z0.shape[1]
            rss0, rss1 = self._rss(self.X[:, y], Z0), self._rss(self.X[:, y], Z1)
            if self.n - Z1.shape[1] <= 0:
                return 0.0
            lr = self.n * np.log(max(rss0, 1e-300) / max(rss1, 1e-300))
            return stats.chi2.sf(max(lr, 0.0), df)
        if all(self.cat[s] for s in S):
            s, ns = _strata(self.codes[:, list(S)])
            g, dof = g_squared(self.codes[:, i], self.codes[:, j], s, self.k[i], self.k[j], ns)
            return 1.0 if dof == 0 else stats.chi2.sf(g, dof)
        y, x = (i, j) if self.k[i] <= self.k[j] else (j, i)
        Z0 = self.design(S)
        Z1 = np.hstack([Z0, self.design([x])[:, 1:]])
        ll0 = multinomial_loglik(self.codes[:, y], Z0, self.k[y])
        ll1 = multinomial_loglik(self.codes[:, y], Z1, self.k[y])
        df = (Z1.shape[1] - Z0.shape[1]) * (self.k[y] - 1)
        return stats.chi2.sf(max(2 * (ll1 - ll0), 0.0), df)


CI_TESTS: dict[str, type[CITest]] = {"fisherz": FisherZ, "gsq": GSquared, "mixed": MixedLRT}


def make_ci_test(spec: str | Callable[[Prepared], CITest], prep: Prepared) -> CITest:
    """Build the test named by ``spec``; ``"auto"`` picks one from the column types."""
    if callable(spec) and not isinstance(spec, str):
        return spec(prep)
    if spec == "auto":
        cat = prep.discrete
        spec = "gsq" if all(cat) else "fisherz" if not any(cat) else "mixed"
    if spec not in CI_TESTS:
        raise ValueError(f"unknown ci_test {spec!r}; choose from {['auto', *CI_TESTS]} or pass a CITest subclass")
    return CI_TESTS[spec](prep)
