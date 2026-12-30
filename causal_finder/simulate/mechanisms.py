# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Structural mechanisms and their exogenous noise.

A mechanism computes a node from its parents and its own noise:
``value = mechanism(parents, noise)``. Noise is drawn once per unit and
stored, so a counterfactual is the same noise pushed through changed
mechanisms (Section 3.3 of docs/design.md).

Values are numeric arrays. Categorical variables are integer codes
``0 .. K-1`` into their ``levels``; coefficients for a categorical parent are
given per level label and bound to codes when the SCM is built.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special, stats

from ..core.variables import VariableSpec, VarKind

Parents = Mapping[str, np.ndarray]


# ---------------------------------------------------------------------- noise
class Noise:
    """Distribution of a node's exogenous noise."""

    width: int = 1  # columns per unit

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({args})"


class Gaussian(Noise):
    """Normal noise with mean 0 and standard deviation ``scale``."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    def sample(self, n, rng):
        return rng.normal(0.0, self.scale, n)


class Uniform(Noise):
    """Uniform noise between ``low`` and ``high``."""

    def __init__(self, low: float = -1.0, high: float = 1.0) -> None:
        self.low, self.high = float(low), float(high)

    def sample(self, n, rng):
        return rng.uniform(self.low, self.high, n)


class Laplace(Noise):
    """Laplace noise around 0 with the given ``scale``: heavier tails than normal noise."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    def sample(self, n, rng):
        return rng.laplace(0.0, self.scale, n)


class Logistic(Noise):
    """Logistic noise around 0 with the given ``scale``."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = float(scale)

    def sample(self, n, rng):
        return rng.logistic(0.0, self.scale, n)


class StudentT(Noise):
    """Student t noise with ``df`` degrees of freedom, times ``scale``: a small ``df`` gives extreme values."""

    def __init__(self, df: float = 3.0, scale: float = 1.0) -> None:
        self.df, self.scale = float(df), float(scale)

    def sample(self, n, rng):
        return self.scale * rng.standard_t(self.df, n)


class Gumbel(Noise):
    """Independent standard Gumbel noise, one column per category (Gumbel-max trick)."""

    def __init__(self, k: int) -> None:
        self.k = int(k)
        self.width = self.k

    def sample(self, n, rng):
        return rng.gumbel(0.0, 1.0, (n, self.k))


class Uniform01(Noise):
    """Uniform(0, 1), for inverse-CDF mechanisms (counts, event times)."""

    def sample(self, n, rng):
        return rng.uniform(np.finfo(float).tiny, 1.0, n)


class Empirical(Noise):
    """Resample from observed values (for example residuals)."""

    def __init__(self, values: Sequence[float]) -> None:
        self.values = np.asarray(values, dtype=float)
        if self.values.size == 0:
            raise ValueError("Empirical noise needs at least one value")

    def sample(self, n, rng):
        return rng.choice(self.values, n, replace=True)


# ---------------------------------------------------------------------- linear predictor
_LAG = re.compile(r"^(?P<name>.+)\[t-(?P<lag>\d+)\]$")


def parse_parent(key: str) -> tuple[str, int]:
    """``"x"`` -> ``("x", 0)``; ``"x[t-2]"`` -> ``("x", 2)``."""
    m = _LAG.match(key)
    return (m["name"], int(m["lag"])) if m else (key, 0)


class LinearPredictor:
    """``intercept + sum of coefficient * parent``.

    A coefficient is a number (numeric parent) or ``{level: effect}`` for a
    categorical parent; levels not listed have effect 0 (the reference).
    """

    def __init__(self, coefs: Mapping[str, Any] | None = None, intercept: float = 0.0) -> None:
        self.coefs = dict(coefs or {})
        self.intercept = float(intercept)
        self._bound: dict[str, Any] = {}

    @property
    def parents(self) -> tuple[str, ...]:
        return tuple(self.coefs)

    def bound(self, specs: Mapping[str, VariableSpec]) -> LinearPredictor:
        """A copy whose level labels are resolved to the codes of one model (models may share a mechanism)."""
        new = LinearPredictor(self.coefs, self.intercept)
        new.bind(specs)
        return new

    def bind(self, specs: Mapping[str, VariableSpec]) -> None:
        self._bound = {}
        for p, c in self.coefs.items():
            if isinstance(c, Mapping):
                spec = specs.get(parse_parent(p)[0])
                if spec is None or spec.levels is None:
                    raise ValueError(f"per-level coefficients given for {p!r}, which has no levels")
                unknown = set(c) - set(spec.levels)
                if unknown:
                    raise ValueError(f"{p!r} has no levels {sorted(map(str, unknown))}")
                self._bound[p] = np.array([float(c.get(lv, 0.0)) for lv in spec.levels])
            else:
                spec = specs.get(parse_parent(p)[0])
                if spec is not None and spec.kind is VarKind.CATEGORICAL and spec.levels != tuple(range(spec.n_levels)):
                    raise ValueError(
                        f"{p!r} is categorical with levels {list(spec.levels)}: give one coefficient per level, "
                        "as {level: effect}"
                    )
                self._bound[p] = float(c)

    def __call__(self, pa: Parents, n: int) -> np.ndarray:
        eta = np.full(n, self.intercept)
        for p in self.coefs:
            c = self._bound.get(p, self.coefs[p])
            x = pa[p]
            if isinstance(c, np.ndarray):
                eta = eta + c[np.asarray(x, dtype=int)]
            else:
                eta = eta + float(c) * np.asarray(x, dtype=float)
        return eta


# ---------------------------------------------------------------------- mechanisms
class Mechanism:
    """Base class. Subclasses set ``kind``, ``noise`` and ``parents`` and implement ``__call__``."""

    kind: VarKind = VarKind.CONTINUOUS
    noise: Noise | None = None
    levels: tuple | None = None
    cross_unit: bool = False  # True when a unit's value depends on other units (networks)

    @property
    def parents(self) -> tuple[str, ...]:
        raise NotImplementedError

    def bind(self, specs: Mapping[str, VariableSpec]) -> None:
        """Resolve level labels of categorical parents to codes. Called by the SCM on its own shallow copy."""

    def __call__(self, pa: Parents, u: np.ndarray | None, n: int) -> np.ndarray:
        raise NotImplementedError

    def spec(self, name: str) -> VariableSpec:
        return VariableSpec(name, self.kind, levels=self.levels)

    def sample_noise(self, n: int, rng: np.random.Generator) -> np.ndarray | None:
        return None if self.noise is None else self.noise.sample(n, rng)


class Linear(Mechanism):
    """Continuous: ``intercept + sum(coef * parent) + noise``."""

    def __init__(self, coefs: Mapping[str, Any] | None = None, intercept: float = 0.0, noise: Noise | None = None):
        self.lin = LinearPredictor(coefs, intercept)
        self.noise = noise if noise is not None else Gaussian(1.0)

    @property
    def parents(self):
        return self.lin.parents

    @property
    def coefs(self) -> dict:
        return self.lin.coefs

    def bind(self, specs):
        self.lin = self.lin.bound(specs)

    def __call__(self, pa, u, n):
        return self.lin(pa, n) + u

    def __repr__(self) -> str:
        return f"Linear({self.lin.coefs!r}, intercept={self.lin.intercept}, noise={self.noise!r})"


class Additive(Mechanism):
    """Continuous: ``f(parents) + noise`` for any vectorised ``f(dict of arrays) -> array``."""

    def __init__(self, f: Callable[[Parents], np.ndarray], parents: Sequence[str], noise: Noise | None = None):
        self.f = f
        self._parents = tuple(parents)
        self.noise = noise if noise is not None else Gaussian(1.0)

    @property
    def parents(self):
        return self._parents

    def __call__(self, pa, u, n):
        return np.broadcast_to(np.asarray(self.f(pa), dtype=float), (n,)) + u


class Threshold(Mechanism):
    """Binary: ``1[eta(parents) + noise > 0]``.

    With the default logistic noise, ``P(1 | parents) = sigmoid(eta)``; with
    Gaussian noise it is a probit. ``eta`` is linear (``coefs``) or a callable
    ``f`` with ``parents``.
    """

    kind = VarKind.BINARY

    def __init__(
        self,
        coefs: Mapping[str, Any] | None = None,
        intercept: float = 0.0,
        noise: Noise | None = None,
        f: Callable[[Parents], np.ndarray] | None = None,
        parents: Sequence[str] = (),
    ):
        if f is not None and coefs:
            raise ValueError("give coefs or f, not both")
        self.lin = LinearPredictor(coefs, intercept)
        self.f = f
        self._parents = tuple(parents) if f is not None else self.lin.parents
        self.noise = noise if noise is not None else Logistic(1.0)

    @property
    def parents(self):
        return self._parents

    def bind(self, specs):
        self.lin = self.lin.bound(specs)

    def eta(self, pa: Parents, n: int) -> np.ndarray:
        if self.f is not None:
            return np.broadcast_to(np.asarray(self.f(pa), dtype=float), (n,)) + self.lin.intercept
        return self.lin(pa, n)

    def __call__(self, pa, u, n):
        return (self.eta(pa, n) + u > 0).astype(np.int64)


def Bernoulli(p: float) -> Threshold:
    """A root binary node that is 1 with probability ``p``."""
    if not 0 < p < 1:
        raise ValueError("p must be strictly between 0 and 1")
    return Threshold(intercept=float(special.logit(p)))


class Categorical(Mechanism):
    """Categorical by the Gumbel-max trick: ``argmax_k (eta_k(parents) + G_k)``.

    ``scores`` maps each level to a linear predictor spec ``{parent: coef}``
    (or a callable of the parents); ``intercepts`` maps each level to a
    baseline log-odds. Missing levels score 0. Then
    ``P(level k | parents) = softmax(eta)_k``.
    """

    kind = VarKind.CATEGORICAL

    def __init__(
        self,
        levels: Sequence[Hashable],
        scores: Mapping[Hashable, Mapping[str, Any] | Callable] | None = None,
        intercepts: Mapping[Hashable, float] | None = None,
        parents: Sequence[str] | None = None,
    ):
        self.levels = tuple(levels)
        if len(self.levels) < 2:
            raise ValueError("a categorical variable needs at least two levels")
        scores = dict(scores or {})
        intercepts = dict(intercepts or {})
        unknown = (set(scores) | set(intercepts)) - set(self.levels)
        if unknown:
            raise ValueError(f"scores given for unknown levels {sorted(map(str, unknown))}")
        self._callables = {lv: s for lv, s in scores.items() if callable(s)}
        self._linear = [
            LinearPredictor({} if callable(scores.get(lv)) else scores.get(lv, {}), intercepts.get(lv, 0.0))
            for lv in self.levels
        ]
        ps = set(parents or ())
        for lp in self._linear:
            ps |= set(lp.parents)
        self._parents = tuple(sorted(ps))
        self.noise = Gumbel(len(self.levels))

    @classmethod
    def from_probs(cls, levels: Sequence[Hashable], probs: Sequence[float]) -> Categorical:
        """A root categorical node with fixed probabilities."""
        p = np.asarray(probs, dtype=float)
        if p.shape != (len(levels),) or (p <= 0).any() or not np.isclose(p.sum(), 1):
            raise ValueError("probs must be positive, one per level, and sum to 1")
        return cls(levels, intercepts=dict(zip(levels, np.log(p), strict=True)))

    @property
    def parents(self):
        return self._parents

    def bind(self, specs):
        self._linear = [lp.bound(specs) for lp in self._linear]

    def eta(self, pa: Parents, n: int) -> np.ndarray:
        cols = []
        for lv, lp in zip(self.levels, self._linear, strict=True):
            e = lp(pa, n)
            if lv in self._callables:
                e = e + np.broadcast_to(np.asarray(self._callables[lv](pa), dtype=float), (n,))
            cols.append(e)
        return np.column_stack(cols)

    def probabilities(self, pa: Parents, n: int) -> np.ndarray:
        return special.softmax(self.eta(pa, n), axis=1)

    def __call__(self, pa, u, n):
        return np.argmax(self.eta(pa, n) + u, axis=1).astype(np.int64)


class Poisson(Mechanism):
    """Count: Poisson with rate ``exp(eta(parents))``, by inverse CDF of stored uniform noise."""

    kind = VarKind.COUNT

    def __init__(self, coefs: Mapping[str, Any] | None = None, intercept: float = 0.0, max_log_rate: float = 10.0):
        self.lin = LinearPredictor(coefs, intercept)
        self.max_log_rate = max_log_rate
        self.noise = Uniform01()

    @property
    def parents(self):
        return self.lin.parents

    def bind(self, specs):
        self.lin = self.lin.bound(specs)

    def rate(self, pa: Parents, n: int) -> np.ndarray:
        return np.exp(np.minimum(self.lin(pa, n), self.max_log_rate))

    def __call__(self, pa, u, n):
        return stats.poisson.ppf(u, self.rate(pa, n)).astype(np.int64)


class WeibullTime(Mechanism):
    """Event time with a Weibull proportional-hazards form.

    Hazard ``h(t) = shape * scale * t^(shape-1) * exp(eta)``; the time is
    ``(-log U / (scale * exp(eta)))^(1/shape)`` for stored uniform ``U``, so
    the same customer keeps the same ``U`` under every intervention.
    ``exp(coef)`` is a hazard ratio.
    """

    def __init__(
        self,
        coefs: Mapping[str, Any] | None = None,
        scale: float = 0.1,
        shape: float = 1.0,
        f: Callable[[Parents], np.ndarray] | None = None,
        parents: Sequence[str] = (),
    ):
        if scale <= 0 or shape <= 0:
            raise ValueError("scale and shape must be positive")
        self.lin = LinearPredictor(coefs, 0.0)
        self.scale, self.shape = float(scale), float(shape)
        self.f = f
        self._parents = tuple(sorted(set(self.lin.parents) | set(parents)))
        self.noise = Uniform01()

    @property
    def parents(self):
        return self._parents

    def bind(self, specs):
        self.lin = self.lin.bound(specs)

    def eta(self, pa: Parents, n: int) -> np.ndarray:
        e = self.lin(pa, n)
        if self.f is not None:
            e = e + np.broadcast_to(np.asarray(self.f(pa), dtype=float), (n,))
        return e

    def survival(self, t: float, pa: Parents, n: int) -> np.ndarray:
        """``P(T > t | parents)``."""
        return np.exp(-self.scale * np.exp(self.eta(pa, n)) * t**self.shape)

    def __call__(self, pa, u, n):
        return (-np.log(u) / (self.scale * np.exp(self.eta(pa, n)))) ** (1.0 / self.shape)


class Deterministic(Mechanism):
    """No noise: ``f(parents)``. For derived columns such as an observed duration."""

    def __init__(
        self,
        f: Callable[[Parents], np.ndarray],
        parents: Sequence[str],
        kind: VarKind | str = "continuous",
        levels: Sequence | None = None,
    ):
        self.f = f
        self._parents = tuple(parents)
        self.kind = VarKind(kind)
        self.levels = tuple(levels) if levels is not None else None
        self.noise = None

    @property
    def parents(self):
        return self._parents

    def __call__(self, pa, u, n):
        return np.broadcast_to(np.asarray(self.f(pa)), (n,)).copy()


class Custom(Mechanism):
    """Anything: ``fn(parents, noise)``. Counterfactuals are exact if ``fn`` is deterministic given the noise."""

    def __init__(
        self,
        fn: Callable[[Parents, np.ndarray | None], np.ndarray],
        parents: Sequence[str],
        noise: Noise | None = None,
        kind: VarKind | str = "continuous",
        levels: Sequence | None = None,
    ):
        self.fn = fn
        self._parents = tuple(parents)
        self.noise = noise
        self.kind = VarKind(kind)
        self.levels = tuple(levels) if levels is not None else None

    @property
    def parents(self):
        return self._parents

    def __call__(self, pa, u, n):
        return np.broadcast_to(np.asarray(self.fn(pa, u)), (n,)).copy()


# ---------------------------------------------------------------------- interventions
@dataclass(frozen=True)
class Set:
    """Hard intervention ``do(X = value)``; ``value`` may be a scalar or one value per unit."""

    value: Any


@dataclass(frozen=True)
class Shift:
    """Soft intervention: compute X as usual, then add ``delta`` (or apply ``fn`` to it)."""

    delta: float | np.ndarray = 0.0
    fn: Callable[[np.ndarray], np.ndarray] | None = None


@dataclass(frozen=True)
class Policy:
    """Stochastic intervention: X drawn by ``fn(values, rng)`` from the current values of other nodes.

    ``parents`` lists the nodes ``fn`` reads, which become X's parents in the
    intervened graph.
    """

    fn: Callable[[Mapping[str, np.ndarray], np.random.Generator], np.ndarray]
    parents: tuple[str, ...] = ()
