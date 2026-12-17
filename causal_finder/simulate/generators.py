# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Random graphs and random SCMs for benchmarks and tests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np

from ..core.graph import DAG
from ..core.random import RandomState, check_random_state
from .mechanisms import Additive, Categorical, Gaussian, Laplace, Linear, Noise, Poisson, Threshold, Uniform
from .scm import SCM


def random_dag(
    n_nodes: int,
    expected_degree: float = 2.0,
    kind: Literal["er", "scale_free", "layered"] = "er",
    n_layers: int = 3,
    random_state: RandomState = None,
    prefix: str = "x",
) -> DAG:
    """A random DAG over ``x0 .. x{n-1}``, named so that names sort in a causal order.

    ``er``: each ordered pair gets an edge with probability
    ``expected_degree / (n - 1)``. ``scale_free``: each node picks about
    ``expected_degree / 2`` parents among earlier nodes, preferring
    well-connected ones. ``layered``: edges only from earlier to later layers.
    """
    if n_nodes < 1:
        raise ValueError("need at least one node")
    rng = check_random_state(random_state)
    width = len(str(n_nodes - 1))
    names = [f"{prefix}{i:0{width}d}" for i in range(n_nodes)]
    edges: list[tuple[str, str]] = []
    if kind == "er":
        p = min(1.0, expected_degree / max(n_nodes - 1, 1))
        for j in range(n_nodes):
            for i in range(j):
                if rng.random() < p:
                    edges.append((names[i], names[j]))
    elif kind == "scale_free":
        m = max(1, int(round(expected_degree / 2)))
        degree = np.zeros(n_nodes)
        for j in range(1, n_nodes):
            k = min(m, j)
            w = degree[:j] + 1.0
            parents = rng.choice(j, size=k, replace=False, p=w / w.sum())
            for i in parents:
                edges.append((names[i], names[j]))
                degree[i] += 1
                degree[j] += 1
    elif kind == "layered":
        layer = np.sort(rng.integers(0, n_layers, n_nodes))
        later = [(i, j) for j in range(n_nodes) for i in range(j) if layer[i] < layer[j]]
        p = min(1.0, expected_degree * n_nodes / 2 / max(len(later), 1))
        edges = [(names[i], names[j]) for i, j in later if rng.random() < p]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return DAG(names, edges)


def _noise(family: str, scale: float, rng: np.random.Generator) -> Noise:
    if family == "mixed":
        family = rng.choice(["gaussian", "uniform", "laplace"])
    if family == "gaussian":
        return Gaussian(scale)
    if family == "uniform":
        return Uniform(-scale * np.sqrt(3), scale * np.sqrt(3))
    if family == "laplace":
        return Laplace(scale / np.sqrt(2))
    raise ValueError(f"unknown noise family {family!r}")


def linear_gaussian_scm(
    dag: DAG,
    coef_range: tuple[float, float] = (0.5, 1.5),
    noise_scale: float = 1.0,
    noise: Literal["gaussian", "uniform", "laplace", "mixed"] = "gaussian",
    random_sign: bool = True,
    random_state: RandomState = None,
) -> SCM:
    """A linear SCM on ``dag`` with coefficients bounded away from zero.

    Noise variances are equal (``noise_scale``) across families, so only the
    shape changes with ``noise``.
    """
    rng = check_random_state(random_state)
    mechs = {}
    for v in dag.topological_order():
        coefs = {}
        for p in sorted(dag.parents(v)):
            c = rng.uniform(*coef_range)
            if random_sign and rng.random() < 0.5:
                c = -c
            coefs[p] = c
        mechs[v] = Linear(coefs, noise=_noise(noise, noise_scale, rng))
    return SCM(mechs)


def random_scm(
    dag: DAG,
    kinds: Mapping[str, float] | Mapping[str, str] | None = None,
    nonlinear: float = 0.0,
    noise: Literal["gaussian", "uniform", "laplace", "mixed"] = "gaussian",
    coef_range: tuple[float, float] = (0.5, 1.5),
    n_levels: int = 3,
    hidden: tuple[str, ...] = (),
    random_state: RandomState = None,
) -> SCM:
    """A random mixed-type SCM on ``dag``.

    ``kinds`` is either shares of kinds (``{"continuous": 0.6, "binary": 0.2,
    "categorical": 0.1, "count": 0.1}``) or a kind per node. A fraction
    ``nonlinear`` of continuous nodes get a non-linear (tanh or quadratic)
    mechanism. Linear predictors are scaled by ``1 / sqrt(number of
    parents)`` to keep values in a sensible range.
    """
    rng = check_random_state(random_state)
    order = dag.topological_order()
    kinds = dict(kinds or {"continuous": 1.0})
    if set(kinds) <= set(order):
        node_kind = {v: kinds.get(v, "continuous") for v in order}
    else:
        names, shares = zip(*kinds.items(), strict=True)
        shares = np.asarray(shares, dtype=float) / np.sum(shares)
        node_kind = {v: str(rng.choice(names, p=shares)) for v in order}
    levels = tuple(f"L{i}" for i in range(n_levels))

    def coef_for(parent: str, kind_of_parent: str):
        c = rng.uniform(*coef_range) * (1 if rng.random() < 0.5 else -1)
        if kind_of_parent == "categorical":
            return {lv: rng.uniform(*coef_range) * (1 if rng.random() < 0.5 else -1) for lv in levels[1:]}
        return c

    mechs = {}
    for v in order:
        pas = sorted(dag.parents(v))
        scale = 1.0 / np.sqrt(max(len(pas), 1))
        raw = {p: coef_for(p, node_kind[p]) for p in pas}
        coefs = {
            p: ({k: c * scale for k, c in c0.items()} if isinstance(c0, dict) else c0 * scale) for p, c0 in raw.items()
        }
        k = node_kind[v]
        if k == "continuous":
            if pas and rng.random() < nonlinear and all(node_kind[p] != "categorical" for p in pas):
                form = rng.choice(["tanh", "quadratic"])
                w = {p: float(c) for p, c in coefs.items()}
                if form == "tanh":
                    f = (lambda ww: lambda pa: sum(2.0 * np.tanh(c * pa[p]) for p, c in ww.items()))(w)
                else:
                    f = (lambda ww: lambda pa: sum(c * (pa[p] ** 2 - 1.0) / 2.0 for p, c in ww.items()))(w)
                mechs[v] = Additive(f, parents=pas, noise=_noise(noise, 1.0, rng))
            else:
                mechs[v] = Linear(coefs, noise=_noise(noise, 1.0, rng))
        elif k == "binary":
            mechs[v] = Threshold(coefs, intercept=rng.normal(0, 0.5))
        elif k == "categorical":
            scores = {lv: {p: (c if not isinstance(c, dict) else c) for p, c in raw.items()} for lv in levels[1:]}
            for lv in levels[1:]:
                scores[lv] = {
                    p: (
                        rng.uniform(*coef_range) * (1 if rng.random() < 0.5 else -1) * scale
                        if not isinstance(c, dict)
                        else {kk: cc * scale for kk, cc in c.items()}
                    )
                    for p, c in raw.items()
                }
            mechs[v] = Categorical(levels, scores=scores, intercepts={lv: rng.normal(0, 0.5) for lv in levels[1:]})
        elif k == "count":
            mechs[v] = Poisson(
                {
                    p: (c * 0.3 if not isinstance(c, dict) else {kk: cc * 0.3 for kk, cc in c.items()})
                    for p, c in coefs.items()
                },
                intercept=0.5,
            )
        else:
            raise ValueError(f"unknown kind {k!r}")
    return SCM(mechs, hidden=hidden)
