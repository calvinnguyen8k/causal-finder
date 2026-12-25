# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""How strong would a hidden confounder have to be to change the conclusion?

No test on the data can rule out an unmeasured confounder. These tools say how
strong one would need to be, so that its plausibility can be judged against
the domain and against the observed covariates.

- :func:`linear_sensitivity`: omitted-variable bias for the treatment
  coefficient of a linear regression (Cinelli and Hazlett, 2020): partial
  R-squared, robustness values, and bounds for a confounder ``k`` times as
  strong as an observed covariate.
- :func:`omitted_variable_bounds`: the same idea for doubly robust and
  partially linear estimators with any nuisance models (Chernozhukov,
  Cinelli, Newey, Sharma and Syrgkanis, 2022), from the estimator's scores.
  The estimators expose it as ``AIPW.sensitivity`` and ``DML.sensitivity``.
- :func:`e_value`: the minimum risk-ratio association a confounder would need
  with both treatment and outcome to explain an estimate away (VanderWeele and
  Ding, 2017).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..core.data import CausalData
from ..core.design import design_matrix, gram_inverse, is_collinear, orthonormal
from ..core.exceptions import NotIdentified
from ..core.graph import Graph
from ..core.identify import identify
from ..core.result import Check
from ..core.variables import VarKind


@dataclass(frozen=True)
class Sensitivity:
    """The result of a sensitivity analysis.

    ``scenarios`` has one row per hypothetical confounder: its strength
    (``r2dz_x``/``r2yz_dx`` for the linear analysis; ``cf_y``/``cf_d``/``rho``
    for the general one), the bounds on the estimate it allows
    (``estimate_lower``, ``estimate_upper``) and the confidence bounds
    (``ci_lower``, ``ci_upper``).
    """

    method: str
    estimate: float
    se: float
    robustness_value: float
    robustness_value_alpha: float
    scenarios: pd.DataFrame
    stats: dict = field(default_factory=dict)
    checks: tuple[Check, ...] = ()

    def summary(self) -> str:
        lines = [
            f"{self.method}: estimate {self.estimate:.4g} (se {self.se:.3g})",
            f"robustness value {self.robustness_value:.3f} (to explain the estimate away), "
            f"{self.robustness_value_alpha:.3f} (to make it insignificant)",
        ]
        lines += [f"[{c.status.value}] {c.name}: {c.message}" for c in self.checks]
        return "\n".join(lines)


# --------------------------------------------------------------------------- linear (Cinelli and Hazlett)
def ovb_bias(se: float, dof: int, r2dz_x: Any, r2yz_dx: Any) -> np.ndarray:
    """Largest change in an OLS coefficient from omitting ``Z`` with the given partial R-squared values.

    ``|b_short - b_long| = se * sqrt(dof * r2yz_dx * r2dz_x / (1 - r2dz_x))`` holds
    exactly in the sample when the partial R-squared values are those of ``Z``
    (Cinelli and Hazlett, 2020, Section 4); ``se`` and ``dof`` are from the
    regression without ``Z``.
    """
    r2d, r2y = np.asarray(r2dz_x, dtype=float), np.asarray(r2yz_dx, dtype=float)
    if np.any((r2d < 0) | (r2d >= 1) | (r2y < 0) | (r2y > 1)):
        raise ValueError("partial R-squared values must be in [0, 1) for the treatment and [0, 1] for the outcome")
    return se * np.sqrt(dof * r2y * r2d / (1 - r2d))


def robustness_value(t: float, dof: int, q: float = 1.0, alpha: float | None = None) -> float:
    """Partial R-squared that a confounder needs with both treatment and outcome to change the conclusion.

    Without ``alpha``: to reduce the estimate by ``100 q`` percent. With
    ``alpha``: to make the reduced estimate's ``1 - alpha`` interval include
    the reduced value (Cinelli and Hazlett, 2020, Section 5; same convention as
    sensemakr).
    """
    if q <= 0:
        raise ValueError("q must be positive")
    fq = q * abs(t) / np.sqrt(dof)
    if alpha is None:
        return float(0.5 * (np.sqrt(fq**4 + 4 * fq**2) - fq**2))
    f_crit = abs(stats.t.ppf(alpha / 2, dof - 1)) / np.sqrt(dof - 1)
    fqa = fq - f_crit
    if fqa < 0:
        return 0.0
    if fq > 1 / f_crit:
        return float((fq**2 - f_crit**2) / (1 + fq**2))
    return float(0.5 * (np.sqrt(fqa**4 + 4 * fqa**2) - fqa**2))


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    U, B = orthonormal(X)
    coef = U.T @ y
    rank = int((U != 0).any(axis=0).sum())
    return B @ coef, y - U @ coef, len(y) - rank


def _partial_r2(y: np.ndarray, full: np.ndarray, cols: Sequence[int]) -> float:
    """Partial R-squared of the columns ``cols`` of ``full`` in the regression of ``y`` on ``full``."""
    _, r_full, _ = _ols(y, full)
    keep = [i for i in range(full.shape[1]) if i not in set(cols)]
    _, r_short, _ = _ols(y, full[:, keep])
    rss_short = float(r_short @ r_short)
    return float(1 - (r_full @ r_full) / rss_short) if rss_short > 0 else 0.0


def linear_sensitivity(
    data: CausalData,
    contrast: tuple[Any, Any] | None = None,
    covariates: Iterable[Hashable] | None = None,
    graph: Graph | None = None,
    benchmarks: Iterable[Any] | None = None,
    kd: Any = (1, 2, 3),
    ky: Any = None,
    r2dz_x: Any = None,
    r2yz_dx: Any = None,
    q: float = 1.0,
    alpha: float = 0.05,
    reduce: bool = True,
) -> Sensitivity:
    """Cinelli-Hazlett sensitivity of the treatment coefficient in ``outcome ~ treatment + covariates``.

    Parameters
    ----------
    data : CausalData
        With treatment and outcome roles. A discrete treatment is reduced to
        the units in the two arms of ``contrast`` (default: last arm against
        the first) with ``D = 1`` for the first arm of the contrast; a
        continuous treatment is used as it is.
    covariates, graph
        The adjustment set: ``covariates``, else the graph's (through
        :func:`~causal_finder.core.identify.identify`), else the data's.
    benchmarks : covariates, optional
        Bound a confounder ``kd`` times as strong as each benchmark in
        explaining the treatment and ``ky`` times (default ``kd``) in
        explaining the outcome. A benchmark is a covariate name or a tuple of
        names (one-hot columns of a categorical covariate count as a group).
    r2dz_x, r2yz_dx : float or sequence, optional
        Scenarios given directly as partial R-squared values.
    q, alpha
        The robustness values are for reducing the estimate by ``100 q``
        percent, and for making it insignificant at level ``alpha``.
    reduce
        Whether confounding is assumed to move the estimate towards zero
        (default) or away from it.

    Notes
    -----
    Exact for the OLS coefficient: with the true partial R-squared values of
    an omitted confounder, the adjusted estimate is what the regression
    including it would give. It describes the linear regression, not a
    nonparametric effect; for AIPW or DML use their ``sensitivity`` method.
    """
    t_name, y_name = data.treatment, data.outcome
    if t_name is None or y_name is None:
        raise ValueError("the data needs treatment= and outcome= roles")
    if covariates is not None:
        adj = tuple(covariates)
    elif graph is not None:
        hidden = [n for n in graph.nodes if n not in set(data.specs)]
        ident = identify(graph, t_name, y_name, hidden=hidden)
        if ident.strategy not in ("backdoor", "no_effect"):
            raise NotIdentified(f"the graph gives no adjustment set for {t_name!r} -> {y_name!r}: {ident}")
        adj = tuple(sorted(ident.adjustment, key=str))
    else:
        adj = tuple(data.covariates)

    frame = data.frame
    spec = data.specs[t_name]
    if spec.levels is not None or spec.kind is VarKind.BINARY:
        levels = list(spec.levels) if spec.levels is not None else [0, 1]
        a, b = contrast if contrast is not None else (levels[-1], levels[0])
        for arm in (a, b):
            if arm not in levels:
                raise ValueError(f"{arm!r} is not an arm of {t_name!r}; arms are {levels}")
        rows = frame[t_name].isin([a, b]).to_numpy()
        d = (frame[t_name].to_numpy()[rows] == a).astype(float)
        label = f"{t_name}: {a} vs {b}"
    else:
        rows = np.ones(len(frame), dtype=bool)
        d = frame[t_name].to_numpy(dtype=float)
        label = str(t_name)
    sub = data.subset(rows)
    y = sub.frame[y_name].to_numpy(dtype=float)
    X, names = design_matrix(sub, adj)
    groups = {c: [i for i, n in enumerate(names) if n == str(c) or n.startswith(f"{c}=")] for c in adj}
    n = len(y)
    full = np.column_stack([d, np.ones(n), X])
    beta, resid, dof = _ols(y, full)
    if is_collinear(full):
        raise ValueError("the treatment or a covariate is collinear with the others; drop it first")
    if dof == 0:
        raise ValueError(f"{n} rows are too few for {full.shape[1]} coefficients")
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * gram_inverse(full)
    est, se = float(beta[0]), float(np.sqrt(cov[0, 0]))
    if se == 0:
        raise ValueError(f"{y_name!r} has no variation beyond the treatment and the covariates")
    t = est / se
    r2yd_x = t**2 / (t**2 + dof)
    rv = robustness_value(t, dof, q)
    rva = robustness_value(t, dof, q, alpha)
    t_crit = stats.t.ppf(1 - alpha / 2, dof - 1)

    def scenario(lbl: str, r2d: float, r2y: float) -> dict:
        r2d, r2y = float(r2d), float(min(r2y, 1.0))
        bias = float(ovb_bias(se, dof, r2d, r2y))
        moved = np.sign(est) * (abs(est) - bias) if reduce else np.sign(est) * (abs(est) + bias)
        new_se = se * np.sqrt((1 - r2y) / (1 - r2d)) * np.sqrt(dof / (dof - 1))
        return {
            "scenario": lbl,
            "r2dz_x": r2d,
            "r2yz_dx": r2y,
            "estimate_lower": est - bias,
            "estimate_upper": est + bias,
            "adjusted_estimate": float(moved),
            "adjusted_se": float(new_se),
            "adjusted_t": float(moved / new_se) if new_se > 0 else float("nan"),
            "ci_lower": float(moved - t_crit * new_se),
            "ci_upper": float(moved + t_crit * new_se),
        }

    rows_out: list[dict] = []
    bench_r2: dict[str, dict[str, float]] = {}
    if benchmarks is not None:
        kd_arr = np.atleast_1d(np.asarray(kd, dtype=float))
        ky_arr = kd_arr if ky is None else np.atleast_1d(np.asarray(ky, dtype=float))
        if ky_arr.shape != kd_arr.shape:
            raise ValueError("kd and ky must have the same length")
        dX = np.column_stack([np.ones(n), X])
        for bench in benchmarks:
            members = bench if isinstance(bench, tuple) else (bench,)
            cols = []
            for m in members:
                if m not in groups or not groups[m]:
                    raise KeyError(f"benchmark {m!r} is not in the adjustment set {list(adj)}")
                cols += groups[m]
            # partial R2 of the benchmark with the outcome (given D and the other covariates) and with D
            r2y_xj = _partial_r2(y, full, [c + 2 for c in cols])
            r2d_xj = _partial_r2(d, dX, [c + 1 for c in cols])
            name = "+".join(map(str, members))
            bench_r2[name] = {"r2yxj_dx": r2y_xj, "r2dxj_x": r2d_xj}
            for k_d, k_y in zip(kd_arr, ky_arr, strict=True):
                r2d = k_d * r2d_xj / (1 - r2d_xj)
                if r2d >= 1:
                    raise ValueError(f"kd = {k_d:g} for {name!r} implies r2dz_x >= 1; use a smaller kd")
                r2zxj = k_d * r2d_xj**2 / ((1 - k_d * r2d_xj) * (1 - r2d_xj))
                if r2zxj >= 1:
                    raise ValueError(f"kd = {k_d:g} for {name!r} is impossible; use a smaller kd")
                r2y = ((np.sqrt(k_y) + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2 * (r2y_xj / (1 - r2y_xj))
                rows_out.append(scenario(f"{k_d:g}x {name}", r2d, r2y))
    if r2dz_x is not None or r2yz_dx is not None:
        if r2dz_x is None or r2yz_dx is None:
            raise ValueError("give both r2dz_x and r2yz_dx")
        for r2d, r2y in zip(np.atleast_1d(r2dz_x), np.atleast_1d(r2yz_dx), strict=True):
            rows_out.append(scenario(f"r2dz_x={r2d:g}, r2yz_dx={r2y:g}", r2d, r2y))
    scen = pd.DataFrame(rows_out).set_index("scenario") if rows_out else pd.DataFrame()

    checks = [_robustness_check(rv, rva, q, alpha)]
    if bench_r2 and len(scen):
        checks.append(_benchmark_check(scen, est, reduce))
    return Sensitivity(
        method=f"linear regression (Cinelli-Hazlett), {label}",
        estimate=est,
        se=se,
        robustness_value=rv,
        robustness_value_alpha=rva,
        scenarios=scen,
        stats={"dof": dof, "t": t, "partial_r2_yd_x": r2yd_x, "q": q, "alpha": alpha, "benchmarks": bench_r2},
        checks=tuple(checks),
    )


def _robustness_check(rv: float, rva: float, q: float, alpha: float) -> Check:
    share = "explain it away" if q == 1 else f"reduce it by {100 * q:g}%"
    return Check(
        "robustness_value",
        "pass",
        {"rv": rv, "rv_alpha": rva},
        message=f"a confounder explaining {100 * rv:.1f}% of the residual variance of both treatment and outcome "
        f"would {share}; {100 * rva:.1f}% would make it insignificant at {alpha:g}",
    )


def _benchmark_check(scen: pd.DataFrame, est: float, reduce: bool) -> Check:
    crosses = scen[(scen["ci_lower"] <= 0) & (scen["ci_upper"] >= 0)]
    flips = scen[np.sign(scen["adjusted_estimate"]) != np.sign(est)]
    if len(flips):
        status, msg = "warn", f"a confounder like {flips.index[0]!r} would reverse the sign of the estimate"
    elif len(crosses):
        status, msg = "warn", f"a confounder like {crosses.index[0]!r} would make the estimate insignificant"
    else:
        status, msg = "pass", "the estimate stays significant under every benchmarked confounder"
    return Check(
        "benchmarked_confounding",
        status,
        {"flips": list(flips.index), "insignificant": list(crosses.index)},
        message=msg,
    )


# --------------------------------------------------------------------------- general (Chernozhukov et al.)
@dataclass(frozen=True)
class ScoreElements:
    """What one cross-fitting repetition contributes to the general bounds.

    ``theta`` is the estimate and ``psi`` its influence function (oriented so
    that ``theta_hat - theta`` is about ``mean(psi)``). ``sigma2_i`` and
    ``nu2_i`` are unit-level terms whose means estimate ``sigma^2 = E[(Y -
    g)^2]`` (the outcome's residual variance) and ``nu^2 = E[alpha^2]`` (the
    second moment of the Riesz representer, ``alpha = 1{T=a}/e_a -
    1{T=b}/e_b`` for the ATE). ``psi_sigma2`` and ``psi_nu2`` are their
    influence functions; by default ``x_i - mean(x)``.
    """

    theta: float
    psi: np.ndarray
    sigma2_i: np.ndarray
    nu2_i: np.ndarray
    psi_nu2: np.ndarray | None = None

    @property
    def sigma2(self) -> float:
        return float(np.mean(self.sigma2_i))

    @property
    def nu2(self) -> float:
        return float(np.mean(self.nu2_i))


def _bound_one(el: ScoreElements, strength: float, z: float) -> dict:
    s2, n2 = el.sigma2, el.nu2
    S = np.sqrt(max(s2 * n2, 0.0))
    psi_s2 = el.sigma2_i - s2
    psi_n2 = el.psi_nu2 if el.psi_nu2 is not None else el.nu2_i - n2
    psi_S = (s2 * psi_n2 + n2 * psi_s2) / (2 * S) if S > 0 else np.zeros_like(psi_s2)
    n = len(el.psi)
    lo, hi = el.theta - strength * S, el.theta + strength * S
    se_lo = float(np.sqrt(np.mean((el.psi - strength * psi_S) ** 2) / n))
    se_hi = float(np.sqrt(np.mean((el.psi + strength * psi_S) ** 2) / n))
    return {"lo": lo, "hi": hi, "se_lo": se_lo, "se_hi": se_hi, "ci_lo": lo - z * se_lo, "ci_hi": hi + z * se_hi}


def _median_se(thetas: np.ndarray, ses: np.ndarray) -> tuple[float, float]:
    th = float(np.median(thetas))
    return th, float(np.sqrt(np.median(ses**2 + (thetas - th) ** 2)))


def confounding_strength(cf_y: float, cf_d: float, rho: float = 1.0) -> float:
    """``|rho| * sqrt(cf_y * cf_d / (1 - cf_d))``: the multiplier of ``sqrt(sigma^2 nu^2)`` in the bias bound."""
    if not 0 <= cf_y <= 1 or not 0 <= cf_d < 1:
        raise ValueError("cf_y and cf_d are shares of variance, cf_y in [0, 1] and cf_d in [0, 1)")
    if not -1 <= rho <= 1:
        raise ValueError("rho is a correlation in [-1, 1]")
    return float(abs(rho) * np.sqrt(cf_y * cf_d / (1 - cf_d)))


def _bounds(elements: Sequence[ScoreElements], strength: float, level: float) -> dict:
    z = stats.norm.ppf(level)
    parts = [_bound_one(el, strength, z) for el in elements]
    lo = np.array([p["lo"] for p in parts])
    hi = np.array([p["hi"] for p in parts])
    lo_th, lo_se = _median_se(lo, np.array([p["se_lo"] for p in parts]))
    hi_th, hi_se = _median_se(hi, np.array([p["se_hi"] for p in parts]))
    return {
        "estimate_lower": lo_th,
        "estimate_upper": hi_th,
        "se_lower": lo_se,
        "se_upper": hi_se,
        "ci_lower": float(np.median([p["ci_lo"] for p in parts])),
        "ci_upper": float(np.median([p["ci_hi"] for p in parts])),
    }


def omitted_variable_bounds(
    elements: Sequence[ScoreElements],
    cf_y: Any = 0.03,
    cf_d: Any = 0.03,
    rho: Any = 1.0,
    level: float = 0.95,
    null: float = 0.0,
    labels: Sequence[str] | None = None,
    scale: float = 1.0,
) -> Sensitivity:
    """Bounds on a doubly robust or partially linear estimate under a hidden confounder.

    A confounder that explains a share ``cf_y`` of the outcome's residual
    variance and changes the Riesz representer's second moment by a share
    ``cf_d`` (for a binary treatment, roughly the share of the residual
    variation in treatment odds it explains), with correlation ``rho`` between
    the two gaps, moves the estimate by at most
    ``|rho| sqrt(cf_y cf_d / (1 - cf_d)) sqrt(sigma^2 nu^2)``
    (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis, 2022). ``rho = 1``
    is the worst case. Several scenarios can be given as sequences.

    Confidence bounds are one-sided at ``level`` for each end (so the interval
    ``[ci_lower, ci_upper]`` covers the identified set with probability at
    least ``2 level - 1``), as in DoubleML. Robustness values are the common
    strength ``cf_y = cf_d`` at which the bound (``rv``) or its confidence
    bound (``rv_alpha``) reaches ``null``, at the first scenario's ``rho`` (as
    DoubleML does with its ``rho``).

    The standard errors of the bounds come from the influence functions of
    the estimate and of ``sqrt(sigma^2 nu^2)``: for the lower bound,
    ``psi - strength * psi_S``. DoubleML 0.11 combines the bias term with the
    score divided by its (negative) Jacobian, which gives the same two numbers
    with lower and upper exchanged; see docs/sensitivity.md.

    ``scale`` multiplies the estimate and bounds (a negative scale swaps them),
    for contrasts reported in another direction or unit.
    """
    if not elements:
        raise ValueError("no score elements")
    if not 0.5 < level < 1:
        raise ValueError("level must be in (0.5, 1)")
    cf_ys, cf_ds, rhos = np.broadcast_arrays(
        np.atleast_1d(np.asarray(cf_y, float)),
        np.atleast_1d(np.asarray(cf_d, float)),
        np.atleast_1d(np.asarray(rho, float)),
    )
    thetas = np.array([el.theta for el in elements])
    ses = np.array([float(np.sqrt(np.mean(el.psi**2) / len(el.psi))) for el in elements])
    est, se = _median_se(thetas, ses)
    if not (np.isfinite(est) and np.isfinite(se)):
        raise ValueError("there is no valid estimate to test; see the diagnostics of estimate()")
    rows = []
    for i, (cy, cd, r) in enumerate(zip(cf_ys, cf_ds, rhos, strict=True)):
        b = _bounds(elements, confounding_strength(cy, cd, r), level)
        row = {"scenario": labels[i] if labels is not None else f"cf_y={cy:g}, cf_d={cd:g}, rho={r:g}"}
        row.update({"cf_y": float(cy), "cf_d": float(cd), "rho": float(r)})
        row.update(_rescale(b, scale))
        rows.append(row)
    scen = pd.DataFrame(rows).set_index("scenario")

    # robustness values: the common strength c = cf_y = cf_d (rho = 1) at which the bound reaches null
    null_theta = null / scale
    side = "estimate_upper" if null_theta > est else "estimate_lower"
    ci_side = "ci_upper" if side == "estimate_upper" else "ci_lower"

    rv_rho = float(rhos[0])

    def gap(c: float, key: str) -> float:
        return _bounds(elements, confounding_strength(c, c, rv_rho), level)[key] - null_theta

    start = 1.0 if side == "estimate_lower" else -1.0
    rv = _root(lambda c: gap(c, side), start)
    rva = _root(lambda c: gap(c, ci_side), start)
    s2 = float(np.median([el.sigma2 for el in elements]))
    n2 = float(np.median([el.nu2 for el in elements]))
    return Sensitivity(
        method="omitted-variable bounds (Chernozhukov et al., 2022)",
        estimate=float(est * scale),
        se=float(se * abs(scale)),
        robustness_value=rv,
        robustness_value_alpha=rva,
        scenarios=scen,
        stats={"sigma2": s2, "nu2": n2, "level": level, "null": null, "rv_rho": rv_rho},
        checks=(_robustness_check(rv, rva, 1.0, 2 * (1 - level)),),
    )


def _rescale(b: dict, scale: float) -> dict:
    if scale == 1.0:
        return b
    lo, hi = b["estimate_lower"] * scale, b["estimate_upper"] * scale
    clo, chi = b["ci_lower"] * scale, b["ci_upper"] * scale
    slo, shi = b["se_lower"] * abs(scale), b["se_upper"] * abs(scale)
    if scale < 0:
        lo, hi, clo, chi, slo, shi = hi, lo, chi, clo, shi, slo
    return {
        "estimate_lower": lo,
        "estimate_upper": hi,
        "se_lower": slo,
        "se_upper": shi,
        "ci_lower": clo,
        "ci_upper": chi,
    }


def _root(f, start_sign: float) -> float:
    """Smallest c in [0, 1) with f(c) = 0, for f that starts with sign ``start_sign`` and moves towards zero.

    0 when the bound is already at or past the null without confounding; 1
    when even a confounder explaining everything leaves it short.
    """
    f0 = f(0.0)
    if f0 == 0 or np.sign(f0) != start_sign:
        return 0.0
    hi = 1 - 1e-9  # cf_d must stay below 1
    if np.sign(f(hi)) == start_sign:
        return 1.0
    return float(optimize.brentq(f, 0.0, hi, xtol=1e-12))


# --------------------------------------------------------------------------- E-values
def _threshold(rr: float, null: float = 1.0) -> float:
    if rr <= 1:
        rr, null = 1 / rr, 1 / null
    if null <= rr:
        return float((rr + np.sqrt(rr * (rr - null))) / null)
    ratio = null / rr
    return float(ratio + np.sqrt(ratio * (ratio - 1)))


def e_value(
    estimate: Any,
    ci: tuple[float, float] | None = None,
    kind: str = "rr",
    sd: float | None = None,
    se: float | None = None,
    baseline: float | None = None,
    rare: bool | None = None,
) -> dict[str, float | None]:
    """E-value for an estimate and the limit of its interval closest to the null (VanderWeele and Ding, 2017).

    The E-value is the minimum risk ratio that a hidden confounder would need
    with both the treatment and the outcome, beyond the measured covariates,
    to explain the estimate away. 1 means no confounding is needed.

    ``estimate`` is a number or an effect result (then ``ci`` and ``se``
    default to its own). ``kind`` says what it is:

    - ``"rr"``: a risk or rate ratio.
    - ``"or"``: an odds ratio (``rare=True`` treats it as a risk ratio,
      otherwise its square root is used, for outcomes above about 15%).
    - ``"hr"``: a hazard ratio (``rare`` as for odds ratios).
    - ``"smd"``: a standardised mean difference ``d``, with ``RR = exp(0.91 d)``;
      pass ``se`` (of ``d``) for the interval limit.
    - ``"difference"``: a mean difference; divided by the outcome's ``sd``,
      then as ``"smd"``.
    - ``"risk_difference"``: an effect on a probability; ``baseline`` is the
      control arm's risk, and ``RR = (baseline + estimate) / baseline``
      (ignoring the uncertainty in ``baseline``).

    These conversions are approximations except for ``"rr"``.
    """
    if hasattr(estimate, "estimate") and hasattr(estimate, "uncertainty"):
        res = estimate
        estimate = float(res.estimate)
        if ci is None:
            ci = tuple(res.ci())
        if se is None and res.uncertainty is not None:
            se = float(np.asarray(res.uncertainty.se))
    est = float(estimate)
    lo, hi = (float(ci[0]), float(ci[1])) if ci is not None else (None, None)
    kind = kind.lower()
    if kind == "difference":
        if sd is None or sd <= 0:
            raise ValueError("a mean difference needs the outcome's standard deviation, sd=")
        est = est / sd
        se = se / sd if se is not None else None
        kind = "smd"
    if kind == "smd":
        rr = np.exp(0.91 * est)
        if se is not None:
            lo, hi = float(np.exp(0.91 * est - 1.78 * se)), float(np.exp(0.91 * est + 1.78 * se))
        else:
            lo = hi = None
        est = float(rr)
    elif kind == "risk_difference":
        if baseline is None or not 0 < baseline < 1:
            raise ValueError("a risk difference needs the control arm's risk, baseline= in (0, 1)")
        conv = lambda v: (baseline + v) / baseline  # noqa: E731
        if baseline + est <= 0:
            raise ValueError("baseline + estimate must be a positive risk")
        est = conv(est)
        lo = max(conv(lo), 1e-12) if lo is not None else None
        hi = max(conv(hi), 1e-12) if hi is not None else None
    elif kind in ("or", "hr"):
        if rare is None:
            raise ValueError("say whether the outcome is rare (under about 15%): rare=True or rare=False")
        if kind == "or":
            conv = (lambda v: v) if rare else np.sqrt
        else:
            conv = (lambda v: v) if rare else (lambda v: (1 - 0.5 ** np.sqrt(v)) / (1 - 0.5 ** np.sqrt(1 / v)))
        est = float(conv(est))
        lo = float(conv(lo)) if lo is not None else None
        hi = float(conv(hi)) if hi is not None else None
    elif kind != "rr":
        raise ValueError("kind is one of 'rr', 'or', 'hr', 'smd', 'difference', 'risk_difference'")
    if est <= 0:
        raise ValueError("ratios must be positive")
    e_est = _threshold(est)
    e_ci = None
    if lo is not None and hi is not None:
        if est > 1:
            e_ci = 1.0 if lo <= 1 else _threshold(lo)
        elif est < 1:
            e_ci = 1.0 if hi >= 1 else _threshold(hi)
        else:
            e_ci = 1.0
    return {"risk_ratio": est, "rr_lower": lo, "rr_upper": hi, "e_value": e_est, "e_value_ci": e_ci}


def benchmark_strength(long: Sequence[ScoreElements], short: Sequence[ScoreElements], var_y: float) -> dict[str, float]:
    """Confounding strength of an observed covariate: what omitting it does to the general bounds' terms.

    ``long`` are the score elements with the covariate, ``short`` without it
    (same folds). Returns ``cf_y``, ``cf_d``, ``rho`` and the change in the
    estimate ``delta``, as defined by Chernozhukov et al. (2022) and computed
    by DoubleML's ``sensitivity_benchmark`` (medians over repetitions).
    """
    cf_y, cf_d, rho, delta = [], [], [], []
    for lo, sh in zip(long, short, strict=True):
        r2_long, r2_short = 1 - lo.sigma2 / var_y, 1 - sh.sigma2 / var_y
        cf_y.append(float(np.clip((r2_long - r2_short) / (1 - r2_long), 0, 1)))
        r2_riesz = sh.nu2 / lo.nu2
        cf_d.append(float(np.clip((1 - r2_riesz) / r2_riesz, 0, 1)))
        dt = sh.theta - lo.theta
        var_g, var_r = sh.sigma2 - lo.sigma2, lo.nu2 - sh.nu2
        denom = np.sqrt(var_g * var_r) if var_g > 0 and var_r > 0 else 0.0
        rho.append(float(np.sign(dt) * np.clip(abs(dt) / denom, 0, 1)) if denom > 0 else float(np.sign(dt)))
        delta.append(float(dt))
    return {k: float(np.median(v)) for k, v in (("cf_y", cf_y), ("cf_d", cf_d), ("rho", rho), ("delta", delta))}
