# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Policy learning under budgets and capacities, and doubly robust off-policy evaluation.

A policy gives each unit one arm. Its value is the mean outcome if every
unit got the arm the policy gives it, ``V(pi) = E[Y(pi(X))]``.

- :func:`solve_assignment`: the best assignment of arms to a list of units
  given per-unit gains, subject to an average budget and per-arm shares
  (a linear programme; at most one unit per constraint is left fractional
  and is given the control arm). Its dual prices turn it into a rule,
  ``pi(x) = argmax_k gain_k(x) - lambda cost_k - nu_k``, that applies to new
  units.
- :class:`DRPolicyLearner`: plug-in policy from a CATE learner (by default
  the doubly robust learner), with the constraints solved on the fitting
  population.
- :class:`PolicyTree`: an interpretable depth-1 or depth-2 tree, found by
  exhaustive search over binned split points on doubly robust scores
  (Athey and Wager, 2021), with an optional budget.
- :func:`evaluate_policies`: doubly robust (AIPW) estimates of the value of
  fixed policies on held-out rows, with influence-function intervals and
  paired differences (Dudik, Langford and Li, 2011).

Learning a policy and estimating its value on the same rows overstates the
value (the policy is chosen where the noise is favourable), so the learners
report the assignment, not a value, and ``evaluate_policies`` refuses rows a
policy was fitted on unless ``allow_in_sample=True``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats
from sklearn.base import clone

from ..core.base import Estimator
from ..core.data import CausalData
from ..core.design import design_matrix
from ..core.graph import Graph
from ..core.query import Policy, Query
from ..core.random import check_random_state
from ..core.result import Assumption, Check, Diagnostics, Provenance, Result, Uncertainty, check_no_leakage
from ..estimation._common import base_assumptions, interference_check, prepare
from ..estimation.ate import crossfit_arms, model_matrix
from ..estimation.cate import DRLearner
from ..estimation.nuisance import describe, make_model

__all__ = [
    "Assignment",
    "solve_assignment",
    "PolicyRule",
    "PolicyResult",
    "DRPolicyLearner",
    "PolicyTree",
    "PolicyEvaluation",
    "evaluate_policies",
]

#: Above this many unit-arm pairs the assignment LP is refused (memory and time); use the rule instead.
MAX_LP_CELLS = 2_000_000
#: A doubly robust score with a policy propensity below this is flagged as leaning on extrapolation.
EXTREME = 0.05


# ---------------------------------------------------------------------- assignment
@dataclass(frozen=True)
class Assignment:
    """The solution of :func:`solve_assignment`.

    ``arms`` are arm codes per unit; ``budget_price`` (``lambda``) and
    ``share_prices`` (``nu``, one per arm) are the dual prices of the
    constraints, so ``argmax_k gain_k - lambda cost_k - nu_k`` is the rule
    the solution came from. An arm that costs more for one unit than the
    whole budget has an infinite share price: these units cannot tell who
    should get it, so the rule gives it to nobody. ``n_fractional`` units were split between arms
    by the linear programme and were given the control arm.
    """

    arms: np.ndarray
    objective: float
    budget_price: float
    share_prices: np.ndarray
    n_fractional: int
    mean_cost: float
    shares: np.ndarray


def _vectors(K: int, cost, max_share, allowed, control: int):
    c = np.zeros(K) if cost is None else np.asarray(cost, dtype=float)
    q = np.full(K, np.inf) if max_share is None else np.asarray(max_share, dtype=float)
    ok = np.ones(K, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
    if c.shape != (K,) or q.shape != (K,) or ok.shape != (K,):
        raise ValueError("cost, max_share and allowed have one entry per arm")
    if not ok[control]:
        raise ValueError("the control arm must be allowed")
    if c[control] != 0 or np.isfinite(q[control]):
        raise ValueError("the control arm costs nothing and has no share limit, so the constraints can always be met")
    c = np.where(ok, c, 0.0)  # an arm that is not allowed may have any cost, also an infinite one
    if not np.isfinite(c).all():
        raise ValueError("the cost of an allowed arm must be finite")
    return c, q, ok


def rule_arms(gains: np.ndarray, cost, budget_price: float, share_prices, allowed, control: int) -> np.ndarray:
    """``argmax_k gain_k - lambda cost_k - nu_k`` over the allowed arms; ties go to the control, then the cheaper."""
    G = np.asarray(gains, dtype=float)
    K = G.shape[1]
    c, _, ok = _vectors(K, cost, None, allowed, control)
    nu = np.zeros(K) if share_prices is None else np.asarray(share_prices, dtype=float)
    ok = ok & np.isfinite(nu)
    c, nu = np.where(ok, c, 0.0), np.where(ok, nu, 0.0)
    adj = G - budget_price * c - nu
    size = np.abs(G) + np.abs(budget_price * c) + np.abs(nu)  # adj is rounded relative to these
    adj[:, ~ok] = -np.inf
    top = adj.argmax(axis=1)[:, None]
    best = np.take_along_axis(adj, top, axis=1)
    tie = adj >= best - 1e-12 * (size + np.take_along_axis(size, top, axis=1))
    order = np.lexsort((np.arange(K), c, np.arange(K) != control))  # control first, then cheaper
    rank = np.empty(K, dtype=int)
    rank[order] = np.arange(K)
    return np.where(tie, rank, K).argmin(axis=1)


def _gain_unit(gain: np.ndarray, allowed: np.ndarray) -> float:
    """A power of two near the typical positive gain, of the arm where that is smallest.

    So neither an arm with huge losses nor one with huge gains hides the
    differences between the others. Arms with only rounding-size gains (below
    1e-9 of the largest) are left out.
    """
    typical = np.array([np.median(g[g > 0]) for g in gain.T[allowed] if (g > 0).any()])
    if not typical.size:
        return 1.0
    return float(2.0 ** np.round(np.log2(typical[typical >= 1e-9 * typical.max()].min())))


def solve_assignment(
    gains: np.ndarray,
    cost: Iterable[float] | None = None,
    budget_per_unit: float | None = None,
    max_share: Iterable[float] | None = None,
    allowed: Iterable[bool] | None = None,
    control: int = 0,
) -> Assignment:
    """Give each unit one arm to maximise the mean gain, within an average budget and per-arm shares.

    ``gains`` is ``n x K``: the expected outcome of each arm for each unit,
    or its gain over the control (the solution is the same). Without
    constraints each unit gets its best allowed arm. With them the linear
    programme is solved (HiGHS); its solution has at most one fractional unit
    per binding constraint, and those units get the control arm, which keeps
    every constraint met.

    >>> g = np.array([[0.0, 3.0], [0.0, 2.0], [0.0, 1.0], [0.0, -1.0]])
    >>> solve_assignment(g, cost=[0, 1], budget_per_unit=0.5).arms.tolist()
    [1, 1, 0, 0]
    """
    G = np.asarray(gains, dtype=float)
    if G.ndim != 2 or not np.isfinite(G).all():
        raise ValueError("gains is a finite n x K array")
    n, K = G.shape
    c, q, ok = _vectors(K, cost, max_share, allowed, control)
    if budget_per_unit is not None and budget_per_unit < 0:
        raise ValueError("budget_per_unit must be non-negative")
    rows_b = [] if budget_per_unit is None else [(c, float(budget_per_unit))]
    rows_q = [(k, float(q[k])) for k in range(K) if np.isfinite(q[k]) and ok[k]]
    if not rows_b and not rows_q:
        arms = rule_arms(G, c, 0.0, None, ok, control)
        return _assignment(G, arms, c, K, 0.0, np.zeros(K), 0)
    if n * K > MAX_LP_CELLS:
        raise MemoryError(
            f"{n} units x {K} arms is too large for the exact assignment; fit the rule on a sample "
            "(the dual prices carry over) and apply it with PolicyResult.assign"
        )
    # variables z[i, k] flattened row-major; maximise total gain -> minimise -gain. HiGHS has absolute tolerances, so
    # gains are in units in which they are about 1 and costs in units of the budget. An arm
    # whose cost for one unit is over the whole budget is left out, unless an arm with a negative cost could pay for it
    fits = ok.copy()
    if rows_b and (c >= 0).all():
        fits &= c <= n * budget_per_unit * (1 + 1e-9)
    gain = G - G[:, [control]]
    unit = _gain_unit(gain, fits)
    positive = c[c > 0]
    cost_unit = budget_per_unit or (positive.min() if positive.size else 1.0)
    scaled = gain / unit
    scaled = np.where(c >= 0, np.maximum(scaled, -1.0), scaled)  # a loss is never chosen, however large, unless it pays
    obj = -np.where(fits, scaled, 0.0).ravel()
    eq = sparse.kron(sparse.identity(n, format="csr"), np.ones((1, K)), format="csr")
    ub_rows, ub_rhs = [], []
    for vec, b in rows_b:
        ub_rows.append(sparse.csr_matrix(np.tile(np.where(fits, vec / cost_unit, 0.0), n)))
        ub_rhs.append(n * b / cost_unit)
    for k, share in rows_q:
        e = np.zeros(K)
        e[k] = 1.0
        ub_rows.append(sparse.csr_matrix(np.tile(e, n)))
        ub_rhs.append(n * share)
    bounds = np.tile(np.where(fits, 1.0, 0.0), n)
    res = optimize.linprog(
        obj,
        A_ub=sparse.vstack(ub_rows, format="csr"),
        b_ub=np.asarray(ub_rhs),
        A_eq=eq,
        b_eq=np.ones(n),
        bounds=np.column_stack([np.zeros(n * K), bounds]),
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"the assignment linear programme failed: {res.message}")
    Z = res.x.reshape(n, K)
    frac = Z.max(axis=1) < 1 - 1e-7
    arms = Z.argmax(axis=1)
    arms[frac] = control
    duals = -np.asarray(res.ineqlin.marginals, dtype=float)  # linprog minimises; prices are non-negative
    lam = float(duals[0]) * unit / cost_unit if rows_b else 0.0
    nu = np.zeros(K)
    for j, (k, _) in enumerate(rows_q):
        nu[k] = duals[len(rows_b) + j] * unit
    lam, nu = max(lam, 0.0), np.maximum(nu, 0.0)
    out = ok & ~fits
    if budget_per_unit == 0 and out.any():  # every arm with a cost is out: the price at which nobody would take one
        extra = gain[:, out] - lam * c[out] - (gain - lam * c - nu)[:, fits].max(axis=1, keepdims=True)
        lam += max(float((extra / c[out]).max()), 0.0)
    nu[out] = np.inf
    return _assignment(G, arms, c, K, lam, nu, int(frac.sum()))


def _assignment(G, arms, c, K, lam, nu, n_frac) -> Assignment:
    n = len(arms)
    return Assignment(
        arms=arms,
        objective=float(G[np.arange(n), arms].mean()),
        budget_price=float(lam),
        share_prices=nu,
        n_fractional=n_frac,
        mean_cost=float(c[arms].mean()),
        shares=np.bincount(arms, minlength=K) / n,
    )


# ---------------------------------------------------------------------- rules and results
@dataclass(frozen=True)
class PolicyRule:
    """A learned policy as a function of the covariates: ``rule(frame)`` gives each row an arm label.

    ``gains(frame)`` returns the ``n x K`` estimated gains over the control
    (the control column is 0). The rule is ``argmax_k gain_k - lambda cost_k
    - nu_k`` with the prices found on the fitting population; ``exact(frame)``
    instead solves the constraints exactly on the given rows.
    """

    arms: tuple
    control: int
    gains: Callable[[pd.DataFrame], np.ndarray]
    cost: np.ndarray
    allowed: np.ndarray
    budget_per_unit: float | None = None
    max_share: np.ndarray | None = None
    budget_price: float = 0.0
    share_prices: np.ndarray | None = None
    tree: Any = None

    def codes(self, data: Any) -> np.ndarray:
        frame = _frame_of(data)
        if self.tree is not None:
            return self.tree.predict(frame)
        return rule_arms(self.gains(frame), self.cost, self.budget_price, self.share_prices, self.allowed, self.control)

    def __call__(self, data: Any) -> pd.Series:
        frame = _frame_of(data)
        return pd.Series(np.asarray(self.arms, dtype=object)[self.codes(frame)], index=frame.index, name="arm")

    def exact(self, data: Any) -> pd.Series:
        """Solve the budget and shares exactly on these rows (constraints scale with the number of rows)."""
        if self.tree is not None:
            raise ValueError("a policy tree is a fixed rule; use the rule itself")
        frame = _frame_of(data)
        sol = solve_assignment(
            self.gains(frame), self.cost, self.budget_per_unit, self.max_share, self.allowed, self.control
        )
        return pd.Series(np.asarray(self.arms, dtype=object)[sol.arms], index=frame.index, name="arm")


def _frame_of(data: Any) -> pd.DataFrame:
    if isinstance(data, CausalData):
        return data.frame
    if isinstance(data, pd.DataFrame):
        return data
    raise TypeError("a policy is applied to a CausalData or a DataFrame")


@dataclass(frozen=True)
class PolicyResult(Result):
    """A learned policy. ``estimate`` is the share of fitting units given each arm.

    The policy's value is not estimated here: on the fitting rows it would be
    optimistic. Score it on held-out rows with :func:`evaluate_policies`.
    """

    rule: PolicyRule | None = None
    mean_cost: float | None = None

    def assign(self, data: Any, exact: bool = False) -> pd.Series:
        """Arm labels for new rows: by the rule (default), or by solving the constraints exactly on these rows."""
        if self.rule is None:
            raise ValueError("this policy result has no rule")
        return self.rule.exact(data) if exact else self.rule(data)

    def summary(self) -> str:
        lines = [f"{type(self).__name__}: {self.query.query_type} by {self.provenance.method or 'unknown method'}"]
        lines.append(f"  arms: {', '.join(f'{a}={s:.1%}' for a, s in self.estimate.items())}")
        if self.rule is not None and self.mean_cost is not None and self.rule.cost.any():
            lines.append(f"  mean cost per unit (fitting rows): {self.mean_cost:.4g}")
        if self.rule is not None and self.rule.tree is not None:
            lines.append("  tree:\n" + self.rule.tree.describe(indent=4))
        lines += [f"  [{c.status.value}] {c.name}: {c.message}" for c in self.diagnostics]
        lines += [f"  assumes {a.name} ({a.status})" for a in self.assumptions]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        out = super().to_dict()
        out["mean_cost"] = self.mean_cost
        if self.rule is not None:
            out["prices"] = {
                "budget": self.rule.budget_price,
                "shares": None
                if self.rule.share_prices is None
                else [float(v) if np.isfinite(v) else None for v in self.rule.share_prices],
            }
            if self.rule.tree is not None:
                out["tree"] = self.rule.tree.to_dict()
        return out


def _resolve_constraints(query: Policy, arms: tuple, control: int, label_code: Callable[[Any], int]):
    K = len(arms)
    if query.control is not None and label_code(query.control) != control:
        raise ValueError(
            f"fitted with control arm {arms[control]!r}; the query names {query.control!r}. Fit again with control="
        )
    allowed = np.ones(K, dtype=bool)
    if query.arms is not None:
        allowed[:] = False
        for a in query.arms:
            allowed[label_code(a)] = True
        allowed[control] = True
    cost = np.zeros(K)
    for a, c in query.cost.items():
        cost[label_code(a)] = float(c)
    if cost[control] != 0:
        raise ValueError("the control arm costs nothing in a policy; give the others' costs relative to it")
    share = np.full(K, np.inf)
    for a, s in query.max_share.items():
        k = label_code(a)
        if k == control:
            raise ValueError("the control arm is always allowed; it cannot have a max_share")
        share[k] = float(s)
    return cost, share, allowed


def _policy_assumptions(prep, graph_checked: bool) -> list[Assumption]:
    return base_assumptions(prep) + [
        Assumption("positivity: every allowed arm has a chance for every unit", testable=True, status="see overlap"),
        Assumption(
            "the population the policy is applied to resembles the fitting population",
            testable=True,
            status="assumed; the budget and shares hold on the fitting rows and in expectation elsewhere",
        ),
    ]


# ---------------------------------------------------------------------- plug-in learner
class DRPolicyLearner(Estimator):
    """Plug-in policy: estimate each arm's gain with a CATE learner, then assign under the constraints.

    The gains ``tau_k(x)`` come from ``cate_estimator`` (any meta-learner;
    default :class:`~causal_finder.estimation.DRLearner` with a boosted final
    model, whose nuisance models are cross-fitted). ``estimate(Policy(...))``
    solves the budget and shares on the fitting rows and keeps the dual
    prices, so the rule ``argmax_k tau_k(x) - lambda cost_k - nu_k`` applies
    to any new unit.

    Failure modes: a policy is only as good as the gains ranking; with
    unmeasured confounding or poor overlap the gains are biased and the
    policy with them. Choosing arms on estimated gains favours units whose
    gains were overestimated, so the value on the fitting rows is optimistic;
    evaluate on held-out rows.
    """

    def __init__(self, cate_estimator: Any = None, random_state: int | None = None) -> None:
        self.cate_estimator = cate_estimator
        self.random_state = random_state

    def _make_cate(self):
        if self.cate_estimator is None:
            return DRLearner(final_model="boosting", random_state=self.random_state)
        if not hasattr(self.cate_estimator, "predict"):
            raise TypeError("cate_estimator must be a CATE learner with predict() (for example DRLearner)")
        return clone(self.cate_estimator)

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        cate = self._make_cate()
        cate.fit(data, graph=graph)
        if not getattr(cate.prep_, "arms", None):
            raise ValueError("policy learning needs a discrete treatment")
        self.cate_ = cate
        self.prep_ = cate.prep_
        self.arms_ = tuple(cate.prep_.arms)
        self.control_ = int(cate.control_)
        self.frame_ = data.frame
        self.graph_checked_ = graph is not None

    def _gains(self, frame: pd.DataFrame) -> np.ndarray:
        tau = self.cate_.predict(frame)
        G = np.zeros((len(frame), len(self.arms_)))
        for k, label in enumerate(self.arms_):
            if k != self.control_:
                G[:, k] = tau[label].to_numpy()
        return G

    def _default_query(self) -> Query:
        return Policy(self.prep_.treatment, self.prep_.outcome)

    def _estimate(self, query: Query) -> Result:
        if not isinstance(query, Policy):
            raise TypeError("DRPolicyLearner answers Policy queries")
        _check_roles(query, self.prep_)
        cost, share, allowed = _resolve_constraints(query, self.arms_, self.control_, self.prep_.arm_code)
        G = self._gains(self.frame_)
        sol = solve_assignment(G, cost, query.budget_per_unit, share, allowed, self.control_)
        rule = PolicyRule(
            arms=self.arms_,
            control=self.control_,
            gains=self._gains,
            cost=cost,
            allowed=allowed,
            budget_per_unit=query.budget_per_unit,
            max_share=share,
            budget_price=sol.budget_price,
            share_prices=sol.share_prices,
        )
        by_rule = rule.codes(self.frame_)
        checks = [interference_check(self.prep_), *_constraint_checks(query, cost, share, by_rule, sol, len(G))]
        out = np.flatnonzero(np.isinf(sol.share_prices))
        if len(out) and query.budget_per_unit > 0:
            names = [self.arms_[k] for k in out]
            need = int(np.ceil(cost[out].max() / query.budget_per_unit))
            message = f"one unit of {names} costs more than the whole budget of the {len(G)} fitting rows, so the rule "
            message += f"never gives it, on any data; fit on at least {need} rows to consider it"
            checks.append(Check("unaffordable_arms", "warn", names, message=message))
        checks.append(
            Check(
                "value",
                "not_run",
                {"in_sample_estimated_gain": sol.objective},
                message="the value is not estimated on the fitting rows (it would be optimistic); "
                "use cf.futures.evaluate_policies on held-out rows",
            )
        )
        return _policy_result(
            query, self.arms_, by_rule, cost, rule, checks, _policy_assumptions(self.prep_, self.graph_checked_), self
        )


def _check_roles(query: Policy, prep) -> None:
    if query.treatment != prep.treatment or query.outcome != prep.outcome:
        raise ValueError(
            f"fitted for {prep.treatment!r} -> {prep.outcome!r}, but the query asks about "
            f"{query.treatment!r} -> {query.outcome!r}"
        )


def _constraint_checks(query: Policy, cost, share, codes, sol: Assignment | None, n: int) -> list[Check]:
    out = []
    if not query.constrained:
        return out
    mean_cost = float(cost[codes].mean())
    shares = np.bincount(codes, minlength=len(cost)) / n
    over_budget = query.budget_per_unit is not None and mean_cost > query.budget_per_unit * (1 + 1e-9) + 1e-12
    over_share = bool(np.any(shares > share + 1e-12))
    slack = 1.0 / max(n, 1)
    bad = over_budget and mean_cost > query.budget_per_unit + float(cost.max()) * len(cost) * slack
    bad = bad or bool(np.any(shares > share + len(cost) * slack))
    status = "fail" if bad else ("warn" if over_budget or over_share else "pass")
    out.append(
        Check(
            "constraints",
            status,
            {
                "mean_cost": mean_cost,
                "budget_per_unit": query.budget_per_unit,
                "shares": [float(s) for s in shares],
                "max_share": [None if not np.isfinite(s) else float(s) for s in share],
                "n_fractional": None if sol is None else sol.n_fractional,
            },
            message=(
                "the rule meets the budget and shares on the fitting rows"
                if status == "pass"
                else "the rule exceeds the budget or a share on the fitting rows by ties at the margin; "
                "use assign(..., exact=True) to meet them exactly on a given list"
                if status == "warn"
                else "the rule breaks the budget or a share on the fitting rows"
            ),
        )
    )
    return out


def _policy_result(query, arms, codes, cost, rule, checks, assumptions, method) -> PolicyResult:
    diag = Diagnostics()
    for c in checks:
        if c is not None:
            diag.add(c)
    shares = pd.Series(np.bincount(codes, minlength=len(arms)) / len(codes), index=list(arms), name="share")
    return PolicyResult(
        query=query,
        estimate=shares,
        uncertainty=None,
        diagnostics=diag,
        assumptions=tuple(assumptions),
        provenance=method._provenance(),
        rule=rule,
        mean_cost=float(cost[codes].mean()),
    )


# ---------------------------------------------------------------------- policy tree
@dataclass
class _Node:
    arm: int | None = None
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None


@dataclass
class _Tree:
    root: _Node
    names: list[str]
    labels: tuple
    encode: Callable[[pd.DataFrame], np.ndarray]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        X = self.encode(frame)
        out = np.empty(len(X), dtype=int)

        def walk(node: _Node, idx: np.ndarray) -> None:
            if node.arm is not None:
                out[idx] = node.arm
                return
            go_left = X[idx, node.feature] <= node.threshold
            walk(node.left, idx[go_left])
            walk(node.right, idx[~go_left])

        walk(self.root, np.arange(len(X)))
        return out

    def describe(self, indent: int = 0) -> str:
        lines: list[str] = []

        def walk(node: _Node, depth: int) -> None:
            pad = " " * (indent + 2 * depth)
            if node.arm is not None:
                lines.append(f"{pad}-> {self.labels[node.arm]}")
                return
            lines.append(f"{pad}if {self.names[node.feature]} <= {node.threshold:.4g}:")
            walk(node.left, depth + 1)
            lines.append(f"{pad}else:")
            walk(node.right, depth + 1)

        walk(self.root, 0)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        def conv(node: _Node) -> dict:
            if node.arm is not None:
                return {"arm": _plain(self.labels[node.arm])}
            return {
                "feature": self.names[node.feature],
                "threshold": float(node.threshold),
                "left": conv(node.left),
                "right": conv(node.right),
            }

        return conv(self.root)

    def depth(self) -> int:
        def d(node: _Node) -> int:
            return 0 if node.arm is not None else 1 + max(d(node.left), d(node.right))

        return d(self.root)


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def bin_features(X: np.ndarray, n_bins: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Bin each column by quantiles. ``x <= edges[t]`` exactly when ``bin <= t``.

    A column with at most ``n_bins`` distinct values gets one bin per value,
    so every split of the data is a candidate.
    """
    bins = np.empty(X.shape, dtype=np.int64)
    edges = []
    for j in range(X.shape[1]):
        x = X[:, j]
        uniq = np.unique(x)
        if len(uniq) <= n_bins:
            e = uniq[:-1]
        else:
            q = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1], method="inverted_cdf")
            e = np.unique(q)
            e = e[e < uniq[-1]]
        edges.append(e)
        bins[:, j] = np.searchsorted(e, x, side="left")
    return bins, edges


def _best_leaf(sums: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best allowed arm and its total reward for each leaf; ``sums`` has the arm on the last axis."""
    s = np.where(allowed, sums, -np.inf)
    arm = s.argmax(axis=-1)
    return np.take_along_axis(s, arm[..., None], axis=-1)[..., 0], arm


def _hist(b: np.ndarray, rewards: np.ndarray, B: int) -> np.ndarray:
    return np.column_stack([np.bincount(b, weights=rewards[:, k], minlength=B) for k in range(rewards.shape[1])])


def search_tree(
    rewards: np.ndarray, bins: np.ndarray, n_edges: list[int], depth: int, min_leaf: int, allowed: np.ndarray
) -> tuple[float, dict]:
    """Exhaustive search for the depth-1 or depth-2 tree with the largest total reward.

    Returns the total reward and a nested spec ``{"arm"}`` or
    ``{"feature", "cut", "left", "right"}`` (``cut`` is a bin index; left is
    ``bin <= cut``). Leaves smaller than ``min_leaf`` are not allowed (a leaf
    may always be kept unsplit).
    """
    n, K = rewards.shape
    p = bins.shape[1]
    total = rewards.sum(axis=0)
    root_leaf, root_arm = _best_leaf(total, allowed)
    best = (float(root_leaf), {"arm": int(root_arm)})
    if depth < 1 or n < 2 * min_leaf:
        return best
    nb = [e + 1 for e in n_edges]
    B = max(nb)
    if depth == 1:
        for j in range(p):
            H = _hist(bins[:, j], rewards, B)
            cnt = np.bincount(bins[:, j], minlength=B)
            C, N = np.cumsum(H, axis=0)[: nb[j] - 1], np.cumsum(cnt)[: nb[j] - 1]
            lv, la = _best_leaf(C, allowed)
            rv, ra = _best_leaf(total - C, allowed)
            val = np.where((N >= min_leaf) & (n - N >= min_leaf), lv + rv, -np.inf)
            if val.size and val.max() > best[0] + 1e-9 * (1 + abs(best[0])):
                t = int(val.argmax())
                best = (
                    float(val[t]),
                    {"feature": j, "cut": t, "left": {"arm": int(la[t])}, "right": {"arm": int(ra[t])}},
                )
        return best
    if depth != 2:
        raise ValueError("policy trees are searched exhaustively to depth 1 or 2")
    # 2-D cumulative sums for every ordered pair of features: C2[a, b, :] = reward of {bin_j1 <= a, bin_j2 <= b}
    for j1 in range(p):
        m1 = nb[j1] - 1
        if m1 < 1:
            continue
        # option per side: a leaf, or the best depth-1 split on any feature j2
        H1 = _hist(bins[:, j1], rewards, B)
        cnt1 = np.bincount(bins[:, j1], minlength=B)
        C1, N1 = np.cumsum(H1, axis=0)[:m1], np.cumsum(cnt1)[:m1]
        left_val, left_arm = _best_leaf(C1, allowed)
        right_val, right_arm = _best_leaf(total - C1, allowed)
        left_spec: list[dict] = [{"arm": int(a)} for a in left_arm]
        right_spec: list[dict] = [{"arm": int(a)} for a in right_arm]
        left_best, right_best = left_val.copy(), right_val.copy()
        for j2 in range(p):
            m2 = nb[j2] - 1
            if m2 < 1:
                continue
            idx = bins[:, j1] * B + bins[:, j2]
            H2 = np.column_stack([np.bincount(idx, weights=rewards[:, k], minlength=B * B) for k in range(K)])
            H2 = H2.reshape(B, B, K)
            cnt2 = np.bincount(idx, minlength=B * B).reshape(B, B)
            C2 = H2.cumsum(axis=0).cumsum(axis=1)  # [a, b]: bin1 <= a and bin2 <= b
            N2 = cnt2.cumsum(axis=0).cumsum(axis=1)
            colC, colN = C2[:, -1:], N2[:, -1:]  # bin1 <= a, any bin2
            # left child {bin1 <= a}: split into {bin2 <= b} and {bin2 > b}
            LL, LLn = C2[:m1, :m2], N2[:m1, :m2]
            LR, LRn = colC[:m1] - LL, colN[:m1] - LLn
            # right child {bin1 > a}
            RL = C2[-1:, :m2] - C2[:m1, :m2]
            RLn = N2[-1:, :m2] - N2[:m1, :m2]
            RR = (total - colC[:m1]) - RL
            RRn = (n - colN[:m1]) - RLn
            v1, a1 = _best_leaf(LL, allowed)
            v2, a2 = _best_leaf(LR, allowed)
            lsplit = np.where((LLn >= min_leaf) & (LRn >= min_leaf), v1 + v2, -np.inf)
            v3, a3 = _best_leaf(RL, allowed)
            v4, a4 = _best_leaf(RR, allowed)
            rsplit = np.where((RLn >= min_leaf) & (RRn >= min_leaf), v3 + v4, -np.inf)
            for a in range(m1):
                b = int(lsplit[a].argmax())
                if lsplit[a, b] > left_best[a] + 1e-9 * (1 + abs(left_best[a])):
                    left_best[a] = lsplit[a, b]
                    left_spec[a] = {
                        "feature": j2,
                        "cut": b,
                        "left": {"arm": int(a1[a, b])},
                        "right": {"arm": int(a2[a, b])},
                    }
                b = int(rsplit[a].argmax())
                if rsplit[a, b] > right_best[a] + 1e-9 * (1 + abs(right_best[a])):
                    right_best[a] = rsplit[a, b]
                    right_spec[a] = {
                        "feature": j2,
                        "cut": b,
                        "left": {"arm": int(a3[a, b])},
                        "right": {"arm": int(a4[a, b])},
                    }
        ok = (N1 >= min_leaf) & (n - N1 >= min_leaf)
        val = np.where(ok, left_best + right_best, -np.inf)
        if val.max() > best[0] + 1e-9 * (1 + abs(best[0])):
            a = int(val.argmax())
            best = (float(val[a]), {"feature": j1, "cut": a, "left": left_spec[a], "right": right_spec[a]})
    return best


def _to_node(spec: dict, edges: list[np.ndarray]) -> _Node:
    if "arm" in spec:
        return _Node(arm=spec["arm"])
    j = spec["feature"]
    return _Node(
        feature=j,
        threshold=float(edges[j][spec["cut"]]),
        left=_to_node(spec["left"], edges),
        right=_to_node(spec["right"], edges),
    )


class PolicyTree(Estimator):
    """A depth-1 or depth-2 policy tree on cross-fitted doubly robust scores (Athey and Wager, 2021).

    Each unit's score for arm ``k`` is
    ``Gamma_k = mu_k(x) + 1{T=k} (Y - mu_k(x)) / e_k(x)``, with outcome and
    propensity models cross-fitted; the mean of ``Gamma_{pi(x)}`` estimates
    the value of ``pi``. The tree with the largest total score is found by
    exhaustive search over ``n_bins`` quantile split points per feature
    (all split points when a feature has fewer distinct values). A budget is
    met with a price on cost, ``Gamma_k - lambda cost_k``, with ``lambda``
    found by bisection; per-arm shares are not supported (use
    :class:`DRPolicyLearner`).

    Split features default to the effect modifiers (the adjustment set);
    categorical features are one-hot encoded.
    """

    def __init__(
        self,
        depth: int = 2,
        covariates=None,
        split_features=None,
        control=None,
        outcome_model: Any = "boosting",
        propensity_model: Any = "linear",
        n_folds: int = 5,
        clip: float = 0.01,
        n_bins: int = 32,
        min_leaf: int | float = 0.05,
        random_state: int | None = None,
    ) -> None:
        self.depth = depth
        self.covariates = covariates
        self.split_features = split_features
        self.control = control
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.n_folds = n_folds
        self.clip = clip
        self.n_bins = n_bins
        self.min_leaf = min_leaf
        self.random_state = random_state

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.depth not in (1, 2):
            raise ValueError("depth is 1 or 2 (exhaustive search)")
        if not isinstance(self.n_folds, int | np.integer) or self.n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        if not 0 <= self.clip < 0.5:
            raise ValueError("clip must be in [0, 0.5)")
        prep = prepare(data, graph, self.covariates)
        if not prep.arms:
            raise ValueError("policy learning needs a discrete treatment")
        feats = tuple(self.split_features) if self.split_features is not None else tuple(prep.adjustment)
        if graph is not None:
            post = set(feats) & graph.descendants(prep.treatment)
            if post:
                raise ValueError(f"split features {sorted(map(str, post))} are affected by the treatment")
        for f in feats:
            if f in (prep.treatment, prep.outcome):
                raise ValueError("split features cannot include the treatment or the outcome")
        rng = check_random_state(self.random_state)
        seed = int(rng.integers(2**31 - 1))
        rep = crossfit_arms(
            data, prep, model_matrix(prep), self.n_folds, seed, self.outcome_model, self.propensity_model
        )
        e_raw = rep["e"]
        e = np.clip(e_raw, self.clip, 1 - self.clip)
        mu = rep["mu"]
        K = len(prep.arms)
        T = np.eye(K)[prep.t]
        self.scores_ = mu + T * (prep.y[:, None] - mu) / e
        self.e_ = e
        self.n_clipped_ = int(np.sum((e_raw < self.clip) | (e_raw > 1 - self.clip)))
        self.prep_ = prep
        self.arms_ = tuple(prep.arms)
        self.control_ = prep.arm_code(self.control) if self.control is not None else 0
        Xs, names = design_matrix(data, feats)
        if Xs.shape[1] == 0:
            raise ValueError("a policy tree needs at least one split feature")
        self.features_ = feats
        self.feature_names_ = names
        self.feature_specs_ = {f: data.specs[f] for f in feats}
        self.Xs_ = Xs
        self.bins_, self.edges_ = bin_features(Xs, self.n_bins)
        self.frame_ = data.frame
        self.graph_checked_ = graph is not None
        self.seed_ = seed

    def _encode(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features_ if c not in frame.columns]
        if missing:
            raise KeyError(f"the new data lacks {missing}")
        cd = CausalData(frame[list(self.features_)], types=self.feature_specs_)
        return design_matrix(cd, self.features_)[0]

    def _min_leaf(self) -> int:
        n = len(self.scores_)
        m = self.min_leaf
        return max(1, int(np.ceil(m * n)) if isinstance(m, float) and m < 1 else int(m))

    def _search(self, rewards: np.ndarray, allowed: np.ndarray) -> tuple[float, dict]:
        return search_tree(rewards, self.bins_, [len(e) for e in self.edges_], self.depth, self._min_leaf(), allowed)

    def _default_query(self) -> Query:
        return Policy(self.prep_.treatment, self.prep_.outcome)

    def _estimate(self, query: Query) -> Result:
        if not isinstance(query, Policy):
            raise TypeError("PolicyTree answers Policy queries")
        _check_roles(query, self.prep_)
        cost, share, allowed = _resolve_constraints(query, self.arms_, self.control_, self.prep_.arm_code)
        if np.isfinite(share).any():
            raise NotImplementedError("PolicyTree supports budget_per_unit only; for max_share use DRPolicyLearner")
        gain = self.scores_ - self.scores_[:, [self.control_]]
        unit = _gain_unit(gain, allowed)  # the search has tolerances suited to gains of about 1
        lam = 0.0
        _, spec = self._search(gain / unit, allowed)
        tree = self._tree(spec)
        codes = tree.predict(self.frame_)
        if query.budget_per_unit is not None and cost[codes].mean() > query.budget_per_unit * (1 + 1e-12):
            lam, spec = self._price_budget(gain / unit, cost / unit, allowed, query.budget_per_unit / unit)
            tree = self._tree(spec)
            codes = tree.predict(self.frame_)
        rule = PolicyRule(
            arms=self.arms_,
            control=self.control_,
            gains=lambda frame: np.zeros((len(frame), len(self.arms_))),
            cost=cost,
            allowed=allowed,
            budget_per_unit=query.budget_per_unit,
            budget_price=lam,
            share_prices=np.zeros(len(self.arms_)),
            tree=tree,
        )
        checks = [interference_check(self.prep_), *_constraint_checks(query, cost, share, codes, None, len(codes))]
        checks.append(
            Check(
                "value",
                "not_run",
                {"in_sample_score": float(self.scores_[np.arange(len(codes)), codes].mean())},
                message="the value is not estimated on the fitting rows (it would be optimistic); "
                "use cf.futures.evaluate_policies on held-out rows",
            )
        )
        checks.append(
            Check(
                "nuisance_models",
                "pass",
                {
                    "outcome_model": describe(make_model(self.outcome_model, self.prep_.outcome_kind)),
                    "propensity_model": describe(make_model(self.propensity_model, "categorical")),
                    "n_clipped": self.n_clipped_,
                },
                message="cross-fitted outcome and propensity models give the doubly robust scores",
            )
        )
        return _policy_result(
            query, self.arms_, codes, cost, rule, checks, _policy_assumptions(self.prep_, self.graph_checked_), self
        )

    def _tree(self, spec: dict) -> _Tree:
        return _Tree(_to_node(spec, self.edges_), list(self.feature_names_), self.arms_, self._encode)

    def _price_budget(self, G, cost, allowed, budget, iters: int = 40) -> tuple[float, dict]:
        """Bisect on the price of cost; keep the best tree (by unpenalised score) that meets the budget."""
        rng_g = float(G.max() - G.min())
        pos = cost[cost > 0]
        hi = (rng_g + 1.0) / pos.min() * 2 if pos.size else 0.0
        lo = 0.0
        n = len(G)
        best_val, best = -np.inf, None
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            _, spec = self._search(G - mid * cost, allowed)
            codes = self._tree(spec).predict(self.frame_)
            spend = cost[codes].mean()
            if spend <= budget * (1 + 1e-12):
                val = G[np.arange(n), codes].mean()
                if val > best_val:
                    best_val, best = val, (mid, spec)
                hi = mid
            else:
                lo = mid
        if best is None:  # the largest price assigns cost-free arms everywhere
            _, spec = self._search(G - hi * cost, allowed)
            best = (hi, spec)
        return best


# ---------------------------------------------------------------------- off-policy evaluation
@dataclass(frozen=True)
class PolicyEvaluation(Result):
    """Doubly robust values of fixed policies on held-out rows.

    ``estimate`` is a table with one row per policy: ``value`` (mean outcome
    under the policy), ``se``, the share of units given each arm and, with
    costs, ``mean_cost``. ``uncertainty`` gives intervals for the values;
    :meth:`difference` compares two policies on the same rows (paired).
    """

    scores: pd.DataFrame | None = field(default=None, repr=False)
    in_sample: bool = False

    def value(self, policy: Hashable) -> float:
        return float(self.estimate.loc[policy, "value"])

    def interval(self, policy: Hashable, level: float = 0.95) -> tuple[float, float]:
        row = self.estimate.loc[policy]
        z = stats.norm.ppf(0.5 + level / 2)
        return float(row["value"] - z * row["se"]), float(row["value"] + z * row["se"])

    def difference(self, policy: Hashable, baseline: Hashable, level: float = 0.95) -> dict[str, float]:
        """Value of ``policy`` minus ``baseline``, with a paired influence-function interval."""
        d = (self.scores[policy] - self.scores[baseline]).to_numpy()
        est = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        z = stats.norm.ppf(0.5 + level / 2)
        return {"estimate": est, "se": se, "lo": est - z * se, "hi": est + z * se}

    def summary(self) -> str:
        head = super().summary().split("\n")[0]
        lines = [head + (" (in-sample, optimistic)" if self.in_sample else "")]
        z = stats.norm.ppf(0.975)
        for name, row in self.estimate.iterrows():
            lines.append(
                f"  {name}: {row['value']:.4g} [{row['value'] - z * row['se']:.4g}, {row['value'] + z * row['se']:.4g}]"
            )
        for c in self.diagnostics:
            lines.append(f"  [{c.status.value}] {c.name}: {c.message}")
        for a in self.assumptions:
            lines.append(f"  assumes {a.name} ({a.status})")
        return "\n".join(lines)


def _policy_codes(policy: Any, frame: pd.DataFrame, prep, allow_in_sample: bool) -> tuple[np.ndarray, bool]:
    in_sample = False
    if isinstance(policy, PolicyResult):
        in_sample = check_no_leakage(policy.provenance, frame.index, allow_in_sample)
        labels = policy.assign(frame)
    elif isinstance(policy, PolicyRule):
        labels = policy(frame)
    elif callable(policy):
        labels = policy(frame)
    elif isinstance(policy, pd.Series | np.ndarray | list):
        labels = policy
    else:  # one arm for everyone
        labels = [policy] * len(frame)
    if isinstance(labels, pd.Series) and isinstance(policy, pd.Series):
        labels = labels.reindex(frame.index)
        if labels.isna().any():
            raise ValueError("a policy given as a Series must have an arm for every evaluated row")
    labels = list(np.asarray(labels, dtype=object))
    if len(labels) != len(frame):
        raise ValueError(f"the policy gave {len(labels)} arms for {len(frame)} rows")
    return np.array([prep.arm_code(a) for a in labels], dtype=int), in_sample


def evaluate_policies(
    data: CausalData,
    policies: Mapping[Hashable, Any],
    *,
    graph: Graph | None = None,
    covariates=None,
    cost: Mapping[Any, float] | None = None,
    outcome_model: Any = "boosting",
    propensity_model: Any = "linear",
    n_folds: int = 5,
    clip: float = 0.01,
    include_observed: bool = True,
    allow_in_sample: bool = False,
    random_state: int | None = None,
) -> PolicyEvaluation:
    """Doubly robust (AIPW) value of each policy on ``data``, which should be held out from learning.

    ``policies`` maps names to a :class:`PolicyResult`, a :class:`PolicyRule`,
    a function of the data frame returning arm labels, an array of labels,
    or a single arm label (everyone gets it). Outcome and propensity models
    are cross-fitted on ``data``. Each unit's score for policy ``pi`` is
    ``Gamma_i = mu_{pi_i}(x_i) + 1{T_i = pi_i} (Y_i - mu_{pi_i}(x_i)) / e_{pi_i}(x_i)``;
    the value is its mean, with standard error ``sd(Gamma)/sqrt(n)``. For a
    policy fixed before seeing these rows the interval covers the population
    value at the nominal rate when the nuisance models converge fast enough
    (and covers it conservatively if one of them is exact).

    With ``include_observed`` the logging policy (the arms actually given)
    is added as ``"observed"``, valued by the mean outcome.
    """
    t0 = time.perf_counter()
    if not policies:
        raise ValueError("give at least one policy")
    prep = prepare(data, graph, covariates)
    if not prep.arms:
        raise ValueError("off-policy evaluation needs a discrete treatment")
    rng = check_random_state(random_state)
    seed = int(rng.integers(2**31 - 1))
    rep = crossfit_arms(data, prep, model_matrix(prep), n_folds, seed, outcome_model, propensity_model)
    e_raw, mu = rep["e"], rep["mu"]
    e = np.clip(e_raw, clip, 1 - clip)
    n, K = mu.shape
    rows = np.arange(n)
    frame = data.frame
    cvec = np.zeros(K)
    for a, c in (cost or {}).items():
        cvec[prep.arm_code(a)] = float(c)
    table, scores, checks = {}, {}, []
    any_in_sample = False
    extreme = {}
    for name, pol in policies.items():
        codes, ins = _policy_codes(pol, frame, prep, allow_in_sample)
        any_in_sample |= ins
        hit = (prep.t == codes).astype(float)
        g = mu[rows, codes] + hit * (prep.y - mu[rows, codes]) / e[rows, codes]
        scores[name] = g
        row = {"value": float(g.mean()), "se": float(g.std(ddof=1) / np.sqrt(n))}
        shares = np.bincount(codes, minlength=K) / n
        row.update({f"share[{prep.arms[k]}]": float(shares[k]) for k in range(K)})
        if cost:
            row["mean_cost"] = float(cvec[codes].mean())
        table[name] = row
        extreme[name] = float(np.mean(e[rows, codes] < EXTREME))
    if include_observed:
        if "observed" in table:
            raise ValueError("a policy is named 'observed'; rename it or pass include_observed=False")
        g = prep.y.astype(float)
        scores["observed"] = g
        row = {"value": float(g.mean()), "se": float(g.std(ddof=1) / np.sqrt(n))}
        shares = np.bincount(prep.t, minlength=K) / n
        row.update({f"share[{prep.arms[k]}]": float(shares[k]) for k in range(K)})
        if cost:
            row["mean_cost"] = float(cvec[prep.t].mean())
        table["observed"] = row
    est = pd.DataFrame(table).T
    worst = max(extreme.values())
    checks.append(
        Check(
            "overlap",
            "warn" if worst > 0.05 else "pass",
            extreme,
            threshold={"propensity": EXTREME, "share": 0.05},
            message=(
                f"for some policy {worst:.1%} of the units have a propensity below {EXTREME} for the arm it gives "
                "them; its value leans on the outcome model there"
                if worst > 0.05
                else f"at most {worst:.1%} of the units have a propensity below {EXTREME} for their policy arm"
            ),
        )
    )
    n_clip = int(np.sum((e_raw < clip) | (e_raw > 1 - clip)))
    checks.append(
        Check(
            "propensity_clipping",
            "warn" if n_clip / (n * K) > 0.01 else "pass",
            {"clip": clip, "share_clipped": n_clip / (n * K)},
            message=f"{n_clip / (n * K):.2%} of the arm propensities were clipped to [{clip}, {1 - clip}]",
        )
    )
    if any_in_sample:
        checks.append(
            Check(
                "in_sample",
                "warn",
                True,
                message="some policies were learned on these rows; their values are optimistic",
            )
        )
    checks.append(interference_check(prep))
    diag = Diagnostics()
    for c in checks:
        if c is not None:
            diag.add(c)
    prov = Provenance(
        method="futures.evaluate_policies",
        params={
            "outcome_model": describe(make_model(outcome_model, prep.outcome_kind)),
            "propensity_model": describe(make_model(propensity_model, "categorical")),
            "n_folds": n_folds,
            "clip": clip,
        },
        random_state=random_state,
        n_rows=n,
        runtime_seconds=time.perf_counter() - t0,
        versions=Provenance.collect_versions(),
    )
    return PolicyEvaluation(
        query=Policy(prep.treatment, prep.outcome),
        estimate=est,
        uncertainty=Uncertainty(
            se=est["se"].astype(float), kind="influence-function", estimate=est["value"].astype(float)
        ),
        diagnostics=diag,
        assumptions=tuple(base_assumptions(prep)),
        provenance=prov,
        scores=pd.DataFrame(scores, index=frame.index),
        in_sample=any_in_sample,
    )
