# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Unit-level counterfactuals from a fitted structural causal model: abduction, action, prediction.

Given a causal DAG over the observed variables, :class:`FittedSCM` learns one
mechanism per variable from its parents, then answers
:class:`~causal_finder.core.query.Counterfactual` queries for units of the
data in three steps (Pearl, 2009, Section 7.1):

1. **Abduction**: recover what each unit's noise could be from what was
   observed about it.
2. **Action**: replace the intervened variables by the values in ``do``.
3. **Prediction**: recompute the descendants of the intervened variables, in
   causal order, with each unit's own noise.

What abduction can recover depends on the kind of variable:

- **Continuous and count** variables are modelled as additive noise,
  ``X = f(parents) + U`` with ``U`` independent of the parents. Abduction is
  exact, ``U = x - f(parents)``, so the counterfactual is a point:
  ``f(parents') + U``.
- **Binary and categorical** variables are not determined by their
  observational distribution: many noise models give the same
  ``P(X | parents)`` but different unit-level counterfactuals (Section 3.3 of
  docs/design.md). By default (``discrete="bounds"``) a binary or
  categorical outcome gets **bounds** on its counterfactual probability that
  hold under any noise model. With ``discrete="noise-model"`` the user
  asserts a noise model, and the answer is a probability: a monotone
  threshold for binary variables (``1[eta(parents) + U > 0]``, with ``U``
  drawn from its posterior given the observed value) and the Gumbel-max
  model for categorical ones (Oberst and Sontag, 2019).

The mechanisms are cross-fitted by default: a unit's noise and its
counterfactual both come from the model fitted on the other folds, so a
flexible model cannot absorb the unit's own noise. ``n_folds=None`` fits
each mechanism on all rows (as DoWhy's ``gcm`` does).

Failure modes: a wrong graph or a hidden common cause (the mechanisms are
then not causal); a misspecified mechanism (reported by the
``mechanism_fit`` diagnostic, which compares the chosen model with an
alternative out of fold); noise that depends on the parents, such as a
spread that grows with a parent (reported by ``noise_independence``).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import special
from sklearn.base import clone, is_classifier

from ..core.base import CausalMethod
from ..core.data import CausalData
from ..core.exceptions import GraphError, NotIdentified
from ..core.graph import Graph
from ..core.parallel import parallel_map
from ..core.query import Counterfactual, Query
from ..core.random import check_random_state
from ..core.result import Assumption, Check, CounterfactualResult, Diagnostics
from ..core.variables import VarKind
from ..estimation.nuisance import describe, make_model

_EPS = 1e-9  # probabilities are kept in [_EPS, 1 - _EPS] so that log-odds stay finite
_DISCRETE = (VarKind.BINARY, VarKind.CATEGORICAL, VarKind.ORDINAL)
_NUMERIC = (VarKind.CONTINUOUS, VarKind.COUNT)


class FittedSCM(CausalMethod):
    """A structural causal model learned from data, for unit-level counterfactuals.

    Parameters
    ----------
    graph : DAG, optional
        The causal graph over observed columns of the data (may also be given
        to ``fit``). Every common cause of two modelled variables must be in
        it: a graph with bidirected edges or hidden nodes raises
        :class:`~causal_finder.core.exceptions.NotIdentified`.
    mechanisms : "auto", "linear", "boosting", an estimator, or a mapping
        The model of each variable given its parents. ``"auto"`` picks, per
        variable, whichever of ``"linear"`` and ``"boosting"`` predicts better
        out of fold. A mapping ``{variable: model}`` sets models per variable
        (others use ``"auto"``). Regressors model continuous and count
        variables; classifiers model binary and categorical ones.
    discrete : "bounds" or "noise-model"
        How binary and categorical variables are handled (see the module
        docstring). ``"bounds"`` assumes nothing about their noise and returns
        bounds; it needs every discrete variable between the intervention and
        the outcome to be the outcome itself. ``"noise-model"`` assumes a
        monotone threshold (binary) and Gumbel-max (categorical) noise.
    n_folds : int or None
        Cross-fitting folds for the mechanisms (default 5). ``None`` fits each
        mechanism on all rows. Diagnostics always use out-of-fold predictions.
    n_samples : int
        Posterior draws per unit when a discrete variable sits between the
        intervention and the outcome (``discrete="noise-model"``).
    check_mechanisms : bool
        Also fit the alternative model of each variable out of fold, and the
        dependence of each continuous variable's noise on its parents, to
        report misspecification. Default ``True``.
    misspecification_tol : float
        A variable is flagged when the alternative model explains more than
        this share of extra variance (R squared, or log-loss skill for
        discrete variables) out of fold, or when its absolute residual is
        predictable from its parents with an out-of-fold R squared above it.
    random_state : int, optional
        Seeds the folds, the models and the posterior draws.

    Examples
    --------
    >>> import causal_finder as cf
    >>> from causal_finder.simulate.mechanisms import Linear
    >>> scm = cf.simulate.SCM({"x": Linear(), "y": Linear({"x": 2.0})})
    >>> ds = cf.simulate.simulate(scm, 500, random_state=0)
    >>> m = cf.counterfactual.FittedSCM(ds.graph, mechanisms="linear", random_state=0).fit(ds.data)
    >>> res = m.estimate(cf.Counterfactual(do={"x": 1.0}, outcome="y", units=[0, 1]))
    >>> truth = ds.truth.counterfactual(cf.Counterfactual(do={"x": 1.0}, outcome="y", units=[0, 1]))
    >>> bool(np.allclose(res.estimate["y"], truth["y"], atol=0.1))
    True
    """

    default_query = None

    def __init__(
        self,
        graph: Graph | None = None,
        mechanisms: Any = "auto",
        discrete: str = "bounds",
        n_folds: int | None = 5,
        n_samples: int = 500,
        check_mechanisms: bool = True,
        misspecification_tol: float = 0.01,
        random_state: int | None = None,
    ) -> None:
        self.graph = graph
        self.mechanisms = mechanisms
        self.discrete = discrete
        self.n_folds = n_folds
        self.n_samples = n_samples
        self.check_mechanisms = check_mechanisms
        self.misspecification_tol = misspecification_tol
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _check_params(self) -> None:
        if self.discrete not in ("bounds", "noise-model"):
            raise ValueError("discrete is 'bounds' or 'noise-model'")
        if self.n_folds is not None and (not isinstance(self.n_folds, int | np.integer) or self.n_folds < 2):
            raise ValueError("n_folds is None (no cross-fitting) or an integer of at least 2")
        if not isinstance(self.n_samples, int | np.integer) or self.n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        if not self.misspecification_tol >= 0:
            raise ValueError("misspecification_tol must be non-negative")

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        self._check_params()
        G = graph if graph is not None else self.graph
        if G is None:
            raise ValueError("FittedSCM needs the causal graph: FittedSCM(graph=G) or fit(data, graph=G)")
        if graph is not None and self.graph is not None and graph != self.graph:
            raise ValueError("two different graphs were given (to the constructor and to fit)")
        bad = set(G.edge_types) - {"->"}
        if "<->" in bad:
            raise NotIdentified(
                "the graph has bidirected edges (hidden common causes). Unit-level counterfactuals need every "
                "common cause in the model; with hidden confounding they are not identified, even as points "
                "for continuous variables"
            )
        if bad:
            raise GraphError(f"FittedSCM needs a DAG; the graph has {sorted(bad)} edges. Orient them first")
        if not G.is_acyclic():
            raise GraphError("the graph has a directed cycle")
        hidden = [v for v in G.nodes if v not in data.specs]
        if hidden:
            raise NotIdentified(
                f"graph nodes {sorted(map(str, hidden))} are not in the data. A hidden variable with two or more "
                "children is an unobserved common cause, and unit-level counterfactuals are then not identified"
            )
        frame = data.frame
        self.kinds_: dict[Hashable, VarKind] = {}
        self.levels_: dict[Hashable, tuple | None] = {}
        self.values_: dict[Hashable, np.ndarray] = {}
        for v in G.nodes:
            spec = data.specs[v]
            if spec.kind is VarKind.TIME_TO_EVENT:
                raise ValueError(
                    f"{v!r} is a time-to-event variable; censored outcomes are not modelled by FittedSCM "
                    "(use the survival estimators)"
                )
            if frame[v].isna().any():
                raise ValueError(f"{v!r} has missing values; FittedSCM needs complete data")
            self.kinds_[v] = spec.kind
            self.levels_[v] = _levels(spec, frame[v])
            self.values_[v] = _encode(frame[v].to_numpy(), spec.kind, self.levels_[v], v)
        self.graph_ = G
        self.order_ = list(G.topological_order())
        self.parents_ = {v: sorted(G.parents(v), key=str) for v in G.nodes}
        self.index_ = data.index
        n = len(data)

        rng = check_random_state(self.random_state)
        seed = int(rng.integers(2**31 - 1))
        folds = list(data.folds(self.n_folds or 5, random_state=seed))
        self.fold_of_row_ = np.empty(n, dtype=int)
        for k, (_, test) in enumerate(folds):
            self.fold_of_row_[test] = k
        if self.n_folds is None:
            self.fold_of_row_[:] = 0

        self.models_: dict[Hashable, list] = {}
        self.chosen_: dict[Hashable, str] = {}
        self.fitted_: dict[Hashable, np.ndarray] = {}  # prediction at the observed parents (mean or probabilities)
        self.noise_: dict[Hashable, np.ndarray] = {}  # additive noise of numeric variables
        self.fit_report_: dict[Hashable, dict] = {}
        for v in self.order_:
            if not self.parents_[v]:
                continue
            self._fit_node(v, folds, seed)
        self.mc_seed_ = int(rng.integers(2**31 - 1))

    def _spec_for(self, v: Hashable) -> Any:
        m = self.mechanisms
        if isinstance(m, Mapping):
            return m.get(v, "auto")
        return m

    def _target(self, v: Hashable) -> str:
        k = self.kinds_[v]
        if k in _NUMERIC:
            return "continuous"
        return "binary" if k is VarKind.BINARY else "categorical"

    def _fit_node(self, v: Hashable, folds: list, seed: int) -> None:
        X = self._features(v, self.values_)
        y = self.values_[v]
        target = self._target(v)
        spec = self._spec_for(v)
        if isinstance(spec, str) and spec == "auto":
            candidates = ["linear", "boosting"]
        else:
            candidates = [spec]
            if self.check_mechanisms:
                candidates.append("linear" if isinstance(spec, str) and spec == "boosting" else "boosting")
        n_levels = None if target == "continuous" else (2 if target == "binary" else len(self.levels_[v]))
        results = []
        for c in candidates:
            model = make_model(c, target, seed)
            if target != "continuous" and not is_classifier(model):
                raise ValueError(f"{v!r} is {target}; its mechanism must be a classifier, not {describe(model)}")
            oof, models = _crossfit(model, X, y, folds, n_levels)
            results.append((c, model, oof, models, _loss(y, oof, target)))
        loss0 = _loss(y, _constant_prediction(y, target, n_levels), target)
        if isinstance(spec, str) and spec == "auto":
            best = min(range(len(results)), key=lambda i: (results[i][4], i))
        else:
            best = 0
        name, model, oof, models, loss = results[best]
        report: dict[str, Any] = {
            "model": describe(model),
            "skill": float(1 - loss / loss0) if loss0 > 0 else float("nan"),
        }
        if len(results) > 1:
            alt = results[1 - best]
            report["alternative"] = describe(alt[1])
            report["alternative_gain"] = float((loss - alt[4]) / loss0) if loss0 > 0 else 0.0
        if self.n_folds is None:
            final = _fit_one(model, X, y, n_levels)
            self.models_[v] = [final]
            pred = _predict(final, X, n_levels)
        else:
            self.models_[v] = models
            pred = oof
        self.chosen_[v] = describe(model)
        self.fitted_[v] = pred
        if target == "continuous":
            self.noise_[v] = y - pred
            if self.check_mechanisms:
                r = np.abs(y - oof)
                dep_oof, _ = _crossfit(make_model("boosting", "continuous", seed), X, r, folds, None)
                var = r.var()
                report["noise_dependence_r2"] = float(1 - np.mean((r - dep_oof) ** 2) / var) if var > 0 else 0.0
            report["noise_sd"] = float(np.std(y - oof))
        self.fit_report_[v] = report

    def _features(self, v: Hashable, values: Mapping[Hashable, np.ndarray]) -> np.ndarray:
        cols = []
        for p in self.parents_[v]:
            x = np.asarray(values[p])
            if self.kinds_[p] in (VarKind.CATEGORICAL, VarKind.ORDINAL):
                K = len(self.levels_[p])
                cols.extend((x == k).astype(float) for k in range(1, K))
            else:
                cols.append(x.astype(float))
        return np.column_stack(cols) if cols else np.ones((len(next(iter(values.values()))), 1))

    def _predict_node(self, v: Hashable, X: np.ndarray, folds: np.ndarray) -> np.ndarray:
        target = self._target(v)
        n_levels = None if target == "continuous" else (2 if target == "binary" else len(self.levels_[v]))
        out = np.empty(len(X)) if n_levels is None else np.empty((len(X), n_levels))
        for k, model in enumerate(self.models_[v]):
            m = folds == k
            if m.any():
                out[m] = _predict(model, X[m], n_levels)
        return out

    # ------------------------------------------------------------------ estimate
    def _estimate(self, query: Query) -> CounterfactualResult:
        if not isinstance(query, Counterfactual):
            raise TypeError(f"FittedSCM answers Counterfactual queries, not {type(query).__name__}")
        if query.evidence:
            raise ValueError("evidence= is not supported: abduction uses what was observed about each unit in the data")
        G = self.graph_
        outcomes = list(query.outcomes)
        for v in [*query.do, *outcomes]:
            if v not in self.kinds_:
                raise KeyError(f"{v!r} is not a node of the fitted graph")
        if query.units is None:
            pos = np.arange(len(self.index_))
            index = self.index_
        else:
            pos = self.index_.get_indexer(list(query.units))
            if (pos < 0).any():
                raise KeyError("some units are not rows of the fitted data")
            index = self.index_[pos]
        m = len(pos)
        do_codes = {}
        for v, val in query.do.items():
            codes = _encode(
                np.asarray(val, dtype=object) if np.ndim(val) else np.array([val], dtype=object),
                self.kinds_[v],
                self.levels_[v],
                v,
            )
            if codes.shape[0] not in (1, m):
                raise ValueError(f"do[{v!r}] has {codes.shape[0]} values for {m} units")
            do_codes[v] = np.broadcast_to(codes, (m,)).copy()

        do_nodes = set(query.do)
        affected = G.descendants(do_nodes) - do_nodes
        needed = G.ancestors(set(outcomes), include_self=True)
        path = [v for v in self.order_ if v in affected and v in needed]
        discrete_inner = [
            v for v in path if self.kinds_[v] in _DISCRETE and (G.descendants(v) & set(outcomes) & affected)
        ]
        if self.discrete == "bounds" and discrete_inner:
            raise NotIdentified(
                f"discrete variables {sorted(map(str, discrete_inner))} lie between the intervention and the outcome. "
                "Without a noise model their unit-level counterfactuals are only bounded, and bounds through a chain "
                "of discrete variables are not implemented. Pass discrete='noise-model' to assume monotone threshold "
                "(binary) and Gumbel-max (categorical) noise"
            )
        stochastic = [
            v
            for v in path
            if self.kinds_[v] in _DISCRETE
            and (v in discrete_inner or self.kinds_[v] in (VarKind.CATEGORICAL, VarKind.ORDINAL))
        ]
        n_draws = self.n_samples if (self.discrete == "noise-model" and stochastic) else 1

        columns = self._output_columns(outcomes)
        est = pd.DataFrame(np.nan, index=index, columns=columns)
        lower = est.copy()
        upper = est.copy()
        chunk = max(1, 1_000_000 // n_draws)
        rng = np.random.default_rng(self.mc_seed_)  # the same query gives the same draws every time
        for start in range(0, m, chunk):
            sl = slice(start, min(m, start + chunk))
            e, lo, hi = self._counterfactual_chunk(
                pos[sl], {k: v[sl] for k, v in do_codes.items()}, path, outcomes, n_draws, rng
            )
            est.iloc[sl] = e
            lower.iloc[sl] = lo
            upper.iloc[sl] = hi

        bounded = [o for o in outcomes if o in path and self.kinds_[o] in _DISCRETE and self.discrete == "bounds"]
        diag = Diagnostics()
        diag.add(self._identification_check(outcomes, path, bounded))
        for c in self._mechanism_checks(path):
            diag.add(c)
        diag.add(
            Check(
                "uncertainty",
                "not_run",
                message="no interval: the error of a unit counterfactual comes from the learned mechanisms, which "
                "this result does not quantify (see mechanism_fit). For intervals on individual effects with "
                "coverage guarantees, use ConformalITE",
            )
        )
        if n_draws > 1:
            diag.add(
                Check(
                    "posterior_draws",
                    "pass",
                    n_draws,
                    message=f"discrete variables on the path were drawn {n_draws} times from their posterior "
                    f"per unit; Monte Carlo error of a probability is at most {0.5 / np.sqrt(n_draws):.3f}",
                )
            )
        return CounterfactualResult(
            query=query,
            estimate=est,
            uncertainty=None,
            diagnostics=diag,
            assumptions=tuple(self._assumptions(path)),
            provenance=self._provenance(),
            bounds=(lower, upper) if bounded else None,
        )

    def _output_columns(self, outcomes: list) -> list:
        cols = []
        for o in outcomes:
            if self.kinds_[o] in (VarKind.CATEGORICAL, VarKind.ORDINAL):
                cols.extend(f"{o}={lv}" for lv in self.levels_[o])
            else:
                cols.append(o)
        return cols

    def _counterfactual_chunk(self, pos, do_codes, path, outcomes, n_draws, rng):
        """Counterfactual values of ``outcomes`` for the units at positions ``pos``."""
        m = len(pos)
        S = n_draws
        folds = np.tile(self.fold_of_row_[pos], S)
        vals: dict[Hashable, np.ndarray] = {}  # flattened (S * m,) arrays, draw-major
        for v in self.order_:
            if v in do_codes:
                vals[v] = np.tile(do_codes[v], S)
            elif v not in path:
                vals[v] = np.tile(self.values_[v][pos], S)
        rb: dict[Hashable, np.ndarray] = {}  # Rao-Blackwellised P(1) for binary outcomes
        lo_b: dict[Hashable, np.ndarray] = {}
        hi_b: dict[Hashable, np.ndarray] = {}
        for v in path:
            X = self._features(v, vals)
            pred = self._predict_node(v, X, folds)
            kind = self.kinds_[v]
            obs = np.tile(self.values_[v][pos], S)
            same = self._parents_unchanged(v, vals, pos, S)
            if kind in _NUMERIC:
                vals[v] = pred + np.tile(self.noise_[v][pos], S)
                vals[v][same] = obs[same]
                continue
            fitted = np.clip(self.fitted_[v][pos], _EPS, 1 - _EPS)
            if kind is VarKind.BINARY:
                p = np.tile(fitted[:, 1], S)
                p1 = np.clip(pred[:, 1], _EPS, 1 - _EPS)
                if self.discrete == "bounds":
                    lo, hi = _binary_bounds(obs, p, p1)
                    lo[same], hi[same] = obs[same], obs[same]
                    lo_b[v], hi_b[v] = lo, hi
                    vals[v] = obs  # placeholder; nothing downstream reads it (checked in _estimate)
                    continue
                # monotone threshold: Y = 1[eta + U > 0], U | observed y from the truncated logistic
                q = np.where(obs == 1, np.minimum(1.0, p1 / p), np.maximum(0.0, p1 - p) / (1 - p))
                q[same] = obs[same]
                rb[v] = q
                u = rng.random(len(q))
                draw = (u < q).astype(np.int64)
                vals[v] = np.where(same, obs, draw)
                continue
            # categorical / ordinal
            P = np.tile(fitted, (S, 1))
            P1 = np.clip(pred, _EPS, 1)
            if self.discrete == "bounds":
                lo, hi = _categorical_bounds(obs, P, P1)
                onehot = np.eye(P.shape[1])[obs]
                lo[same], hi[same] = onehot[same], onehot[same]
                lo_b[v], hi_b[v] = lo, hi
                vals[v] = obs
                continue
            g = _gumbel_posterior(np.log(P), obs, rng)
            draw = np.argmax(np.log(P1) + g, axis=1).astype(np.int64)
            vals[v] = np.where(same, obs, draw)

        est_cols, lo_cols, hi_cols = [], [], []
        for o in outcomes:
            kind = self.kinds_[o]
            if kind in (VarKind.CATEGORICAL, VarKind.ORDINAL):
                K = len(self.levels_[o])
                if o in lo_b:
                    lo, hi = lo_b[o].reshape(S, m, K).mean(0), hi_b[o].reshape(S, m, K).mean(0)
                    e = np.full_like(lo, np.nan)
                else:
                    e = np.eye(K)[vals[o]].reshape(S, m, K).mean(0)
                    lo = hi = e
                for k in range(K):
                    est_cols.append(e[:, k])
                    lo_cols.append(lo[:, k])
                    hi_cols.append(hi[:, k])
                continue
            if o in lo_b:
                lo, hi = lo_b[o].reshape(S, m).mean(0), hi_b[o].reshape(S, m).mean(0)
                e = np.full(m, np.nan)
            elif o in rb:
                e = rb[o].reshape(S, m).mean(0)
                lo = hi = e
            else:
                e = vals[o].reshape(S, m).astype(float).mean(0)
                lo = hi = e
            est_cols.append(e)
            lo_cols.append(lo)
            hi_cols.append(hi)
        return np.column_stack(est_cols), np.column_stack(lo_cols), np.column_stack(hi_cols)

    def _parents_unchanged(self, v, vals, pos, S) -> np.ndarray:
        """Units whose parents of ``v`` all keep their observed values (then ``v`` keeps its own)."""
        same = np.ones(len(pos) * S, dtype=bool)
        for p in self.parents_[v]:
            obs = np.tile(self.values_[p][pos], S)
            same &= vals[p] == obs
        return same

    # ------------------------------------------------------------------ diagnostics
    def _identification_check(self, outcomes, path, bounded) -> Check:
        if bounded:
            return Check(
                "identification",
                "pass",
                "bounds",
                message=f"{sorted(map(str, bounded))} are discrete and no noise model was assumed, so their "
                "counterfactual probabilities are bounded (result.bounds), not points; the estimate is NaN there",
            )
        untouched = [o for o in outcomes if o not in path]
        msg = "points: additive noise for continuous variables"
        if self.discrete == "noise-model" and any(self.kinds_[v] in _DISCRETE for v in path):
            msg = "probabilities under the assumed noise model for discrete variables"
        if untouched:
            msg += (
                f"; {sorted(map(str, untouched))} are not affected by the intervention and keep their observed values"
            )
        return Check("identification", "pass", "point", message=msg)

    def _mechanism_checks(self, path) -> list[Check]:
        rep = {str(v): self.fit_report_[v] for v in path if v in self.fit_report_}
        if not rep:
            return []
        tol = self.misspecification_tol
        mis = [v for v, r in rep.items() if r.get("alternative_gain", 0.0) > tol]
        out = []
        msg = "out-of-fold skill of each mechanism on the path from the intervention to the outcome"
        if mis:
            msg = (
                f"for {mis} the alternative model explains more out of fold than the chosen one, so the chosen "
                "mechanism looks misspecified and counterfactuals through it are biased; try mechanisms='auto' or "
                "a richer model"
            )
        out.append(Check("mechanism_fit", "warn" if mis else "pass", rep, threshold=tol, message=msg))
        dep = {v: r["noise_dependence_r2"] for v, r in rep.items() if "noise_dependence_r2" in r}
        if dep:
            bad = [v for v, r2 in dep.items() if r2 > tol]
            out.append(
                Check(
                    "noise_independence",
                    "warn" if bad else "pass",
                    dep,
                    threshold=tol,
                    message=(
                        f"the size of the residual of {bad} is predictable from the parents (out-of-fold R squared "
                        "above the threshold): the noise is not additive and independent of the parents, or the mean "
                        "is misspecified, so abduction does not recover each unit's noise"
                        if bad
                        else "residual size is not predictable from the parents out of fold"
                    ),
                )
            )
        return out

    def _assumptions(self, path) -> list[Assumption]:
        out = [
            Assumption(
                "the graph is correct and causally sufficient (no hidden common causes)",
                testable=False,
                status="asserted by user",
                note="unit counterfactuals are not identified under hidden confounding",
            ),
            Assumption(
                "each variable's mechanism and noise are the same for every unit, and the noise of different "
                "variables is independent",
                testable=False,
                status="assumed",
            ),
        ]
        if any(self.kinds_[v] in _NUMERIC for v in path):
            out.append(
                Assumption(
                    "additive noise for continuous and count variables, independent of their parents",
                    testable=True,
                    status="see noise_independence",
                )
            )
        if any(self.kinds_[v] in _DISCRETE for v in path):
            if self.discrete == "noise-model":
                out.append(
                    Assumption(
                        "monotone threshold noise for binary variables and Gumbel-max noise for categorical ones",
                        testable=False,
                        status="asserted by user",
                        note="the observed data cannot tell noise models apart; unit answers depend on this choice. "
                        "discrete='bounds' gives answers that hold under any noise model",
                    )
                )
            else:
                out.append(
                    Assumption(
                        "none about the noise of discrete variables: results are bounds",
                        testable=False,
                        status="not needed",
                    )
                )
        return out


# ---------------------------------------------------------------------- helpers
def _levels(spec, col: pd.Series) -> tuple | None:
    if spec.kind in (VarKind.CATEGORICAL, VarKind.ORDINAL):
        if spec.levels is not None:
            return tuple(spec.levels)
        return tuple(pd.unique(col))
    if spec.kind is VarKind.BINARY and spec.levels is not None:
        return tuple(spec.levels)
    return None


def _encode(x: np.ndarray, kind: VarKind, levels: tuple | None, name: Hashable) -> np.ndarray:
    """Internal codes: floats for numeric variables, 0/1 for binary, level positions for categorical."""
    x = np.asarray(x)
    if kind in _NUMERIC:
        try:
            return x.astype(float)
        except (TypeError, ValueError) as err:
            raise ValueError(f"{name!r} is numeric but got {x[:3].tolist()}") from err
    if kind is VarKind.BINARY:
        if levels is not None:
            out = np.full(len(x), -1, dtype=np.int64)
            for code, lv in enumerate(levels):
                out[np.array([_same(v, lv) for v in x])] = code
        else:
            out = np.array([1 if _same(v, 1) else 0 if _same(v, 0) else -1 for v in x], dtype=np.int64)
        if (out < 0).any():
            raise ValueError(f"{name!r} is binary; got values outside {levels or (0, 1)}")
        return out
    out = np.full(len(x), -1, dtype=np.int64)
    for code, lv in enumerate(levels):
        out[np.array([_same(v, lv) for v in x])] = code
    if (out < 0).any():
        bad = sorted({str(v) for v, c in zip(x, out, strict=True) if c < 0})[:5]
        raise ValueError(f"{name!r} has no level(s) {bad}; levels are {list(levels)}")
    return out


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _fit_one(model, X: np.ndarray, y: np.ndarray, n_levels: int | None):
    present = np.unique(y)
    if n_levels is not None and present.size == 1:
        return _Constant(int(present[0]), n_levels)
    return clone(model).fit(X, y)


def _predict(model, X: np.ndarray, n_levels: int | None) -> np.ndarray:
    if n_levels is None:
        return np.asarray(model.predict(X), dtype=float)
    if isinstance(model, _Constant):
        return model.predict_proba(X)
    p = model.predict_proba(X)
    full = np.zeros((len(X), n_levels))
    for j, c in enumerate(model.classes_):
        full[:, int(c)] = p[:, j]
    return full


def _crossfit(model, X, y, folds, n_levels):
    """Out-of-fold predictions and the model of each fold."""
    out = np.empty(len(y)) if n_levels is None else np.empty((len(y), n_levels))
    folds = list(folds)

    def fit_fold(fold):
        train, test = fold
        mdl = _fit_one(model, X[train], y[train], n_levels)
        return _predict(mdl, X[test], n_levels), mdl

    models = []
    for (_, test), (pred, mdl) in zip(folds, parallel_map(fit_fold, folds), strict=True):
        out[test] = pred
        models.append(mdl)
    return out, models


class _Constant:
    """A classifier for a training fold that holds a single class."""

    def __init__(self, cls: int, n_levels: int) -> None:
        self.cls, self.n_levels = cls, n_levels

    def predict_proba(self, X):
        p = np.zeros((len(X), self.n_levels))
        p[:, self.cls] = 1.0
        return p


def _loss(y: np.ndarray, pred: np.ndarray, target: str) -> float:
    if target == "continuous":
        return float(np.mean((y - pred) ** 2))
    p = np.clip(pred[np.arange(len(y)), y], 1e-12, 1)
    return float(-np.mean(np.log(p)))


def _constant_prediction(y, target, n_levels):
    if target == "continuous":
        return np.full(len(y), y.mean())
    freq = np.bincount(y, minlength=n_levels) / len(y)
    return np.tile(freq, (len(y), 1))


def _binary_bounds(y: np.ndarray, p: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on ``P(Y' = 1 | Y = y)`` when ``P(Y = 1) = p`` at the observed parents and ``p1`` at the new ones.

    Any noise model couples the two worlds; the Frechet bounds on
    ``P(Y = 1, Y' = 1)``, ``[max(0, p + p1 - 1), min(p, p1)]``, give the bounds.
    """
    both_lo, both_hi = np.maximum(0.0, p + p1 - 1), np.minimum(p, p1)
    lo = np.where(y == 1, both_lo / p, (p1 - both_hi) / (1 - p))
    hi = np.where(y == 1, both_hi / p, (p1 - both_lo) / (1 - p))
    return np.clip(lo, 0, 1), np.clip(hi, 0, 1)


def _categorical_bounds(y: np.ndarray, P: np.ndarray, P1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on ``P(Y' = k | Y = j)`` for every level ``k``, from the Frechet bounds on ``P(Y = j, Y' = k)``."""
    pj = P[np.arange(len(y)), y][:, None]
    lo = np.maximum(0.0, pj + P1 - 1) / pj
    hi = np.minimum(pj, P1) / pj
    return np.clip(lo, 0, 1), np.clip(hi, 0, 1)


def _gumbel_posterior(logp: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gumbel noise ``G`` drawn from its posterior given ``argmax(logp + G) = y`` (top-down sampling).

    The maximum of ``logp_k + G_k`` is Gumbel with location ``logsumexp(logp)``
    and is attained at ``y``; every other ``logp_k + G_k`` is Gumbel with
    location ``logp_k`` truncated below that maximum (Maddison et al., 2014;
    Oberst and Sontag, 2019).
    """
    n, K = logp.shape
    top = special.logsumexp(logp, axis=1) - np.log(-np.log(rng.random(n)))
    g = logp - np.log(-np.log(rng.random((n, K))))
    trunc = -np.log(np.exp(-top)[:, None] + np.exp(-g))
    trunc[np.arange(n), y] = top
    return trunc - logp
