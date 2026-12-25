# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Simulated data that carries its own truth.

``SimulatedDataset`` holds the observed data, the model that made it and the
noise of every unit. ``Truth`` answers every query exactly from them (Section
3.4 of docs/design.md).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..core.data import CausalData
from ..core.graph import ADMG, DAG, PDAG
from ..core.query import (
    ATE,
    CATE,
    ITE,
    Counterfactual,
    NetworkEffects,
    ProbabilityOfCausation,
    Query,
    Structure,
    SurvivalEffect,
    Uplift,
)
from ..core.random import RandomState, check_random_state
from ..core.variables import VariableSpec, VarKind
from .mechanisms import Categorical, Gaussian, Logistic, Threshold, parse_parent
from .scm import SCM, Noise, Values


class Truth:
    """Exact answers for one set of units of a simulated world.

    Potential outcomes are computed on the whole simulated population (so
    interference between units is respected) and then restricted to this
    object's rows.
    """

    def __init__(
        self,
        scm: SCM,
        noise: Noise,
        rows: np.ndarray,
        index: pd.Index,
        factual: Values,
        specs: Mapping[str, VariableSpec] | None = None,
        seed: int = 0,
    ) -> None:
        self.scm = scm
        self._noise = noise
        self._rows = np.asarray(rows, dtype=int)
        self._index = index
        self._factual = factual
        self._specs = dict(specs or {})
        self._seed = seed
        self._cache: dict = {}

    # ------------------------------------------------------------------ graphs
    @property
    def graph(self) -> DAG:
        """The full causal graph, hidden variables included."""
        return self.scm.graph

    @property
    def admg(self) -> ADMG:
        """The graph over observed variables (latent projection)."""
        return self.scm.graph.latent_projection(self.scm.hidden)

    @property
    def cpdag(self) -> PDAG:
        """The Markov equivalence class of the observed graph. Only defined without hidden variables."""
        if self.scm.hidden:
            raise ValueError("with hidden variables the observed graph is an ADMG; use .admg (a PAG comes later)")
        return self.scm.graph.to_cpdag()

    # ------------------------------------------------------------------ potential outcomes
    def _world(self, do: Mapping[str, Any]) -> Values:
        key = tuple(sorted((k, _hashable(v)) for k, v in do.items()))
        if key not in self._cache:
            self._cache[key] = self.scm.do(do).evaluate(self._noise, random_state=self._seed)
        return self._cache[key]

    def _arm_codes(self, treatment: str, arm: Any) -> Any:
        return self.scm._encode(treatment, arm)

    def potential_outcomes(self, treatment: str, outcome: str, arms: Iterable[Any] = (0, 1)) -> pd.DataFrame:
        """``Y(arm)`` for every unit and arm, with the same noise in each arm."""
        out = {}
        for a in arms:
            out[a] = self.scm.decode(outcome, self._world({treatment: a})[outcome][self._rows])
        return pd.DataFrame(out, index=self._index)

    def _population_mask(self, treatment: str, arm: Any, reference: Any, population: str) -> np.ndarray:
        if population == "all":
            return np.ones(len(self._rows), dtype=bool)
        t = self._factual[treatment][self._rows]
        target = arm if population == "treated" else reference
        return t == self._arm_codes(treatment, target)

    # ------------------------------------------------------------------ queries
    def answer(self, query: Query) -> Any:
        """The true value of any supported query."""
        if isinstance(query, Structure):
            return self.admg if self.scm.hidden else self.graph
        if isinstance(query, ATE):
            return self.ate(query)
        if isinstance(query, CATE):
            return self.cate(query)
        if isinstance(query, ITE):
            return self.ite(query)
        if isinstance(query, Uplift):
            return self.uplift(query)
        if isinstance(query, Counterfactual):
            return self.counterfactual(query)
        if isinstance(query, SurvivalEffect):
            return self.survival_effect(query)
        if isinstance(query, NetworkEffects):
            return self.network_effects(query)
        if isinstance(query, ProbabilityOfCausation):
            return self.probability_of_causation(query)
        raise TypeError(f"no truth for {type(query).__name__}")

    def ate(self, query: ATE, n_mc: int = 200_000) -> float:
        """Sample ATE/ATT/ATC/ATO over these units, or the superpopulation value by a fresh large draw.

        The overlap-weighted effect (``population="overlap"``) weights each unit
        by ``h = e_a e_b / (e_a + e_b)``, where ``e_k`` is the true probability
        of arm ``k`` given the treatment's parents (:meth:`propensity`). An
        estimator targets the same number when its covariates include every
        parent of the treatment and no descendant of it.
        """
        t, y, (a, b) = query.treatment, query.outcome, query.contrast
        if query.scope == "superpopulation":
            if getattr(self.scm, "fixed_population", False):
                raise ValueError("a network world is a fixed population; use scope='sample'")
            rng = np.random.default_rng([self._seed, 1])
            noise = self.scm.sample_noise(n_mc, rng)
            f = self.scm.evaluate(noise, self._seed)
            ya = self.scm.do({t: a}).evaluate(noise, self._seed)[y]
            yb = self.scm.do({t: b}).evaluate(noise, self._seed)[y]
            if query.population == "overlap":
                mech = self._treatment_mechanism(t)
                pa = {p: f[p] for p in mech.parents}
                e = _exact_propensity(mech, pa, n_mc)
                if e is None:
                    raise NotImplementedError(
                        f"the superpopulation overlap-weighted effect needs a logistic, probit or categorical "
                        f"mechanism for {t!r}; use scope='sample'"
                    )
                h = _overlap_h(e, self._arm_codes(t, a), self._arm_codes(t, b))
                return float(np.sum(h * (ya - yb)) / np.sum(h))
            mask = np.ones(n_mc, dtype=bool)
            if query.population != "all":
                target = a if query.population == "treated" else b
                mask = f[t] == self._arm_codes(t, target)
            return float(np.mean(ya[mask] - yb[mask]))
        ya = self._world({t: a})[y][self._rows]
        yb = self._world({t: b})[y][self._rows]
        if query.population == "overlap":
            e = self.propensity(t).to_numpy()
            h = _overlap_h(e, self._arm_codes(t, a), self._arm_codes(t, b))
            return float(np.sum(h * (ya - yb)) / np.sum(h))
        mask = self._population_mask(t, a, b, query.population)
        if not mask.any():
            raise ValueError(f"no units in population {query.population!r}")
        return float(np.mean(ya[mask] - yb[mask]))

    def _treatment_mechanism(self, treatment: str):
        scm = self.scm
        if not isinstance(scm, SCM) or treatment not in scm.mechanisms:
            raise ValueError(f"no mechanism for {treatment!r} in this world")
        if treatment in scm.interventions or treatment in scm.cuts:
            raise ValueError(f"{treatment!r} is intervened on in this world, so it has no propensity")
        mech = scm.mechanisms[treatment]
        if mech.kind not in (VarKind.BINARY, VarKind.CATEGORICAL):
            raise ValueError(f"a propensity needs a binary or categorical treatment, not {mech.kind.value}")
        if getattr(mech, "cross_unit", False):
            raise NotImplementedError(f"{treatment!r} depends on other units; its propensity is not implemented")
        lagged = [p for p in mech.parents if parse_parent(p)[1]]
        hidden = [p for p in mech.parents if p in scm.hidden]
        if lagged or hidden:
            raise ValueError(
                f"{treatment!r} has {'hidden' if hidden else 'lagged'} parents {hidden or lagged}: no estimator can "
                "condition on them, so the true propensity given the observed covariates is not defined here"
            )
        return mech

    def propensity(self, treatment: str, n_mc: int = 10_000) -> pd.DataFrame:
        """True ``P(treatment = k | parents of treatment)`` for every unit and arm.

        Exact for logistic or probit (``Threshold`` with logistic or Gaussian
        noise) and categorical mechanisms; otherwise by Monte Carlo over the
        treatment's own noise with ``n_mc`` draws per unit. Raises when the
        treatment has hidden or lagged parents, is intervened on, or was not
        assigned by its mechanism (for example after :meth:`SimulatedDataset.with_assignment`).
        """
        mech = self._treatment_mechanism(treatment)
        n = len(self._rows)
        pa = {p: self._factual[p][self._rows] for p in mech.parents}
        noise = self._noise.get(treatment)
        if noise is not None:
            u = noise[self._rows]
            if not np.array_equal(mech(pa, u, n), self._factual[treatment][self._rows]):
                raise ValueError(f"{treatment!r} in this data was not assigned by its mechanism (a design set it)")
        e = _exact_propensity(mech, pa, n)
        if e is None:
            rng = np.random.default_rng([self._seed, 4])
            k = 2 if mech.kind is VarKind.BINARY else len(mech.levels)
            counts = np.zeros((n, k))
            for _ in range(n_mc):
                draw = mech(pa, mech.sample_noise(n, rng), n)
                counts[np.arange(n), draw] += 1
            e = counts / n_mc
        spec = self.scm.specs[treatment]
        cols = [0, 1] if spec.kind is VarKind.BINARY else list(spec.levels)
        return pd.DataFrame(e, index=self._index, columns=cols)

    def ite(self, query: ITE) -> pd.Series:
        t, y, (a, b) = query.treatment, query.outcome, query.contrast
        d = self._world({t: a})[y][self._rows] - self._world({t: b})[y][self._rows]
        return pd.Series(d, index=self._index, name=f"ite[{a} vs {b}]")

    def cate(self, query: CATE, X: pd.DataFrame | None = None, n_mc: int = 400, chunk: int = 2_000) -> pd.Series:
        """``E[Y(a) - Y(b) | by]`` by Monte Carlo over the noise of everything not in ``by``.

        ``by`` must contain its own ancestors, so that conditioning on it is the
        same as fixing it. Pass ``X`` to evaluate at new covariate values.
        """
        t, y, (a, b), by = query.treatment, query.outcome, query.contrast, list(query.by)
        g = self.scm.graph
        missing = g.ancestors(by) - set(by)
        if missing:
            raise ValueError(
                f"CATE truth needs by= to include its ancestors; add {sorted(missing)} "
                "(or condition on fewer variables)"
            )
        if t in by or g.descendants(t) & set(by):
            raise ValueError("by= must not contain the treatment or its descendants")
        if getattr(self.scm, "fixed_population", False):
            raise ValueError("CATE truth by resampling is not defined for a network world")
        if X is None:
            fixed = {v: self._factual[v][self._rows] for v in by}
            index = self._index
        else:
            fixed = {v: np.asarray(self.scm._encode(v, X[v].to_numpy())) for v in by}
            index = X.index
        n = len(next(iter(fixed.values())))
        rng = np.random.default_rng([self._seed, 2])
        out = np.empty(n)
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            m = stop - start
            rep = {v: np.repeat(fixed[v][start:stop], n_mc) for v in by}
            noise = self.scm.sample_noise(m * n_mc, rng)
            fixed_scm = self.scm._do_codes(rep)
            ya = fixed_scm.do({t: a}).evaluate(noise, np.random.default_rng([self._seed, 5, start]))[y]
            yb = fixed_scm.do({t: b}).evaluate(noise, np.random.default_rng([self._seed, 5, start]))[y]
            out[start:stop] = (ya - yb).reshape(m, n_mc).mean(axis=1)
        return pd.Series(out, index=index, name=f"cate[{a} vs {b}]")

    def uplift(self, query: Uplift) -> pd.DataFrame:
        """Per-unit effect of each arm against control (CATE if ``by`` is given, else ITE)."""
        cols = {}
        for arm, ctrl in query.contrasts():
            if query.by:
                cols[arm] = self.cate(CATE(query.treatment, query.outcome, (arm, ctrl), by=query.by))
            else:
                cols[arm] = self.ite(ITE(query.treatment, query.outcome, (arm, ctrl)))
        return pd.DataFrame(cols, index=self._index)

    def policy_value(
        self,
        policy: Callable[[pd.DataFrame], Any],
        treatment: str,
        outcome: str,
        scope: str = "superpopulation",
        n_mc: int = 200_000,
    ) -> float:
        """True mean of ``outcome`` if every unit got the arm ``policy`` gives it.

        ``policy`` maps a frame of the observed variables that the treatment
        does not affect to arm labels. ``scope="sample"`` uses these units
        (each with its own noise); ``"superpopulation"`` a fresh draw of
        ``n_mc`` units.
        """
        g = self.scm.graph
        if getattr(self.scm, "fixed_population", False) and scope != "sample":
            raise ValueError("a network world is a fixed population; use scope='sample'")
        keep = [v for v in self.scm.observed if v != treatment and v not in g.descendants(treatment)]
        if scope == "sample":
            values = {k: v[self._rows] for k, v in self._factual.items()}
            frame = self.scm.to_frame(values, index=self._index, hidden=False)[keep]
            arms = np.asarray(policy(frame), dtype=object)
            codes = np.asarray(self.scm._encode(treatment, arms))
            out = np.empty(len(codes))
            for c in np.unique(codes):
                m = codes == c
                world = self._world({treatment: self.scm.decode(treatment, np.array([c]))[0]})
                out[m] = world[outcome][self._rows][m]
            return float(out.mean())
        if scope != "superpopulation":
            raise ValueError("scope is 'sample' or 'superpopulation'")
        rng = np.random.default_rng([self._seed, 3])
        noise = self.scm.sample_noise(n_mc, rng)
        f = self.scm.evaluate(noise, np.random.default_rng([self._seed, 4]))
        frame = self.scm.to_frame(f, hidden=False)[keep]
        codes = np.asarray(self.scm._encode(treatment, np.asarray(policy(frame), dtype=object)))
        out = np.empty(n_mc)
        for c in np.unique(codes):
            m = codes == c
            label = self.scm.decode(treatment, np.array([c]))[0]
            y = self.scm.do({treatment: label}).evaluate(noise, np.random.default_rng([self._seed, 4]))[outcome]
            out[m] = y[m]
        return float(out.mean())

    def counterfactual(self, query: Counterfactual) -> pd.DataFrame:
        """Each unit's outcome(s) under ``do``, with its own noise."""
        if query.evidence:
            raise ValueError("evidence is implied by the stored noise in a simulation; leave it out")
        world = self._world(dict(query.do))
        rows, index = self._rows, self._index
        if query.units is not None:
            pos = self._index.get_indexer(list(query.units))
            if (pos < 0).any():
                raise KeyError("some units are not in this dataset")
            rows, index = rows[pos], index[pos]
        return pd.DataFrame({o: self.scm.decode(o, world[o][rows]) for o in query.outcomes}, index=index)

    def probability_of_causation(self, query: ProbabilityOfCausation, n_mc: int = 200_000) -> float:
        """PNS, PN or PS from both potential outcomes of each unit.

        ``scope="sample"``: over these units. ``scope="superpopulation"``: over a
        fresh draw of ``n_mc`` units.
        """
        t, y, (a, b) = query.treatment, query.outcome, query.contrast
        v = query.outcome_value
        if query.scope == "superpopulation":
            if getattr(self.scm, "fixed_population", False):
                raise ValueError("a network world is a fixed population; use scope='sample'")
            rng = np.random.default_rng([self._seed, 3])
            noise = self.scm.sample_noise(n_mc, rng)
            factual = self.scm.evaluate(noise, self._seed)
            y_a = self.scm.do({t: a}).evaluate(noise, self._seed)[y]
            y_b = self.scm.do({t: b}).evaluate(noise, self._seed)[y]
            tf, y_f = factual[t], factual[y]
        else:
            y_a = self._world({t: a})[y][self._rows]
            y_b = self._world({t: b})[y][self._rows]
            tf, y_f = self._factual[t][self._rows], self._factual[y][self._rows]
        ya = np.asarray(self.scm.decode(y, y_a)) == v
        yb = np.asarray(self.scm.decode(y, y_b)) == v
        if query.measure == "pns":
            return float(np.mean(ya & ~yb))
        yf = np.asarray(self.scm.decode(y, y_f)) == v
        if query.measure == "pn":
            group = (tf == self._arm_codes(t, a)) & yf
            if not group.any():
                raise ValueError("no units were treated and had the outcome")
            return float(np.mean(~yb[group]))
        group = (tf == self._arm_codes(t, b)) & ~yf
        if not group.any():
            raise ValueError("no units had the reference arm and no outcome")
        return float(np.mean(ya[group]))

    def survival_effect(self, query: SurvivalEffect) -> float:
        spec = self._specs.get(query.outcome)
        if spec is None or spec.kind is not VarKind.TIME_TO_EVENT or not spec.latent_time:
            raise ValueError(f"{query.outcome!r} is not a time-to-event variable with a latent_time in this world")
        t, (a, b), h = query.treatment, query.contrast, query.horizon
        ta = self._world({t: a})[spec.latent_time][self._rows]
        tb = self._world({t: b})[spec.latent_time][self._rows]
        mask = self._population_mask(t, a, b, query.population)
        ta, tb = ta[mask], tb[mask]
        if query.measure == "survival":
            return float(np.mean(ta > h) - np.mean(tb > h))
        if query.measure == "risk":
            return float(np.mean(ta <= h) - np.mean(tb <= h))
        return float(np.mean(np.minimum(ta, h)) - np.mean(np.minimum(tb, h)))

    def network_effects(self, query: NetworkEffects) -> dict[str, float]:
        from .network import network_effects_truth

        return network_effects_truth(self.scm, self._noise, query, self._rows, seed=self._seed)


class SimulatedDataset:
    """Observed data, the model that generated it, and the truth.

    Attributes
    ----------
    data : CausalData
        Observed columns only, with roles.
    scm : SCM
        The generating model.
    truth : Truth
        Exact answers for these rows.
    full : DataFrame
        Every variable, hidden ones included.
    """

    def __init__(
        self,
        scm: SCM,
        noise: Noise,
        factual: Values,
        rows: np.ndarray | None = None,
        index: pd.Index | None = None,
        roles: Mapping[str, Any] | None = None,
        extra_specs: Iterable[VariableSpec] = (),
        seed: int = 0,
        drop: Iterable[str] = (),
        name: str = "",
    ) -> None:
        self.scm = scm
        self.name = name
        self._noise = noise
        self._factual = factual
        n_total = len(next(v for v in factual.values()))
        self._rows = np.arange(n_total) if rows is None else np.asarray(rows, dtype=int)
        self._index = pd.RangeIndex(len(self._rows)) if index is None else index
        self._roles = dict(roles or {})
        self._extra_specs = list(extra_specs)
        self._drop = set(drop)
        self._seed = seed
        full = scm.to_frame({k: v[self._rows] for k, v in factual.items()}, index=self._index)
        self.full = full
        obs_cols = [c for c in scm.observed if c not in self._drop]
        types: dict[str, Any] = {c: VariableSpec(c, scm.specs[c].kind, levels=scm.specs[c].levels) for c in obs_cols}
        for s in self._extra_specs:
            types[s.name] = s
        network = getattr(scm, "adjacency", None)
        if network is not None and rows is not None:
            network = network[self._rows][:, self._rows]
        self.data = CausalData(full[obs_cols], types=types, network=network, **self._roles)
        self.truth = Truth(scm, noise, self._rows, self._index, factual, specs=types, seed=seed)

    @property
    def graph(self) -> DAG:
        return self.scm.graph

    def __len__(self) -> int:
        return len(self._rows)

    def __repr__(self) -> str:
        label = f"{self.name}: " if self.name else ""
        hidden = sorted(self.scm.hidden)
        return f"SimulatedDataset({label}n={len(self)}, observed={len(self.data.columns)}, hidden={hidden})"

    def with_assignment(self, treatment: str, values: Any) -> SimulatedDataset:
        """The same units (same noise, same truth) with ``treatment`` set to ``values``, as a design would.

        Used to re-run a randomised design on a fixed population (a network
        world): only the treatment and what it affects change.
        """
        factual = self.scm.do({treatment: values}).evaluate(self._noise, random_state=self._seed)
        if len(self._rows) != len(next(iter(factual.values()))):
            raise ValueError("with_assignment needs the whole simulated population, not a subset")
        return SimulatedDataset(
            self.scm,
            self._noise,
            factual,
            rows=None,
            index=self._index,
            roles=self._roles,
            extra_specs=self._extra_specs,
            seed=self._seed,
            drop=self._drop,
            name=self.name,
        )

    def _subset(self, pos: np.ndarray) -> SimulatedDataset:
        return SimulatedDataset(
            self.scm,
            self._noise,
            self._factual,
            rows=self._rows[pos],
            index=self._index[pos],
            roles=self._roles,
            extra_specs=self._extra_specs,
            seed=self._seed,
            drop=self._drop,
            name=self.name,
        )

    def split(
        self, test_size: float = 0.5, random_state: RandomState = None
    ) -> tuple[SimulatedDataset, SimulatedDataset]:
        """``(train, test)``: each has its own data and a truth restricted to its rows."""
        if getattr(self.scm, "fixed_population", False):
            raise ValueError("units on a network interact; split by cluster instead of by row")
        if not 0 < test_size < 1:
            raise ValueError("test_size is a fraction between 0 and 1")
        rng = check_random_state(random_state)
        perm = rng.permutation(len(self._rows))
        k = int(round(test_size * len(perm)))
        test, train = np.sort(perm[:k]), np.sort(perm[k:])
        return self._subset(train), self._subset(test)


def simulate(
    scm: SCM,
    n: int,
    random_state: RandomState = None,
    treatment: Hashable | None = None,
    outcome: Hashable | None = None,
    covariates: Iterable[Hashable] | None = None,
    extra_specs: Iterable[VariableSpec] = (),
    drop: Iterable[str] = (),
    name: str = "",
) -> SimulatedDataset:
    """Draw ``n`` units from ``scm`` and wrap them with their truth."""
    if isinstance(random_state, np.random.Generator):
        seed = int(random_state.integers(2**31))
        rng = random_state
    else:
        seed = int(random_state) if random_state is not None else int(np.random.SeedSequence().entropy % 2**31)
        rng = np.random.default_rng(seed)
    noise = scm.sample_noise(n, rng)
    factual = scm.evaluate(noise, seed)  # the seed the truth uses, so a random policy draws the same values there
    roles = {
        k: v for k, v in {"treatment": treatment, "outcome": outcome, "covariates": covariates}.items() if v is not None
    }
    return SimulatedDataset(scm, noise, factual, roles=roles, extra_specs=extra_specs, seed=seed, drop=drop, name=name)


def _hashable(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return (v.shape, v.tobytes())
    return v


def _exact_propensity(mech, pa: Mapping[str, np.ndarray], n: int) -> np.ndarray | None:
    """Arm probabilities in closed form, or ``None`` when the mechanism has none."""
    from scipy import special, stats

    if isinstance(mech, Categorical):
        return mech.probabilities(pa, n)
    if isinstance(mech, Threshold) and isinstance(mech.noise, Logistic | Gaussian):
        z = mech.eta(pa, n) / mech.noise.scale
        p1 = special.expit(z) if isinstance(mech.noise, Logistic) else stats.norm.cdf(z)
        return np.column_stack([1 - p1, p1])
    return None


def _overlap_h(e: np.ndarray, a: Any, b: Any) -> np.ndarray:
    ea, eb = e[:, int(a)], e[:, int(b)]
    return ea * eb / np.maximum(ea + eb, 1e-300)
