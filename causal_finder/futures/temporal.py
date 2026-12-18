#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (causalsim/futures/temporal.py). Modified for causal-finder:
# scenarios are causal_finder Scenario queries (levers and nodes, set, ramp and release,
# step labels), parameter draws and per-node noise are seeded so every scenario of a
# comparison shares them (common random numbers), results are ScenarioResult objects,
# claims are left out, and steps replace years.
"""Declared temporal structural causal models for scenarios (the futures engine).

A :class:`TemporalSCM` unrolls a causal graph over a horizon of steps. The
unrolled graph stays acyclic (every loop goes through a lag), so results for
static SCMs carry over. Values are vectorised over Monte Carlo draws: each
node at each step is an array of shape ``(draws,)``. Each draw has its own
parameter values (from declared priors) and its own noise.

Every run of the same model uses the same parameter draws and the same noise
(common random numbers), so the difference between two scenarios is a
causal contrast, not Monte Carlo noise, and two identical scenarios differ
by exactly zero.

Extrapolation is declared, not silent: :meth:`TemporalSCM.mechanism` gives an
edge a valid range, and every step where a parent leaves it is recorded
(``support`` diagnostic). Structural rules change the graph itself when a
condition fires, per draw.

>>> import causal_finder as cf
>>> m = TemporalSCM(horizon=range(10), draws=500, random_state=0)
>>> _ = m.parameter("decay", "uniform", low=0.7, high=0.9)
>>> _ = m.lever("outreach", default=0.0)
>>> _ = m.state("engaged", lambda c: c.p.decay * c.lag("engaged") + c["outreach"] + 0.1 * c.normal(),
...             parents=["engaged:lag(1)", "outreach"], init=lambda p: 1.0)
>>> base, push = m.run(), m.run(cf.Scenario("push").at(3, outreach=cf.Ramp(0.5, over=2)))
>>> bool(abs(push.contrast(base).mean("engaged")[2]) == 0.0)
True
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from ..core.query import Ramp, Scenario
from .mechanism import MechanismPrior, SupportReport
from .result import ScenarioResult
from .structural import StructuralIntervention, StructuralRule, _Rewire

_LAG = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*lag\(\s*(\d+)\s*\)\s*$")


def _parse_parent(spec: str):
    """'junior:lag(10)' -> ('junior', 10); 'automation' -> ('automation', 0)."""
    m = _LAG.match(spec)
    if m:
        return m.group(1), int(m.group(2))
    if ":" in spec:
        raise ValueError(f"bad parent spec {spec!r}; use 'name' or 'name:lag(k)'")
    return spec.strip(), 0


class Context:
    """Passed to every equation. Gives current values, lags, parameters, levers and noise."""

    def __init__(self, scm, t, cur, hist, params, levers, masks, seed=None):
        self._scm = scm
        self.t = t
        self.step = scm.steps[t]  # step label: a year, a YYYYMM month, any sortable int
        self._cur = cur
        self._hist = hist
        self._masks = masks
        self.p = params
        self._levers = levers
        self._seed = seed or {}
        self._node = None

    def __getitem__(self, name):
        if name in self._levers:
            return self._levers[name][self.t]
        if name not in self._cur:
            raise KeyError(
                f"{name!r} is not available at step {self.step}. Either it is "
                f"not a declared node, or it is computed later in the "
                f"topological order and needs a lag."
            )
        val = self._cur[name]
        return self._apply_mask(name, val, 0)

    def lag(self, name, k=1):
        """Value of `name` k steps back. Before the horizon, uses pre-history or the init value."""
        if k < 1:
            return self[name]
        idx = self.t - k
        series = self._hist[name]
        if idx >= 0:
            val = series[idx]
        else:
            pre = self._scm._pre_history.get(name)
            if pre is not None:
                # pre[-1] is the step immediately before t=0
                j = max(0, len(pre) + idx)
                val = pre[j]
            elif name in self._seed:
                val = self._seed[name]
            else:
                raise KeyError(
                    f"{name!r} needs {k} steps of history before the horizon. "
                    "Declare pre_history=... or init=... on it."
                )
        return self._apply_mask(name, val, k)

    def normal(self, key: str = "", scale: float = 1.0) -> np.ndarray:
        """Standard normal noise for this node and step, one value per draw.

        The same node, step and ``key`` give the same values in every run of the
        model, so scenarios share their noise (common random numbers).
        """
        return scale * self._scm._noise(self._node, self.t, key, "normal")

    def uniform(self, key: str = "") -> np.ndarray:
        """Uniform(0, 1) noise for this node and step, shared across runs like :meth:`normal`."""
        return self._scm._noise(self._node, self.t, key, "uniform")

    def _apply_mask(self, name, val, k):
        """Apply a structural rule on the edge name -> current node, if any."""
        mask = self._masks.get((name, self._node))
        if mask is None:
            return val
        active, on_removed = mask
        restored = self._masks.get(("+restore", name, self._node))
        if restored is not None:
            active = np.asarray(active, dtype=bool) | restored
        if isinstance(on_removed, _Rewire):
            node, self._node, saved = on_removed.node, None, self._node
            try:
                on_removed = self[node] if k < 1 else self.lag(node, k)
            finally:
                self._node = saved
        return np.where(active, val, on_removed)

    def lever(self, name):
        return self._levers[name][self.t]


class TemporalSCM:
    """A causal graph unrolled over a horizon, with parameter priors, levers and declared mechanisms.

    Parameters
    ----------
    horizon : iterable of int
        Step labels (``range(24)``, years, ``YYYYMM`` months: any sortable ints).
    draws : int
        Monte Carlo draws (each with its own parameters and noise).
    random_state : int, optional
        Seeds the parameter draws and the noise. Every run uses the same ones.

    Notes
    -----
    Build the model with :meth:`parameter`, :meth:`lever`, :meth:`add_equation`,
    :meth:`state`, :meth:`exogenous`, :meth:`empirical_path`,
    :meth:`mechanism` and :meth:`structural_rule`, then :meth:`run` scenarios.
    A scenario (:class:`~causal_finder.core.query.Scenario`) may set or ramp a
    lever, or set a node (a ``do`` on it, overriding its equation), from a
    step label on.
    """

    def __init__(self, horizon: Iterable[int], draws: int = 1000, random_state: int | None = None):
        self.steps = [int(s) for s in horizon]
        if not self.steps:
            raise ValueError("the horizon has no steps")
        if sorted(self.steps) != self.steps or len(set(self.steps)) != len(self.steps):
            raise ValueError("step labels must be increasing")
        if int(draws) < 1:
            raise ValueError("draws must be positive")
        self.draws = int(draws)
        self.random_state = random_state
        self._seed = int(np.random.SeedSequence(random_state).entropy % 2**63) if random_state is None else random_state
        self._equations: dict[str, Callable] = {}
        self._parents: dict[str, list[tuple[str, int]]] = {}
        self._states: set[str] = set()
        self._inits: dict[str, Callable] = {}
        self._pre_history: dict[str, list] = {}
        self._param_specs: dict[str, dict] = {}
        self._levers: dict[str, float] = {}
        self._mechanisms: dict[tuple[str, str], MechanismPrior] = {}
        self._rules: list[StructuralRule] = []
        self._order: list[str] | None = None
        self._noise_cache: dict = {}

    # ---------------------------------------------------------------- setup
    def parameter(self, name, dist="normal", **kw):
        """Declare a prior. ``dist`` in {normal, lognormal, uniform, fixed, choice}.

        ``choice`` draws from a finite set: ``parameter("regime", "choice",
        values=[0.8, 1.0, 1.3], p=[0.25, 0.5, 0.25])``; ``p`` is optional.
        """
        if dist == "choice":
            vals = np.asarray(kw.get("values", ()), dtype=float)
            if vals.size == 0:
                raise ValueError("choice needs values=[...]")
            kw["values"] = vals
            kw["p"] = _normalize(kw.get("p"), len(vals))
        if dist not in ("normal", "lognormal", "uniform", "fixed", "choice", "index"):
            raise ValueError(f"unknown dist {dist!r}")
        self._param_specs[name] = dict(dist=dist, **kw)
        return self

    def empirical_path(self, name, paths, weights=None):
        """An exogenous node whose path is resampled from observed history.

        ``paths`` has one row per past episode and one column per step of the
        horizon. Each draw picks one row (with optional ``weights``), so the
        correlation across steps within an episode is kept. The pick is a
        sampled parameter, so every scenario sees the same episode in the same draw.
        """
        arr = np.asarray(paths, dtype=float)
        if arr.ndim != 2:
            raise ValueError("paths must be 2-D: (episodes, steps)")
        if arr.shape[1] < len(self.steps):
            raise ValueError(
                f"paths cover {arr.shape[1]} steps but the horizon has {len(self.steps)}; give one column per step"
            )
        key = f"_pick_{name}"
        self._param_specs[key] = dict(dist="index", n=arr.shape[0], p=_normalize(weights, arr.shape[0]))
        self.exogenous(name, lambda c, a=arr, k=key: a[c.p[k], c.t])
        return self

    def lever(self, name, default=0.0):
        """A policy variable that scenarios intervene on."""
        self._levers[name] = float(default)
        return self

    def add_equation(self, name, fn, parents: Sequence[str] = (), pre_history=None):
        if name in self._levers:
            raise ValueError(f"{name!r} is a lever; a node needs another name")
        self._equations[name] = fn
        self._parents[name] = [_parse_parent(s) for s in parents]
        if pre_history is not None:
            self._pre_history[name] = list(pre_history)
        self._order = None
        return self

    def state(self, name, fn, parents: Sequence[str] = (), init=None, pre_history=None):
        """A node carrying memory. ``init(params)`` sets its value before the horizon."""
        self.add_equation(name, fn, parents, pre_history)
        self._states.add(name)
        if init is not None:
            self._inits[name] = init
        return self

    def exogenous(self, name, fn):
        """A node with no parents inside the graph."""
        return self.add_equation(name, fn, parents=())

    def mechanism(
        self, edge: str, form: str = "declared", valid_range=None, saturates_at=None, outside="flag", note=""
    ):
        """Declare the mechanism on an edge, e.g. ``"engaged ~ outreach"``.

        Values of the parent outside ``valid_range`` are recorded (``outside="flag"``),
        clipped (``"clip"``) or refused (``"error"``).
        """
        child, _, parent = [s.strip() for s in edge.partition("~")]
        if not parent:
            raise ValueError("edge must look like 'child ~ parent'")
        self._mechanisms[(parent, child)] = MechanismPrior(
            parent=parent,
            child=child,
            form=form,
            valid_range=valid_range,
            saturates_at=saturates_at,
            outside=outside,
            note=note,
        )
        return self

    def structural_rule(self, when, apply: StructuralIntervention, note=""):
        """Change the graph itself when a condition fires (per draw). See :class:`StructuralRule`."""
        self._rules.append(StructuralRule(when=when, apply=apply, note=note))
        return self

    # ------------------------------------------------------------ internals
    @property
    def nodes(self) -> list[str]:
        return list(self._topo())

    def _topo(self):
        if self._order is not None:
            return self._order
        deps = {n: {p for p, k in ps if k == 0 and p in self._equations} for n, ps in self._parents.items()}
        order, seen, temp = [], set(), set()

        def visit(n):
            if n in seen:
                return
            if n in temp:
                raise ValueError(
                    f"cycle through {n!r} at lag 0. Break it with a lag, "
                    "which is what makes the unrolled graph acyclic."
                )
            temp.add(n)
            for d in sorted(deps.get(n, ())):
                visit(d)
            temp.discard(n)
            seen.add(n)
            order.append(n)

        for n in sorted(self._equations):
            visit(n)
        self._order = order
        return order

    def sample_params(self, draws=None):
        """The parameter draws. The same every time (seeded), so scenarios share them."""
        n = draws or self.draws
        rng = np.random.default_rng([self._seed, 0])
        out = {}
        for name in sorted(self._param_specs):
            spec = self._param_specs[name]
            d = spec["dist"]
            if d == "normal":
                out[name] = rng.normal(spec["loc"], spec["scale"], n)
            elif d == "lognormal":
                out[name] = rng.lognormal(spec["mean"], spec["sigma"], n)
            elif d == "uniform":
                out[name] = rng.uniform(spec["low"], spec["high"], n)
            elif d == "fixed":
                out[name] = np.full(n, float(spec["value"]))
            elif d == "choice":
                out[name] = rng.choice(spec["values"], size=n, p=spec["p"])
            else:  # index
                out[name] = rng.choice(spec["n"], size=n, p=spec["p"])
        return _Params(out)

    def _noise(self, node, t, key, kind):
        k = (node, t, key, kind, self.draws)
        if k not in self._noise_cache:
            words = [self._seed, 1, t, *map(ord, f"{node}\x00{key}\x00{kind}")]
            rng = np.random.default_rng(words)
            self._noise_cache[k] = rng.standard_normal(self.draws) if kind == "normal" else rng.random(self.draws)
        return self._noise_cache[k]

    def _schedule(self, scenario: Scenario | None) -> dict[int, list[tuple[str, object]]]:
        """Scenario plan by step index: a label before the horizon acts at its first step, a label between steps
        at the next step, a label after it never."""
        out: dict[int, list] = defaultdict(list)
        if scenario is None:
            return out
        known = set(self._equations) | set(self._levers)
        for label in sorted(scenario.plan):
            if label > self.steps[-1]:
                continue
            idx = next(k for k, s in enumerate(self.steps) if s >= label)
            for var, v in scenario.plan[label].items():
                if var not in known:
                    raise KeyError(f"{var!r} is neither a lever nor a node of the model")
                if v is None and var in self._levers:
                    v = self._levers[var]
                out[idx].append((var, v))
        return out

    # ----------------------------------------------------------------- run
    def run(self, scenario: Scenario | None = None) -> ScenarioResult:
        """Simulate the horizon under ``scenario`` (``None``: the baseline, every lever at its default)."""
        n = self.draws
        p = self.sample_params(n)
        order = self._topo()
        schedule = self._schedule(scenario)

        hist = {name: [] for name in self._equations}
        lever_paths = {name: [] for name in self._levers}
        lever_now = {name: np.full(n, v) for name, v in self._levers.items()}
        support = SupportReport()
        fired = defaultdict(list)
        active: dict[str, object] = {}

        prev, seed = {}, {}
        for name in self._states:
            init = self._inits.get(name)
            v = np.asarray(init(p), dtype=float) * np.ones(n) if init is not None else np.zeros(n)
            prev[name] = v
            seed[name] = v

        for t in range(len(self.steps)):
            for var, v in schedule.get(t, ()):
                if var in self._levers:
                    if isinstance(v, Ramp):
                        active[var] = (v, t, lever_now[var].copy())
                    else:
                        active.pop(var, None)
                        lever_now[var] = np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
                elif v is None:
                    active.pop(var, None)
                elif isinstance(v, Ramp):
                    base = hist[var][t - 1] if t > 0 else seed.get(var, np.zeros(n))
                    active[var] = (v, t, np.asarray(base, dtype=float).copy())
                else:
                    active[var] = np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
            for var in self._levers:
                if var in active:
                    ramp, t0, base = active[var]
                    lever_now[var] = ramp.value(base, t - t0) * np.ones(n)
                lever_paths[var].append(lever_now[var])
            levers = {k: v for k, v in lever_paths.items()}

            cur = dict(prev)
            masks = {}
            ctx = Context(self, t, cur, hist, p, levers, masks, seed=seed)
            for name in order:
                ctx._node = name
                for parent, lag in self._parents[name]:
                    mech = self._mechanisms.get((parent, name))
                    if mech is None:
                        continue
                    try:
                        val = ctx[parent] if lag == 0 else ctx.lag(parent, lag)
                    except KeyError:
                        continue
                    val = mech.enforce(val, self.steps[t], support)
                    if lag == 0:
                        cur[parent] = val
                if name in active:
                    a = active[name]
                    value = a[0].value(a[2], t - a[1]) * np.ones(n) if isinstance(a, tuple) else a
                else:
                    value = np.asarray(self._equations[name](ctx), dtype=float)
                    if value.ndim == 0:
                        value = np.full(n, float(value))
                cur[name] = value

                for rule in self._rules:
                    if rule.armed or not rule.depends_on(name, cur):
                        continue
                    on = rule.evaluate(ctx, cur, levers, t)
                    if on is None:
                        continue
                    frac = rule.fired_fraction(on)
                    if frac > 0:
                        rule.install(masks, on)
                        fired[rule.note or repr(rule.apply)].append((self.steps[t], frac))

            for name in order:
                hist[name].append(cur[name])
            prev = {k: cur[k] for k in self._states}
            for rule in self._rules:
                rule.reset_step()

        series = {k: np.array(v) for k, v in hist.items()}  # (steps, draws)
        series.update({k: np.array(v) for k, v in lever_paths.items()})
        return ScenarioResult.from_series(
            scenario if scenario is not None else Scenario("baseline"),
            series,
            self.steps,
            support=support,
            fired=dict(fired),
            params=p,
            method="futures.TemporalSCM",
        )


def _normalize(weights, n):
    """None -> uniform; otherwise non-negative weights scaled to sum to one."""
    if weights is None:
        return None
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,):
        raise ValueError(f"expected {n} weights, got shape {w.shape}")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative and not all zero")
    return w / w.sum()


class _Params:
    """Attribute access over sampled parameter arrays."""

    def __init__(self, d):
        self.__dict__.update(d)
        self._d = d

    def __getitem__(self, k):
        return self._d[k]

    def keys(self):
        return self._d.keys()

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._d)
