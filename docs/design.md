# causal-finder: architecture design

*Find causes, measure effects, simulate what's next.*

| | |
|---|---|
| Status | Proposal, for review. No code is written until this is approved. |
| Package | `pip install causal-finder`, `import causal_finder as cf` (the name is free on PyPI as of 2026-12-17) |
| Python | 3.11 and later (3.10 reached end of life in October 2026) |
| Licence | Proposed: Apache-2.0 (see [Open questions](#11-open-questions)) |

## Contents

1. [Summary](#1-summary)
2. [Goals, non-goals and principles](#2-goals-non-goals-and-principles)
3. [Core abstractions](#3-core-abstractions)
4. [One interface: `fit` then `estimate`](#4-one-interface-fit-then-estimate)
5. [Module layout](#5-module-layout)
6. [Dependency policy](#6-dependency-policy)
7. [What to take from causalsim](#7-what-to-take-from-causalsim)
8. [Testing standard](#8-testing-standard)
9. [Evaluation and benchmarks](#9-evaluation-and-benchmarks)
10. [Roadmap](#10-roadmap)
11. [Open questions](#11-open-questions)
12. [Appendix: assumptions and failure modes by method family](#12-appendix-assumptions-and-failure-modes-by-method-family)
13. [References](#13-references)

---

## 1. Summary

causal-finder is a Python library that covers the whole causal workflow:
simulate data whose causal truth is known, discover structure, estimate effects
(ATE, CATE, ITE, uplift), answer unit-level counterfactuals, simulate scenarios
forward in time, and simulate agents on networks. Validation (overlap,
sensitivity, refutation, interval coverage) is part of every result, not a
separate step the user may forget.

The design rests on four decisions:

1. **Truth travels with simulated data.** A `SimulatedDataset` carries the data,
   the true graph, the structural causal model that made it, and the exogenous
   noise of every unit. Any estimate the library makes can be scored against the
   exact answer, including unit-level counterfactuals and spillover effects.
2. **One interface.** Every method is `Method(config).fit(data).estimate(query)`.
   The query is a typed estimand (`ATE`, `CATE`, `Counterfactual`, `Scenario`,
   `NetworkEffects`, `Structure`), and the answer is always a `Result` with a
   point estimate, uncertainty, diagnostics and the assumptions it rests on.
3. **Small core, optional everything else.** The core depends on NumPy, SciPy,
   pandas and scikit-learn only. Reference libraries (causal-learn, lingam,
   EconML, DoWhy, CausalML) are test and benchmark dependencies, never runtime
   ones.
4. **causalsim is a source of tested parts, not a base.** Its discovery
   algorithms, temporal SCM engine and a few diagnostics passed known-answer
   audits and are worth porting. Its estimators, agent simulator and simulator
   facade are rewritten, because they lack cross-fitting, typed results or a
   correct treatment/spillover separation (Section 7).

The main applications are next-best-action / next-best-offer (NBA/NBO) and
churn in banking. They shape three requirements that are in scope from the
first estimation release: **multi-valued treatments** (several offers, plus "no
offer"), **binary outcomes** (churned or not), and **policy choice under
budget and capacity constraints**. All banking examples use synthetic worlds
only.

---

## 2. Goals, non-goals and principles

### Goals

- Every method can be checked against known truth on simulated data.
- Results state their uncertainty and the assumptions that make them causal.
- The same mental model across discovery, estimation, counterfactuals, futures
  and agents.
- Methods can be swapped when a benchmark shows a better one, without changing
  user code beyond the constructor.

### Non-goals (for now)

- A GUI, an LLM chat layer or an MCP server. causalsim has these; they can be
  a separate package later.
- Marketing mix modelling and channel attribution. causalsim's marketing worlds
  stay there (Section 7).
- Distributed execution before the methods are correct (Spark and MLflow are
  Phase 7).
- Bayesian structure learning and deep causal models in the first releases.

### Principles

1. **No silent assumptions.** If a method needs causal sufficiency,
   faithfulness, linearity, non-Gaussian noise, positivity or no interference,
   the `Result` lists it, and says whether it was checked, can be checked, or
   is untestable and covered only by sensitivity analysis.
2. **Warn loudly, never clip quietly.** causalsim's audit found propensity
   scores clipped without a word, intervals that could never include zero, and
   a validator that called every effect robust. Diagnostics are first-class
   objects and also raise Python warnings.
3. **No evaluation on training data.** Unit-level metrics (Qini, AUUC, PEHE,
   policy value) refuse rows the model was fitted on unless the caller passes
   `allow_in_sample=True`, and then the result is marked as in-sample
   (Section 3.7).
4. **Cross-fitting by default** for any estimator with nuisance models.
5. **No global random state.** Everything takes `random_state` (an int, a
   `numpy.random.Generator` or `None`) and passes generators down.
6. **"Better" needs evidence.** Documentation and release notes say a method
   is better only when the benchmark harness shows it, over many seeds, with
   intervals (Section 9).

---

## 3. Core abstractions

```
VariableSpec ─┐
              ├─> CausalData ──────────────┐
Graph ────────┤                            │
              └─> SCM ──> SimulatedDataset ├─> Method.fit(data) ──> .estimate(Query) ──> Result
                          (data + Truth)   │                                         (Uncertainty,
Query (ATE, CATE, ITE, Counterfactual,  ───┘                                          Diagnostics,
       Scenario, NetworkEffects, Structure)                                           Assumptions)
```

### 3.1 Variables and `CausalData`

`VariableSpec(name, kind, levels=None, observed=True)` where `kind` is one of
`continuous`, `binary`, `categorical`, `ordinal`, `count`. Types matter: they
choose conditional independence tests, scores, mechanisms and nuisance models,
and decide whether a counterfactual is point-identified.

`CausalData` wraps a `pandas.DataFrame` with roles and structure:

```python
data = cf.CausalData(
    df,
    treatment="offer",                 # may be multi-valued
    outcome="churned",
    covariates=["tenure", "balance", "segment"],
    types={"offer": "categorical", "churned": "binary", "segment": "categorical"},
    unit="customer_id",                # optional
    time="month",                      # optional, for panels and sequences
    network=adjacency,                 # optional, sparse matrix aligned with units
)
```

It validates types and roles once, so methods do not each re-check. It carries a
row fingerprint used for leakage checks (Section 3.7) and offers
`split(...)`, `folds(k, stratify=..., group=...)` and `subset(...)`. It is
immutable: methods never change the user's data.

### 3.2 `Graph`

One immutable `Graph` class with typed edge marks, plus views that validate a
class of graph:

| View | Edges allowed | Produced by |
|---|---|---|
| `DAG` | `->` | simulation, LiNGAM, NOTEARS, user |
| `CPDAG` | `->`, `--` | PC, GES (Markov equivalence class) |
| `ADMG` | `->`, `<->` | latent projection of a DAG with hidden confounders |
| `PAG` | `->`, `<->`, `o->`, `o-o` | FCI (later phase) |
| `TimeGraph` | `->` between `(variable, lag)` nodes | temporal SCMs, Granger, VARLiNGAM |

Operations: `parents`, `children`, `ancestors`, `descendants`,
`d_separated(x, y, given)`, `is_acyclic`, `to_cpdag()`, `latent_projection(hidden)`,
`consistent_extensions()` (DAGs in a CPDAG), `backdoor_sets(t, y)`,
`frontdoor_sets(t, y)`, `to_dict()`, `from_dict()`, `to_networkx()` (optional
extra). NetworkX is not required for any of these.

Using one class with marks, rather than causalsim's
`{variable: [its causes]}` with "listed both ways means undirected", removes
a source of ambiguity: an undirected edge is a different object from two
directed edges, and a cycle can't be represented by accident.

### 3.3 `SCM` and mechanisms

An `SCM` is a `DAG` (or `TimeGraph`), a `VariableSpec` per node and a
`Mechanism` per node. Exogenous noise is explicit and stored per unit, which is
what makes exact counterfactual truth possible.

| Mechanism | Form | Noise | Counterfactual in simulation |
|---|---|---|---|
| `Linear` | `sum(b_i * pa_i) + c` | Gaussian, uniform, Laplace, empirical | exact |
| `Additive(f)` | `f(pa) + U` for any callable or sampled function | any | exact |
| `Threshold(f)` | `1[f(pa) + U > 0]`, `U` logistic or Gaussian | latent | exact given the stored `U` |
| `GumbelMax(f)` | `argmax_k f_k(pa) + G_k` | Gumbel per level | exact given the stored `G` |
| `Poisson(f)` | inverse-CDF with stored uniform | uniform | exact given the stored uniform |
| `Custom(fn)` | `fn(parents, noise, rng)` | user-defined | exact if `fn` is deterministic in `noise` |

Supported in Phase 1:

- **Mixed types** through the mechanisms above.
- **Hidden confounders**: nodes with `observed=False`. The dataset drops them;
  the truth keeps both the full DAG and its `ADMG` projection.
- **Interventions**: `do` (hard), `shift` (add a constant or a function of the
  current value), `stochastic` (draw from a policy, possibly depending on
  covariates), and structural edits (remove or rewire an edge). Each returns a
  new `SCM`; the original is never mutated.
- **Time lags**: `TemporalSCM` unrolls lagged parents over a horizon (ported
  from causalsim, Section 7).
- **Network spillover**: `NetworkSCM` adds an adjacency matrix and exposure
  functions, so a unit's outcome can depend on neighbours' treatments
  (Section 3.6).

Note on counterfactual truth for discrete variables: the observational
distribution does not determine which noise model is "right" for a binary or
categorical variable, so unit-level counterfactuals are a property of the chosen
mechanism. The simulator's truth is exact for the model that generated the
data; estimators working from data alone must return bounds unless an extra
assumption (such as monotonicity) is stated (Section 4.4).

### 3.4 `SimulatedDataset` and `Truth`

```python
ds = cf.simulate.worlds.churn(n=50_000, offers=["none", "fee_waiver", "rate_bump"],
                              hidden_confounding=0.3, random_state=7)
ds.data      # CausalData, observed columns only
ds.graph     # true DAG over observed and hidden variables
ds.scm       # the generating SCM
ds.truth     # Truth object
```

`Truth` answers every query type exactly from the stored SCM and noise:

- `truth.graph`, `truth.cpdag`, `truth.admg`
- `truth.ate(query)`, `truth.cate(query, X)` (from the mechanism, not a
  regression), `truth.ite(query)` (both potential outcomes per unit)
- `truth.counterfactual(query)` (same noise, new intervention)
- `truth.trajectory(scenario)` for temporal worlds
- `truth.network_effects(query)` for direct, spillover and total effects

Population estimands come in two flavours, and each `Truth` method says which it
returns: the **sample** quantity (average over the units drawn) and the
**superpopulation** quantity (analytic, or by a large separate Monte Carlo draw).
Interval coverage is checked against the one the estimator targets.

`ds.split(test_size=0.5, random_state=...)` returns two `SimulatedDataset`s
whose truths are restricted to their own rows. This is how "never evaluate on
training data" is made easy to follow.

Generators in `cf.simulate.generators`: random DAGs (Erdős–Rényi, scale-free,
layered/tiered), random SCMs with chosen type mix, noise families, effect sizes,
non-linearity, confounding strength, overlap level, and number of hidden
variables. Banking worlds in `cf.simulate.worlds` (NBA/NBO with several offers,
churn with heterogeneous response) are fully synthetic and documented.

### 3.5 Queries (estimands)

A query says what is being asked, independent of how it is answered.

| Query | Meaning |
|---|---|
| `Structure()` | the causal graph (default query for discoverers) |
| `ATE(t, y, contrast=(a, b))` | `E[Y(a) - Y(b)]`; `ATT`, `ATC` variants |
| `CATE(t, y, contrast, by=X)` | `E[Y(a) - Y(b) | X]` |
| `ITE(t, y, contrast)` | per-unit effect with a predictive interval |
| `Uplift(t, y, arms)` | CATE for every arm against control, for ranking and targeting |
| `Counterfactual(do, outcome, units, evidence)` | what would these units' outcome have been |
| `Scenario(name, interventions over time)` | trajectory under a plan; contrasts between scenarios |
| `Policy(arms, budget, capacity)` | the best assignment rule and its value |
| `NetworkEffects(t, y, exposure, saturation)` | direct, spillover, total, overall effects |

Multi-valued treatments are supported from the first estimation release: every
contrast names its two arms, and `Uplift` and `Policy` handle K arms.

`cf.identify(graph, query)` returns an identification strategy (backdoor set,
frontdoor, instrument) or raises `NotIdentified` with the open paths named.
Estimators call it when given a graph. Without a graph, the user supplies the
adjustment set and the result records the assumption "adjustment set asserted by
user".

### 3.6 Methods

All methods share a base class (Section 4). The families:

| Family | Base class | Examples |
|---|---|---|
| Discovery | `Discoverer` | `PC`, `GES`, `DirectLiNGAM`, `ICALiNGAM`, `VARLiNGAM`, `NOTEARS`, `Granger`, `BootstrapEnsemble` |
| Effect estimation | `Estimator` | `DifferenceInMeans`, `RegressionAdjustment`, `IPW`, `AIPW`, `DML` (PLR, IRM) |
| Heterogeneous effects | `CATEEstimator` | `SLearner`, `TLearner`, `XLearner`, `RLearner`, `DRLearner` |
| Counterfactuals | `CounterfactualEngine` | `FittedSCM` (abduction, action, prediction), `PNSBounds` |
| Futures | `ScenarioSimulator`, `PolicyLearner` | `TemporalSCM`-backed simulator, `DRPolicyLearner` |
| Agents | `NetworkEstimator` | `HajekExposure`, `ExposureRegression` |

Nuisance models (outcome regressions, propensity models) are any scikit-learn
compatible estimator, cloned per fold. Defaults are chosen per variable type
(for example, a gradient boosting classifier for a binary outcome), and the
choice is recorded on the result.

Agents get two kinds of object, kept apart on purpose:

- a **design** (`Bernoulli`, `Cluster`, `TwoStageSaturation`) that assigns
  treatment once and is then frozen, and
- a **dynamics** model that updates outcomes and states. Dynamics can never
  write to the treatment column. The simulator checks this invariant on every
  step, so treatment cannot diffuse into the control group (the bug causalsim's
  audit found).

Exposure mappings (`OwnTreatment`, `FractionTreatedNeighbours`,
`AnyTreatedNeighbour`, `Custom`) define which spillover is being estimated, and
each estimator reports the probability of each exposure condition per unit under
the design, which is the overlap diagnostic for networks.

### 3.7 Results

Every `estimate` returns a subclass of `Result`:

```python
@dataclass(frozen=True)
class Result:
    query: Query
    method: str                      # e.g. "AIPW(outcome=GradientBoostingClassifier, folds=5)"
    estimate: Any                    # float, array, Graph, trajectory frame...
    uncertainty: Uncertainty | None  # None only with a diagnostic saying why
    diagnostics: Diagnostics
    assumptions: tuple[Assumption, ...]
    provenance: Provenance           # seed, versions, data fingerprint, fit rows, runtime
```

- `Uncertainty`: `se`, `ci(level=0.95)`, `kind` (`influence-function`,
  `bootstrap`, `analytic`, `posterior`, `conformal`), optional `draws`.
- `Diagnostics`: a list of `Check(name, status, value, threshold, message)`
  with `status` in `pass`, `warn`, `fail`, `not_run`. Examples: overlap
  (extreme propensities, effective sample size per arm), covariate balance after
  weighting, nuisance model fit on held-out folds, non-Gaussianity for LiNGAM,
  convergence for NOTEARS, exposure probabilities for network estimators,
  out-of-support flags for scenarios.
- `Assumption(name, testable, status, note)`: for example
  `("no unmeasured confounding", testable=False, status="see sensitivity")`.
- `Provenance` records which rows were used to fit. Metric functions compare
  it with the rows they evaluate on and raise `LeakageError` on overlap unless
  `allow_in_sample=True`; then the metric is labelled in-sample.

Subclasses add what their estimand needs: `GraphResult` (edge confidence from
bootstrap, undirected edges), `EffectResult`, `CATEResult` (with
`predict(X)`), `CounterfactualResult` (point or bounds per unit),
`ScenarioResult` (trajectory draws, per-draw contrasts), `PolicyResult`
(assignment rule, estimated value with interval), `NetworkEffectsResult`.

All results have `summary()`, `to_frame()` and `to_dict()` (JSON-safe; this is
what MLflow logging uses later), and `result.score(truth)` returns the
evaluation metrics for that estimand (Section 9).

---

## 4. One interface: `fit` then `estimate`

```python
class CausalMethod(Protocol):
    def fit(self, data: CausalData, /, *, graph: Graph | None = None) -> Self: ...
    def estimate(self, query: Query | None = None) -> Result: ...
```

Rules:

- The constructor holds configuration only and does no work (scikit-learn
  convention; methods subclass `sklearn.base.BaseEstimator` for
  `get_params`/`set_params`/`clone`).
- `fit` learns from data: structure, nuisance models, mechanisms. Fitted state
  ends in `_` (`self.graph_`, `self.nuisance_`).
- `estimate` answers a query from the fitted state and does not refit. A query
  the fitted state cannot answer (a different outcome, an arm never seen) raises
  a clear error rather than refitting silently.
- `fit_estimate(data, query)` is a convenience for the two together.
- `query=None` means the method's natural default (`Structure()` for
  discoverers, the ATE of the data's roles for estimators).

### 4.1 Discovery

```python
res = cf.discovery.PC(alpha=0.01, ci_test="auto").fit(data).estimate()
res.estimate                   # CPDAG
res.diagnostics                # e.g. faithfulness near-violations, test counts
cf.discovery.BootstrapEnsemble(cf.discovery.GES(), n=200).fit(data).estimate()
```

Background knowledge (`tiers`, required and forbidden edges) goes to the
constructor, as in causalsim's `tiers`.

### 4.2 Effect estimation

```python
est = cf.estimation.AIPW(outcome_model=HistGradientBoostingClassifier(),
                         propensity_model=LogisticRegression(), n_folds=5)
res = est.fit(data, graph=G).estimate(cf.ATE("offer", "churned",
                                              contrast=("fee_waiver", "none")))
res.estimate, res.uncertainty.ci(), res.diagnostics["overlap"]
```

### 4.3 Heterogeneous effects and uplift

```python
train, test = data.split(test_size=0.3, random_state=1)
cate = cf.estimation.DRLearner(n_folds=5).fit(train).estimate(cf.Uplift("offer", "churned"))
scores = cate.predict(test)                     # per unit, per arm, with intervals
cf.evaluate.qini(scores, test)                  # held-out only
```

### 4.4 Counterfactuals

```python
cfe = cf.counterfactual.FittedSCM(graph=G, mechanisms="auto").fit(data)
res = cfe.estimate(cf.Counterfactual(do={"offer": "fee_waiver"},
                                     outcome="churned", units=data.index[:100]))
```

For additive-noise continuous variables the result is a point (abduction
recovers each unit's noise). For a binary or categorical outcome the result is
**bounds** (Tian–Pearl probability of necessity and sufficiency) unless the user
asserts monotonicity or a noise model, which then appears in `assumptions`.

### 4.5 Futures

```python
model = cf.futures.TemporalSCM(horizon=range(24), draws=2000, random_state=3)
# ... declare equations, parameters, levers, or fit them from history
sim = cf.futures.ScenarioSimulator(model).fit(history)
res = sim.estimate(cf.Scenario("Retention push").at(3).set("outreach", ramp_to=0.4, over=3))
res.contrast(baseline)          # per-draw differences, common random numbers
cf.futures.backtest(sim, history, origins=[12, 15, 18])   # rolling origin
```

Scenario contrasts use the same parameter draws and noise in every scenario
(common random numbers), so a difference is a causal contrast and not Monte
Carlo noise.

### 4.6 Policy optimisation (NBA/NBO)

```python
pol = cf.futures.DRPolicyLearner(cate_estimator=cf.estimation.DRLearner())
res = pol.fit(train).estimate(cf.Policy(arms=offers, budget=100_000, cost=offer_cost,
                                        capacity={"rate_bump": 5_000}))
cf.evaluate.policy_value(res, test)       # doubly robust off-policy value, held-out
```

### 4.7 Agents and networks

```python
design = cf.agents.TwoStageSaturation(clusters=communities, saturations=[0.0, 0.3, 0.7])
world = cf.simulate.NetworkSCM(network=G_social, design=design, ...)   # or real data
res = cf.agents.HajekExposure(exposure=cf.agents.FractionTreatedNeighbours(bins=3)) \
        .fit(data).estimate(cf.NetworkEffects("treated", "active"))
res.estimate   # {"direct": ..., "spillover": ..., "total": ...} each with intervals
```

### 4.8 Summary table

| Area | `fit` learns | `estimate` answers | Result |
|---|---|---|---|
| Discovery | graph | `Structure` | `GraphResult` |
| Estimation | nuisance models (cross-fitted) | `ATE`, `ATT` | `EffectResult` |
| CATE / uplift | nuisance + effect models | `CATE`, `ITE`, `Uplift` | `CATEResult` |
| Counterfactuals | mechanisms + noise | `Counterfactual` | `CounterfactualResult` |
| Futures | temporal mechanisms / parameters | `Scenario` | `ScenarioResult` |
| Policy | CATE + value model | `Policy` | `PolicyResult` |
| Agents | exposure model, design probabilities | `NetworkEffects` | `NetworkEffectsResult` |

---

## 5. Module layout

```
causal_finder/
  __init__.py            # public API re-exports, __version__
  core/
    variables.py         # VariableSpec, kinds
    data.py              # CausalData, splitting, folds, fingerprints
    graph.py             # Graph, DAG/CPDAG/ADMG/PAG views, TimeGraph, d-separation
    identify.py          # backdoor / frontdoor / IV identification
    query.py             # ATE, CATE, ITE, Uplift, Counterfactual, Scenario, Policy, NetworkEffects, Structure
    result.py            # Result, Uncertainty, Diagnostics, Check, Assumption, Provenance
    base.py              # CausalMethod, Discoverer, Estimator, ... base classes
    crossfit.py          # fold assignment, nuisance cloning, out-of-fold predictions
    random.py            # random_state handling
    exceptions.py        # NotIdentified, LeakageError, CausalWarning family
  simulate/
    mechanisms.py        # Linear, Additive, Threshold, GumbelMax, Poisson, Custom
    scm.py               # SCM: sample, do, shift, stochastic, structural edits
    temporal.py          # TemporalSCM unrolling for simulation
    network.py           # NetworkSCM, exposure functions
    generators.py        # random graphs and SCMs
    dataset.py           # SimulatedDataset, Truth
    worlds/              # synthetic banking worlds: nba_nbo.py, churn.py
  discovery/
    ci_tests.py          # Fisher-z, G-squared, mixed (conditional Gaussian / regression LRT)
    scores.py            # Gaussian BIC, BDeu, conditional-Gaussian BIC
    pc.py  ges.py  lingam.py  notears.py  granger.py  ensemble.py
  estimation/
    ate.py               # DifferenceInMeans, RegressionAdjustment, IPW, AIPW
    dml.py               # DML (PLR, IRM)
    cate.py              # S, T, X, R, DR learners
    nuisance.py          # default model choice per variable kind
  counterfactual/
    fitted_scm.py        # abduction, action, prediction
    bounds.py            # PNS bounds for discrete outcomes
    conformal.py         # conformal ITE intervals
  futures/
    temporal_scm.py  mechanism_prior.py  structural.py  scenario.py   # ported
    simulator.py         # ScenarioSimulator (fit from history or declared)
    backtest.py          # rolling-origin backtest (ported, extended)
    policy.py            # policy learning, constraints, off-policy value
  agents/
    designs.py  exposure.py  dynamics.py  simulator.py  estimators.py
  validate/
    overlap.py  balance.py  sensitivity.py  refute.py  coverage.py  calibration.py
  evaluate/
    graph_metrics.py  effect_metrics.py  uplift_metrics.py  policy_metrics.py  benchmark.py
  compat/                # optional: to/from causal-learn, DoWhy, EconML graphs and models
  viz/                   # optional: plots
benchmarks/              # benchmark configs and stored results per release
tests/                   # see Section 8
docs/
```

Import rules (checked in CI with a small test that parses imports):

- `core` imports nothing else from the package.
- `simulate`, `discovery`, `estimation`, `validate`, `evaluate` import only
  `core` (and `estimation` may use `validate.overlap`).
- `counterfactual`, `futures`, `agents` may import `core`, `simulate`,
  `estimation`, `validate`.
- `compat` and `viz` are never imported by anything else; importing them
  without their extra raises an `ImportError` naming the extra to install.

---

## 6. Dependency policy

### Core (always installed)

| Package | Why |
|---|---|
| NumPy | arrays, random generators |
| SciPy | statistical tests, optimisation (NOTEARS, GES scores), sparse networks |
| pandas | `CausalData`, results as frames |
| scikit-learn | nuisance models, `BaseEstimator`/`clone`, model selection |

Version floors are set when the package is scaffolded, targeting NumPy 2.x and
the scikit-learn releases current at that time.

### Optional extras

| Extra | Packages | Used for |
|---|---|---|
| `viz` | matplotlib, networkx | plots, graph drawing |
| `boost` | lightgbm or xgboost (one, chosen in Phase 3) | faster nuisance models on large data |
| `reference` | causal-learn, lingam, econml, dowhy, causalml | reference comparisons in tests and benchmarks only |
| `spark` | pyspark | Phase 7: distributed folds, bootstrap and benchmarks |
| `mlflow` | mlflow | Phase 7: logging results and benchmark runs |
| `dev` | pytest, pytest-xdist, hypothesis, ruff, mypy | development |

### Rules

1. A new core dependency needs a written reason in the PR and in this
   document. Default answer: no.
2. An optional extra needs a stated reason and is imported lazily inside the
   function that uses it.
3. Reference libraries are never imported by library code (only by `tests/`,
   `benchmarks/` and `compat/`).
4. Licences: code may be ported only from permissively licensed sources
   (Apache-2.0, MIT, BSD), with attribution. GPL code (for example tigramite,
   GPL-3.0) can be used as an external benchmark but never copied or
   translated; methods from it are implemented from the papers.
5. As of 2026-12-17 the reference libraries' licences on PyPI: causal-learn
   (MIT), lingam (MIT), EconML (MIT), DoWhy (MIT), CausalML (Apache-2.0).

---

## 7. What to take from causalsim

causalsim (the fork at `calvinnguyen8k/causalsim` of PyCausalSim by Brian
Curry / Vector1 Research, Apache-2.0, about 16k lines) went through two
correctness audits in December 2026 with known-answer regression tests. Its
benchmark shows the rewritten discovery methods recovering known graphs (for
example, 10, 11 and 11 of 12 equivalence classes for PC, GES and hybrid, and 12
of 12 graphs for DirectLiNGAM on non-Gaussian data). That evidence decides what
is worth porting.

### Port (keep the algorithm, adapt to the new types, keep the tests)

| Component | causalsim location | Why port | What changes |
|---|---|---|---|
| PC-stable with separating sets and Meek rules 1–4 | `discovery/` | audited, benchmarked, matches theory on named graphs | returns `CPDAG`; CI tests pluggable for mixed types |
| GES (BIC) with tiers | `discovery/` | audited, benchmarked | pluggable scores; `Graph` output |
| DirectLiNGAM with Gaussianity warning | `discovery/` | 12/12 on benchmark | add ICA-LiNGAM and VARLiNGAM; compare with `lingam` |
| Linear NOTEARS | `discovery/` | 11/12 on benchmark | convergence diagnostics on the result |
| Dor–Tarsi consistent extension, `_cpdag_from_dag` | `discovery/`, `simulator.py` | correct and needed by `Graph.consistent_extensions` | moves to `core/graph.py` |
| `TemporalSCM`, `Context`, lag parsing | `futures/temporal.py` | well designed: lagged parents, state nodes, pre-history checks | becomes the simulation and futures engine for time |
| `MechanismPrior`, `SupportReport`, `OutOfSupport` | `futures/mechanism.py` | declared extrapolation that flags out-of-support use | results carry the flags as `Diagnostics` |
| `StructuralIntervention`, `StructuralRule` | `futures/structural.py` | edge removal and rewiring as interventions, fixed in the audit | also used by `SCM` structural edits |
| `Scenario`, `ramp`, `step` | `futures/scenario.py` | readable scenario definitions | becomes the `Scenario` query |
| Rolling backtest with exact binomial calibration | `futures/backtest.py` | audited (MAPE with zeros, calibration with small n) | enforce no data after origin |
| Overlap check (`check_overlap`, effective sample size) | `_overlap.py` | small, correct, matches principle 2 | returns a `Check` |
| Cinelli–Hazlett robustness value and bounds | `validation/` | replaced a validator that never used the data | generalised beyond linear outcome models where possible |
| Qini against random targeting, `auuc_random` | `uplift/` | fixed in the audit | moved to `evaluate/uplift_metrics.py`, multi-arm |
| SHD with standard definition, `evaluate_graph` | `utils/` | fixed in the audit | extended with orientation precision/recall |
| Known-answer benchmark and audit regression tests | `benchmarks/`, `tests/test_audit_regressions.py`, `tests/test_*known_truth*.py` | they encode the bugs already found | rewritten against the new API; every audit bug keeps a test |

### Rewrite (keep the lessons, not the code)

| Component | Why rewrite |
|---|---|
| `CausalSimulator` facade (`simulator.py`) | one 1,200-line class mixes discovery, fitting, intervention, validation and plotting; replaced by the `fit`/`estimate` methods and typed queries |
| `StructuralCausalModel` (`models/`) | abduction is additive-noise only, no typed variables, noise not stored; replaced by `SCM` with mechanisms per type and stored noise, and `FittedSCM` with bounds for discrete outcomes |
| `ExperimentAnalysis` estimators (`experiment.py`) | AIPW and IPW fit nuisance models on the same rows they evaluate (no cross-fitting) with fixed linear models; binary treatment only; replaced by cross-fitted AIPW/DML with any learner and K arms |
| `UpliftModeler` (`uplift/`) | two-model, transformed outcome and X-learner without cross-fitting; binary treatment only; replaced by S/T/X/R/DR learners with cross-fitting and multi-arm uplift |
| `AgentBasedSimulator` (`agents/`) | the audit found treatment drifting into the control group and direct and spillover effects mixed; the fix is a patch on an update rule. Rewritten around a frozen design, exposure mappings, dynamics that cannot write treatment, and truth computed from potential outcomes |
| `simulate_data`, `create_example_data` (`utils/`) | replaced by `simulate.generators` and `SimulatedDataset` with full truth |
| `results.py` | replaced by the typed `Result` hierarchy |
| Adapters (`adapters/`) | replaced by `compat/` plus reference comparisons in tests |
| `CausalEffectEstimator`, `bootstrap_effect` (`utils/`) | superseded by `estimation/` and `Uncertainty` |

### Leave out

| Component | Why |
|---|---|
| Marketing attribution (`attribution.py`) and marketing worlds, MMM grading, lift tests, loops (`futures/marketing.py`, `grading.py`, `loop.py`) | outside scope (marketing mix and channel attribution). They are among the methods NOTICE lists as first published in PyCausalSim, so leaving them out also keeps the attribution surface small |
| `ai.py`, `chat.py`, `_planner.py`, `mcp_server.py` | LLM/chat layer, a non-goal for now |
| `visualization/` | rebuilt later in `viz/` for the new result types; individual plots may be ported then |
| Examples (Henry Hub, post-labour futures) | domain examples unrelated to banking; may return as docs examples later |

### Licensing mechanics for ported code

Apache-2.0 allows this, with conditions (Section 4 of the licence):

1. Ported files keep the original copyright line and Apache header, and gain a
   line such as `Modified for causal-finder, <year>: <what changed>`
   (Section 4(b) requires modified files to say so).
2. The repository's `NOTICE` reproduces the PyCausalSim NOTICE text and lists
   which `causal_finder` modules derive from it (Section 4(d)).
3. Ported files live in clearly named modules so the attribution is easy to
   audit; a test checks that each of them carries the header and is listed in
   `NOTICE` (causalsim already has a similar test).
4. Trademarks: "PyCausalSim", "Papilon", "Vector1" and "Vector1 Research" are
   used only to describe the origin of ported code, never in the package name,
   tagline or marketing.

---

## 8. Testing standard

Every method ships with all applicable layers below. A PR that adds a method
without them is not merged.

### 8.1 Layers

| Layer | What | Runs |
|---|---|---|
| Unit | shapes, types, errors, edge cases, determinism under a fixed seed | every push, under a few minutes |
| Known-truth, assumptions hold | the method recovers the truth on simulated data built to satisfy its assumptions | every push (small n), nightly (full) |
| Known-truth, assumptions broken | the documented failure mode happens and the right diagnostic fires (for example LiNGAM on Gaussian data warns; IPW under poor overlap warns; ATE under a hidden confounder is biased and the sensitivity analysis says how much confounding would explain it) | every push |
| Coverage | over R Monte Carlo replicates, the 95% interval covers the truth at a rate inside the exact binomial band (for R = 500, roughly 93% to 97%) | nightly, marked `slow` |
| Reference comparison | same data, same folds, same settings as the reference library; agreement within a stated tolerance | nightly, `reference` extra |
| Invariants (property-based) | properties that must hold for any input | every push |
| Regression | every bug ever found, including all causalsim audit findings, keeps a test | every push |

### 8.2 Tolerances

Tolerances come from the estimator's own standard error or from theory, not from
tuning until a test passes. A known-truth test asserts, for example, that
`|estimate - truth| < 4 * se` on a fixed seed and checks the same over several
seeds in the nightly run. Graph recovery tests assert exact equivalence-class
recovery only where the sample size makes it near-certain, and otherwise assert
SHD bounds.

### 8.3 Invariants (examples)

- `do(X = observed value)` returns each unit's observed outcome exactly
  (counterfactual consistency).
- An intervention on a non-ancestor of `Y` leaves `Y` unchanged for every unit.
- d-separation in the true graph matches conditional independence in large
  samples from the SCM.
- In any agent simulation, the treatment vector after step *t* equals the
  design's assignment.
- With zero spillover in the generating model, the spillover interval covers
  zero at the nominal rate.
- Scenario contrasts are exactly zero when two scenarios are identical.
- Rolling backtests never read data after the origin (checked by poisoning
  post-origin rows with NaN).
- Unit-level metrics raise `LeakageError` on fit rows.

### 8.4 Reference comparisons

| causal-finder | Reference | Agreement checked |
|---|---|---|
| `PC`, `GES` | causal-learn | same skeleton and orientations with the same test and alpha (PC); same CPDAG under the same score (GES) |
| `DirectLiNGAM`, `ICALiNGAM`, `VARLiNGAM` | lingam | same causal order and adjacency within tolerance |
| `NOTEARS` | causal-learn or gcastle (Apache-2.0) | SHD to truth comparable over seeds |
| `Granger` | statsmodels | identical F-statistics on the same lags |
| `AIPW`, `DML` | EconML (`LinearDML`, `DRLearner`), DoWhy | point estimate within one standard error when given identical folds and nuisance models |
| `S/T/X/DR` learners | CausalML, EconML | CATE predictions correlated above a stated threshold, ATE within one standard error |
| Qini, AUUC | CausalML | identical curves on identical scores |
| refuters | DoWhy | same conclusions on the same refutation |
| `FittedSCM` counterfactuals | DoWhy `gcm` | same counterfactual samples for additive noise models |

Where a reference and causal-finder disagree, the known truth decides, and the
disagreement is written up in the benchmark notes.

### 8.5 Mechanics

- pytest with markers `slow`, `reference`, `nightly`.
- CI matrix: Python 3.11 to 3.14, Linux; macOS and Windows on a smaller set.
- Coverage target for library code: 90% lines, but known-truth tests matter
  more than the number.
- All randomness seeded through `random_state`; tests never touch the global
  NumPy state.

---

## 9. Evaluation and benchmarks

`cf.evaluate` provides:

| Area | Metrics |
|---|---|
| Graph | SHD (DAG and CPDAG versions), adjacency precision/recall/F1, orientation precision/recall/F1, SID (later) |
| Effects | bias, RMSE, absolute relative error, interval coverage, interval width |
| CATE / ITE | PEHE, CATE calibration (best linear predictor test, GATES), rank correlation with true CATE |
| Uplift | Qini coefficient, AUUC, uplift at top k%, all against random targeting, multi-arm variants |
| Policy | true policy value (simulation), regret against the true optimum, doubly robust estimated value with interval |
| Scenarios | trajectory error against truth, interval coverage, backtest calibration |
| Networks | bias and coverage for direct, spillover and total effects separately |
| Cost | wall-clock runtime and peak memory |

`cf.evaluate.Benchmark(worlds, methods, metrics, seeds)` runs every method on
every world and seed, fits on one split and scores on the other, and returns a
tidy frame. Benchmark configurations live in `benchmarks/`; results are stored
per release in `benchmarks/results/` so releases can be compared, as causalsim
does.

A claim that method A is better than method B needs: the same worlds, the same
seeds (paired), at least 50 seeds or a stated reason for fewer, the difference
with a confidence interval, and the worlds where it fails. Worlds cover the
regimes that matter for banking: binary outcomes with low base rates (churn),
several treatment arms with unequal sizes (NBO), weak overlap, moderate hidden
confounding and heterogeneous effects.

---

## 10. Roadmap

Each phase ends with a PR that meets its "done" list, a benchmark entry where
applicable, and Calvin's review. Phases 4 to 6 depend on 1 to 3 but not on each
other, so their order can change.

### Phase 0: scaffolding

Repository, `pyproject.toml`, CI, licence and `NOTICE`, docs skeleton, import
rules test, contribution guide.

Done when: `pip install -e .[dev]` works on Python 3.11 to 3.14; CI runs lint,
type check and tests; the licence-header and NOTICE tests pass.

### Phase 1: core and simulation

`VariableSpec`, `CausalData`, `Graph` and views, `identify`, queries, `Result`
types, `SCM` with all mechanisms, hidden confounders, `do`/`shift`/stochastic/
structural interventions, `TemporalSCM` (ported), `NetworkSCM`,
`SimulatedDataset`/`Truth`, generators, two banking worlds, graph metrics.

Done when:
- Monte Carlo `do()` effects match analytic truth in linear Gaussian SCMs within
  4 standard errors across seeds.
- d-separation matches large-sample conditional independence on random graphs.
- Counterfactual consistency and non-ancestor invariants pass for every
  mechanism.
- Latent projection to an ADMG is correct on hand-built cases.
- `identify` finds a valid backdoor set or raises `NotIdentified` on a suite of
  textbook graphs (including M-bias and frontdoor cases).
- The NBA/NBO and churn worlds generate data with full truth and are
  documented.

### Phase 2: discovery

Port PC, GES, DirectLiNGAM, NOTEARS; add ICA-LiNGAM, VARLiNGAM, Granger, CI
tests and scores for mixed types, bootstrap edge stability and ensembles.

Done when:
- causalsim's known-answer benchmark is reproduced with no regression.
- PC and GES agree with causal-learn, and LiNGAM variants with lingam, on the
  comparison suite.
- A benchmark table (SHD, precision/recall, runtime) across sample sizes,
  graph sizes, noise types and variable-type mixes is committed.
- Failure modes (Gaussian noise for LiNGAM, hidden confounders for PC/GES,
  non-linearity for linear methods) have tests and are documented.

### Phase 3: estimation and validation

`identify`-driven adjustment, `DifferenceInMeans`, `RegressionAdjustment`,
`IPW`, `AIPW`, `DML` with cross-fitting and K arms; S/T/X/R/DR learners;
uplift; validation (overlap, balance, Cinelli–Hazlett sensitivity, E-values,
refuters, coverage harness, CATE calibration); effect and uplift metrics.

Done when:
- AIPW and DML intervals reach nominal coverage on at least three worlds where
  their assumptions hold, including a binary low-base-rate outcome.
- Poor overlap and hidden confounding worlds trigger the right diagnostics and
  sensitivity output.
- Agreement with EconML and CausalML on the comparison suite.
- Uplift metrics refuse training rows; multi-arm uplift works on the NBO world.

### Phase 4: counterfactuals

`FittedSCM` (abduction, action, prediction) with typed mechanisms, PNS bounds
for discrete outcomes, conformal ITE intervals.

Done when:
- With correctly specified mechanisms, unit counterfactuals match the stored
  truth within tolerance; with misspecified ones the error is reported, not
  hidden.
- PNS bounds contain the true value in every known-truth case and collapse to
  the point value when monotonicity holds.
- Conformal ITE intervals reach nominal coverage on held-out units.
- Agreement with DoWhy `gcm` on additive noise models.

### Phase 5: futures and policy

Port `TemporalSCM` futures features, `MechanismPrior`, structural interventions,
scenarios, backtest; add fitting temporal mechanisms from history; policy
learning with budget and capacity constraints; off-policy evaluation.

Done when:
- Scenario contrasts use common random numbers and are exactly zero for
  identical scenarios.
- On simulated temporal worlds with an intervention after the origin, forecast
  intervals reach nominal coverage of the true counterfactual trajectory.
- Rolling backtests provably use only pre-origin data.
- In the NBA world, the learned policy's regret against the true optimum is
  reported with an interval, and the doubly robust value estimate covers the
  true value at the nominal rate.

### Phase 6: agents and networks

Designs (Bernoulli, cluster, two-stage saturation), exposure mappings, dynamics
with the treatment-freeze invariant, Hájek and regression exposure estimators,
network overlap diagnostics.

Done when:
- In worlds with only direct effects, only spillover, and both, each effect is
  recovered separately with nominal coverage.
- Zero-spillover worlds give spillover intervals covering zero at the nominal
  rate.
- The treatment-freeze invariant holds in every simulation (property test).
- causalsim's agent audit findings (treatment diffusion, conflated effects,
  directed random graphs) each have a regression test.

### Phase 7: scale and operations

Execution backend for folds, bootstraps and benchmark loops (joblib by default,
Spark as an extra), MLflow logging from `Result.to_dict()`, documentation site,
first PyPI release.

Done when:
- Spark and local runs give the same results for the same seeds (within
  floating-point tolerance).
- Results and benchmark runs round-trip through MLflow.
- The public API is documented and every documented example runs in CI.

---

## 11. Open questions

These change the design, so they are for Calvin to decide. The proposal's
default is given for each.

1. **Licence.** Apache-2.0 is proposed: it matches the ported causalsim code
   and gives users a patent grant. MIT would also work with the ported files
   kept under Apache-2.0, but mixing licences is harder to explain.
2. **Churn as time-to-event.** Churn is often better modelled as time to
   churn with censoring (customers still active at the end of the window).
   The proposal treats churn as a binary outcome in Phases 1 to 3. Should
   survival outcomes (restricted mean survival time effects, survival CATE)
   be added, and in which phase?
3. **First public release.** Open-source after Phase 3 (simulation, discovery,
   estimation and validation working), or wait until Phase 7?
4. **Latent-variable discovery.** FCI (returns a PAG under hidden
   confounders) is listed as a later addition. Should it be part of Phase 2?
5. **Fast nuisance models.** Is one of LightGBM or XGBoost acceptable as an
   optional extra for large banking-scale data, and is there a preference?
6. **Time-series discovery beyond Granger and VARLiNGAM.** PCMCI is common,
   but its reference implementation (tigramite) is GPL-3.0, so it would be
   implemented from the paper. Include it, and when?
7. **Version floor.** Python 3.11+ is proposed. Do any target environments
   (for example a Databricks runtime) need an older Python?

---

## 12. Appendix: assumptions and failure modes by method family

| Family | Identifying assumptions | Known failure modes | Diagnostics in the result |
|---|---|---|---|
| PC | causal Markov, faithfulness, causal sufficiency, correct CI test | hidden confounders create spurious edges or orientations; near-faithfulness violations flip orientations; errors propagate through Meek rules | number of tests, borderline p-values, bootstrap edge stability |
| GES | as PC, plus a correctly specified score | non-Gaussian or non-linear data with a Gaussian score; local optima in finite samples | score improvements, stability |
| LiNGAM family | linear, non-Gaussian noise, acyclic, no hidden confounders | Gaussian noise makes direction unidentified; non-linearity | normality tests on residuals, independence of residuals |
| NOTEARS (linear) | linear SEM; comparable noise scales for orientation | scale dependence (standardising data changes the answer), threshold sensitivity | convergence, acyclicity residual, threshold sweep |
| Granger | no hidden common causes, correct lag order, stationarity | instantaneous effects missed, confounding by unobserved series | lag selection criteria, stationarity tests |
| Backdoor estimators (IPW, AIPW, DML) | conditional exchangeability given the adjustment set, positivity, consistency, no interference | unmeasured confounding; extreme propensities; adjusting for mediators or colliders | overlap, effective sample size, balance, sensitivity (robustness value, E-value) |
| CATE learners | as above, plus enough data per region of covariates | over-smoothing; spurious heterogeneity; poor calibration | held-out calibration (BLP, GATES), Qini on held-out data |
| Unit counterfactuals | a correctly specified SCM; for discrete outcomes an assumed noise model or monotonicity | point answers are not identified from data alone for discrete outcomes | bounds width, mechanism fit on held-out data |
| Scenarios | the temporal SCM is correct; interventions inside or declared outside support | silent extrapolation; parameter uncertainty ignored | out-of-support flags, backtest calibration |
| Policy learning | as CATE, plus correct cost and constraint model | overfitting the value; optimising on noise | held-out doubly robust value with interval, regret in simulation |
| Network estimators | the exposure mapping is correct; known design probabilities; partial interference or bounded dependence | wrong exposure mapping mixes direct and spillover effects; dense networks give few comparable units | exposure probabilities per unit, sensitivity to the exposure mapping |

---

## 13. References

- Aronow, P. M. and Samii, C. (2017). Estimating average causal effects under general interference. *Annals of Applied Statistics*.
- Athey, S. and Wager, S. (2021). Policy learning with observational data. *Econometrica*.
- Chernozhukov, V. et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal*.
- Chernozhukov, V., Demirer, M., Duflo, E. and Fernández-Val, I. Generic machine learning inference on heterogeneous treatment effects (BLP and GATES).
- Chickering, D. M. (2002). Optimal structure identification with greedy search. *JMLR*.
- Cinelli, C. and Hazlett, C. (2020). Making sense of sensitivity: extending omitted variable bias. *JRSS B*.
- Colombo, D. and Maathuis, M. (2014). Order-independent constraint-based causal structure learning. *JMLR*.
- Dudík, M., Langford, J. and Li, L. (2011). Doubly robust policy evaluation and learning. *ICML*.
- Hudgens, M. and Halloran, M. E. (2008). Toward causal inference with interference. *JASA*.
- Hyvärinen, A. et al. (2010). Estimation of a structural vector autoregression model using non-Gaussianity. *JMLR*.
- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics*.
- Künzel, S. et al. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
- Lei, L. and Candès, E. (2021). Conformal inference of counterfactuals and individual treatment effects. *JRSS B*.
- Nie, X. and Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment effects. *Biometrika*.
- Pearl, J. (2009). *Causality*, 2nd edition.
- Radcliffe, N. (2007). Using control groups to target on predicted lift (Qini).
- Shimizu, S. et al. (2011). DirectLiNGAM. *JMLR*.
- Spirtes, P., Glymour, C. and Scheines, R. (2000). *Causation, Prediction, and Search*.
- Tian, J. and Pearl, J. (2000). Probabilities of causation: bounds and identification. *Annals of Mathematics and Artificial Intelligence*.
- VanderWeele, T. and Ding, P. (2017). Sensitivity analysis in observational research: the E-value. *Annals of Internal Medicine*.
- Zheng, X. et al. (2018). DAGs with NO TEARS. *NeurIPS*.
