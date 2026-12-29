# causal-finder: architecture design

*Find causes, measure effects, simulate what's next.*

| | |
|---|---|
| Status | Accepted 2026-12-17. Decisions are recorded in [Section 12](#12-open-questions). |
| Package | `pip install causal-finder`, `import causal_finder as cf` (the name is free on PyPI as of 2026-12-17) |
| Python | 3.11 and later (3.10 reached end of life in October 2026) |
| Licence | Apache-2.0 |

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
10. [Campaign experiments: incremental effect and model effect](#10-campaign-experiments-incremental-effect-and-model-effect)
11. [Roadmap](#11-roadmap)
12. [Open questions](#12-open-questions)
13. [Appendix: assumptions and failure modes by method family](#13-appendix-assumptions-and-failure-modes-by-method-family)
14. [References](#14-references)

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
offer"), **churn as both a yes/no outcome and a time to churn** (with
customers still active at the end of the window treated as censored), and
**policy choice under
budget and capacity constraints**. A fourth comes from how campaigns are
run: **randomised holdouts crossed with the selection method** (rule versus
model), where some holdout customers end up contacted anyway. Section 10 shows
how the library separates the campaign's incremental effect from the model's
effect on targeting, and how it handles that contamination. All banking
examples use synthetic worlds only.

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
`continuous`, `binary`, `categorical`, `ordinal`, `count`, `time_to_event`.
A `time_to_event` variable is a pair of columns, a duration and an event
indicator (0 means censored), declared as
`VariableSpec("churn", "time_to_event", duration="months_to_churn", event="churned")`.
The same data can also expose a derived binary outcome ("churned within h
months") so that both views of churn are available. Types matter: they
choose conditional independence tests, scores, mechanisms and nuisance models,
and decide whether a counterfactual is point-identified.

`CausalData` wraps a `pandas.DataFrame` with roles and structure:

```python
data = cf.CausalData(
    df,
    treatment="offer",  # may be multi-valued
    outcome="churned",
    covariates=["tenure", "balance", "segment"],
    types={"offer": "categorical", "churned": "binary", "segment": "categorical"},
    unit="customer_id",  # optional
    time="month",  # optional, for panels and sequences
    network=adjacency,  # optional, sparse matrix aligned with units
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
ds = cf.simulate.worlds.churn(
    n=50_000, offers=["none", "fee_waiver", "rate_bump"], hidden_confounding=0.3, random_state=7
)
ds.data  # CausalData, observed columns only
ds.graph  # true DAG over observed and hidden variables
ds.scm  # the generating SCM
ds.truth  # Truth object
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
churn with heterogeneous response, generated as event times with censoring so
that both the yes/no and the time-to-churn views have exact truth) are fully
synthetic and documented.

### 3.5 Queries (estimands)

A query says what is being asked, independent of how it is answered.

| Query | Meaning |
|---|---|
| `Structure()` | the causal graph (default query for discoverers) |
| `ATE(t, y, contrast=(a, b))` | `E[Y(a) - Y(b)]`; `ATT`, `ATC` variants |
| `CATE(t, y, contrast, by=X)` | `E[Y(a) - Y(b) \| X]` |
| `ITE(t, y, contrast)` | per-unit effect with a predictive interval |
| `SurvivalEffect(t, y, contrast, horizon, measure)` | for time-to-event outcomes: difference in survival probability at `horizon`, or in restricted mean survival time up to `horizon`; `by=X` gives the conditional version |
| `Uplift(t, y, arms)` | CATE for every arm against control, for ranking and targeting |
| `Counterfactual(do, outcome, units, evidence)` | what would these units' outcome have been |
| `ProbabilityOfCausation(t, y, contrast, measure)` | probability of necessity and sufficiency (PNS), of necessity (PN) or of sufficiency (PS) for a binary outcome (added in Phase 4) |
| `Scenario(name, interventions over time)` | trajectory under a plan; contrasts between scenarios |
| `Policy(arms, budget, capacity)` | the best assignment rule and its value (as built: `Policy(t, y, arms, cost, budget_per_unit, max_share)`, per-unit constraints) |
| `NetworkEffects(t, y, exposure, saturation)` | direct, spillover, total, overall effects |
| `CampaignEffects(design)` | campaign effect per selection arm, model effect (interaction), ITT and CACE (Section 10) |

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
| Discovery | `Discoverer` | `PC`, `GES`, `Hybrid`, `DirectLiNGAM`, `ICALiNGAM`, `VARLiNGAM`, `NOTEARS`, `Granger`, `BootstrapEnsemble` |
| Effect estimation | `Estimator` | `DifferenceInMeans`, `RegressionAdjustment`, `IPW`, `AIPW`, `DML` (PLR, IRM), `Wald`, `TwoStageLS` (instrumental variables) |
| Experiments | `Estimator` | `CampaignEstimator` for factorial campaign designs with non-compliance (Section 10) |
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
    method: str  # e.g. "AIPW(outcome=GradientBoostingClassifier, folds=5)"
    estimate: Any  # float, array, Graph, trajectory frame...
    uncertainty: Uncertainty | None  # None only with a diagnostic saying why
    diagnostics: Diagnostics
    assumptions: tuple[Assumption, ...]
    provenance: Provenance  # seed, versions, data fingerprint, fit rows, runtime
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
res.estimate  # CPDAG
res.diagnostics  # e.g. faithfulness near-violations, test counts
cf.discovery.BootstrapEnsemble(cf.discovery.GES(), n=200).fit(data).estimate()
```

Background knowledge (`tiers`, required and forbidden edges) goes to the
constructor, as in causalsim's `tiers`.

### 4.2 Effect estimation

```python
est = cf.estimation.AIPW(
    outcome_model=HistGradientBoostingClassifier(), propensity_model=LogisticRegression(), n_folds=5
)
res = est.fit(data, graph=G).estimate(cf.ATE("offer", "churned", contrast=("fee_waiver", "none")))
res.estimate, res.uncertainty.ci(), res.diagnostics["overlap"]
```

### 4.2.1 Limited overlap: the overlap-weighted effect

*Status: proposed 2026-12-21; built 2026-12-21 (see As built below).*

**Why.** The benchmark suite's `ate-weak-overlap` task showed AIPW with a
larger error than several other methods. On 60 fresh seeds (not the
benchmark's), AIPW's RMSE is 0.095. AIPW with the true outcome and
propensity models gets 0.092 unclipped, or 0.067 with the default 1%
clipping. The estimated propensities cost nothing, and a better outcome
model only reaches 0.090. Most of the error is the `1/propensity` noise that
any estimator of the ATE pays when about 11% of customers have a propensity
below 1% or above 99%, unless it extrapolates an outcome model into regions
with no data. Harder clipping (5%) lowers the error but drops coverage to
87%. When overlap is this thin, the ATE is poorly supported by the data, and
the honest options are to say so (the `overlap` check already warns) or to
answer a question the data can support.

**Proposal.** A new population for `ATE`: `population="overlap"`, the
overlap-weighted average treatment effect (ATO; Li, Morgan and Zaslavsky,
2018):

`ATO = E[h(X) (Y(a) - Y(b))] / E[h(X)]`, with `h = e_a e_b / (e_a + e_b)`,
which for two arms is `e (1 - e)`.

It weights each customer by how comparable the two arms are around them:
customers who could have gone either way count most, and those almost sure
to get one arm count almost nothing. The weights are bounded, so no clipping
is needed.

- **Estimators.** `AIPW` gets the doubly robust form, with a score made
  orthogonal to the propensity as well as the outcome model:
  `psi = [h (mu_a - mu_b - theta) + 1{T=a} h/e_a (Y - mu_a) - 1{T=b} h/e_b (Y - mu_b)
  + dh/de (mu_a - mu_b - theta)(1{T=a} - e_a)] / E[h]`. The last term corrects
  for estimating `h` from the propensity, which plain overlap weighting
  ignores. `IPW(normalize=True)` gets the weighting-only form.
- **Multi-arm treatments.** A contrast uses the two arms' propensities,
  `h = e_a e_b / (e_a + e_b)`, the pairwise version of the generalised
  overlap weights (Li and Li, 2019).
- **What the result says.** The estimand label is "overlap-weighted effect
  (ATO)". A check reports the weighted population: covariate means under the
  overlap weights against the full sample, so the reader can see who the
  number is about. `ATE` keeps `population="all"` as the default; nothing
  changes for existing code.
- **Simulator truth.** `Truth.ate(ATE(..., population="overlap"))` uses the
  true propensity given the covariates. It is exact when the covariates
  include every parent of the treatment and no descendant (then `e(X)` is the
  treatment mechanism's own probability, computed analytically for logistic
  and Bernoulli mechanisms and by Monte Carlo over the treatment's noise
  otherwise). For any other covariate set it raises, because `e(X)` would
  need the joint distribution.
- **First evidence (prototype, 100 fresh seeds of the weak-overlap world).**
  The doubly robust ATO has RMSE 0.052 against the true sample ATO (AIPW on
  the ATE: 0.095), with 97% interval coverage. The ATO and the ATE differ by
  0.02 on average in this world.

**Tests.** Known truth: the ATO's estimate and coverage on worlds with weak
and with good overlap, with and without effect heterogeneity (with a
constant effect the ATO equals the ATE). Invariants: with a logistic
propensity model that has an intercept, overlap weights balance every
covariate's mean exactly (Li et al., 2018), so weighted standardised mean
differences are zero to rounding; the weights stay in `[0, 1/4]`. Reference:
no maintained Python library computes the ATO, so the weighting-only form is
compared with a weighted least-squares regression on the treatment with the
same weights (statsmodels), which gives the same point estimate. The R
package PSweight is the usual reference but is not run in CI.

**Benchmark.** Suite `v1` is frozen. A task `ato-weak-overlap` (the same
data, scored against the true ATO) goes into `v2`, with the methods that
estimate an ATO: causal-finder's AIPW and IPW, and EconML's and CausalML's
learners averaged with overlap weights.

**Assumes and fails when.**
- It answers a different question from the ATE. When the decision is about
  everyone (offer the fee waiver to the whole base), the ATE is the question,
  and the right response to thin overlap is the `overlap` warning and
  sensitivity analysis, not a change of estimand.
- The population it describes depends on the covariates and the propensity
  model, so it changes when they change. The weighted-population check makes
  that visible.
- Unconfoundedness is still needed: overlap weights fix the variance
  problem, not hidden confounding.

**Not proposed now.** Trimming (Crump et al., 2009) needs a threshold and
drops customers outright. A trimmed ATE can be added later with the same
machinery if the overlap-weighted effect proves hard to explain to business
readers.

**As built (2026-12-21).** As proposed, with these details:

- `Truth` cannot see an estimator's covariates, so the true ATO uses the
  propensity given the treatment's parents (`Truth.propensity`). An estimator
  targets the same number when its covariates include every parent of the
  treatment and no descendant. The propensity is exact for logistic, probit
  and categorical mechanisms, and Monte Carlo over the treatment's noise
  (10,000 draws per unit) otherwise; the superpopulation value needs the
  exact form. It raises when the treatment has hidden or lagged parents, is
  intervened on, or was set by a design (`with_assignment`).
- `IPW`'s standard error for the two-arm ATO with the logistic default adds
  the M-estimation term for the propensity coefficients. Treating the
  propensities as known is far too conservative here (mean standard error
  0.106 against an actual spread of 0.063 over 200 datasets). For more arms
  or other models the propensities are treated as known, which the
  `ipw_variance` check says.
- `IPW` with a boosting propensity is biased for the ATO (+0.03 to +0.05 in
  the weak-overlap world): overlap weights rely on the exact balance a
  logistic model gives. The README says to use `AIPW` instead.
- `sensitivity()` is not defined for the ATO and raises.
- Coverage (R = 300, superpopulation truth, all inside the binomial band):
  weak overlap AIPW 96.3% (RMSE 0.051), IPW 95.3% (0.060); four-arm NBA world
  AIPW 97.3%, IPW 94.0%.
- Benchmark suite v2 (Calvin chose "build v2 now", 2026-12-21): every v1
  task unchanged (all 1,000 v1 files byte-identical) plus `ato-weak-overlap`,
  which reuses the `ate-weak-overlap` data and scores against the sample ATO
  (closed form). Compared: cf AIPW, IPW and DML-PLR; EconML `LinearDML` as a
  constant-effect partially linear model and `LinearDRLearner` averaged with
  overlap weights; CausalML's DR and X learners averaged with overlap
  weights. For a binary treatment the partially linear model's estimand,
  `E[Var(T|X) tau] / E[Var(T|X)]`, is the ATO, so PLR is a reference that
  computes it directly.

### 4.3 Heterogeneous effects and uplift

```python
train, test = data.split(test_size=0.3, random_state=1)
cate = cf.estimation.DRLearner(n_folds=5).fit(train).estimate(cf.Uplift("offer", "churned"))
scores = cate.predict(test)  # per unit, per arm, with intervals
cf.evaluate.qini(scores, test)  # held-out only
```

### 4.4 Counterfactuals

```python
cfe = cf.counterfactual.FittedSCM(graph=G, mechanisms="auto").fit(data)
res = cfe.estimate(cf.Counterfactual(do={"offer": "fee_waiver"}, outcome="churned", units=data.index[:100]))
```

For additive-noise continuous variables the result is a point (abduction
recovers each unit's noise). For a binary or categorical outcome the result is
**bounds** (Tian–Pearl probability of necessity and sufficiency) unless the user
asserts monotonicity or a noise model, which then appears in `assumptions`.

As built in Phase 4: `FittedSCM(discrete="bounds")` (the default) gives each
unit Fréchet bounds on its counterfactual probability, valid under any noise
model; `discrete="noise-model"` asserts threshold (binary) and Gumbel-max
(categorical) noise and gives probabilities. Population-level Tian–Pearl
bounds on PNS, PN and PS are `PNSBounds` (query `ProbabilityOfCausation`), with
`monotone=True` for the identified point. `ConformalITE` gives individual
effect intervals. See docs/counterfactuals.md.

### 4.5 Futures

```python
model = cf.futures.TemporalSCM(horizon=range(24), draws=2000, random_state=3)
# ... declare equations, parameters, levers, or fit them from history
sim = cf.futures.ScenarioSimulator(model).fit(history)
res = sim.estimate(cf.Scenario("Retention push").at(3).set("outreach", ramp_to=0.4, over=3))
res.contrast(baseline)  # per-draw differences, common random numbers
cf.futures.backtest(sim, history, origins=[12, 15, 18])  # rolling origin
```

Scenario contrasts use the same parameter draws and noise in every scenario
(common random numbers), so a difference is a causal contrast and not Monte
Carlo noise.

As built in Phase 5 (part 1): the declared engine is `cf.futures.TemporalSCM`
(`run(scenario)`), the fitted one `cf.futures.ScenarioSimulator(time_graph)`
(`fit(panel).estimate(scenario)`), both returning `ScenarioResult` with
`contrast`; ramps are `cf.Ramp` values in a `Scenario` plan
(`Scenario(...).at(3, outreach=cf.Ramp(0.4, over=3))`); the rolling backtest
is `cf.futures.rolling_origin(simulator, data, origins)`. See docs/futures.md.

### 4.6 Policy optimisation (NBA/NBO)

```python
pol = cf.futures.DRPolicyLearner(cate_estimator=cf.estimation.DRLearner())
res = pol.fit(train).estimate(cf.Policy(arms=offers, budget=100_000, cost=offer_cost, capacity={"rate_bump": 5_000}))
cf.evaluate.policy_value(res, test)  # doubly robust off-policy value, held-out
```

As built in Phase 5 (part 2): constraints are per unit so a rule carries
across populations: `cf.Policy("offer", "margin", cost=..., budget_per_unit=6.0,
max_share={"personal_loan": 0.1})`. `cf.futures.DRPolicyLearner(cate_estimator)`
solves the constraints exactly on the fitting rows (linear programme) and
keeps the dual prices as a rule; `cf.futures.PolicyTree` is an exhaustive
depth-1/2 tree on doubly robust scores (budget only). The off-policy value is
`cf.futures.evaluate_policies(test, {...})` (it needs cross-fitted nuisance
models, which `evaluate` may not import); `cf.evaluate.policy_value` stays the
true value from potential outcomes. See docs/policy.md.

### 4.7 Agents and networks

```python
design = cf.agents.TwoStageSaturation(clusters=communities, saturations=[0.0, 0.3, 0.7])
world = cf.simulate.NetworkSCM(network=G_social, design=design, ...)   # or real data
res = cf.agents.HajekExposure(exposure=cf.agents.FractionTreatedNeighbours(bins=3)) \
        .fit(data).estimate(cf.NetworkEffects("treated", "active"))
res.estimate   # {"direct": ..., "spillover": ..., "total": ...} each with intervals
```

As built in Phase 6 (part 1): designs live in `cf.agents` and are passed to
the estimators (`cf.agents.HajekExposure(design, exposure=...)`,
`cf.agents.ExposureRegression(design)`); a world's data under a design's draw
comes from `SimulatedDataset.with_assignment`, with `cf.simulate.NetworkSCM`
as the world. Effects are those of `cf.NetworkEffects(t, y, saturation,
baseline)` (Bernoulli allocations), reached from any design by reweighting
exposures. Standard errors: dependency-graph variance for unit designs,
leave-one-cluster-out jackknife for cluster designs (the dependency-graph
version was about 10% too narrow with 25 clusters). Network generators are
in `cf.simulate.networks`. See docs/agents.md.

As built in Phase 6 (part 2): `cf.agents.NetworkDynamics(adjacency, update,
init, steps)` runs agent rules over time. The treatment is a read-only input
fixed before step 0; a rule that returns it raises `TreatmentWriteError`
(property-tested). Noise is keyed by seed, step and state name, so
assignments of one population share it. True effects come from
`network_effects`, which flips each agent's own treatment and reruns the
dynamics, so it needs no exposure mapping. `contagion_world` shows the main
failure mode: with contagion, 1-hop estimators underestimate spillover.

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
| Campaign experiments | design checks, group means, first stages | `CampaignEffects` | `CampaignResult` |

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
    worlds/              # synthetic banking worlds: nba_nbo.py, churn.py, campaign_2x2.py
  discovery/
    ci_tests.py          # Fisher-z, G-squared, mixed (conditional Gaussian / regression LRT)
    scores.py            # Gaussian BIC, BDeu, conditional-Gaussian BIC
    pc.py  ges.py (GES, GES/PC hybrid)  lingam.py  notears.py  granger.py (lags, Granger)  ensemble.py
  estimation/
    ate.py               # DifferenceInMeans, RegressionAdjustment, IPW, AIPW
    dml.py               # DML (PLR, IRM)
    iv.py                # Wald, two-stage least squares, Anderson-Rubin intervals
    survival.py          # Kaplan-Meier, discrete-time hazards, IPCW and augmented survival effects (Phase 3b)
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
  experiments/
    designs.py           # FactorialCampaign and other experiment designs
    campaign.py          # CampaignEstimator: ITT, CACE, interaction, contamination checks
  agents/
    designs.py  exposure.py  dynamics.py  simulator.py  estimators.py
  validate/
    overlap.py  balance.py  sensitivity.py  refute.py  coverage.py
    # CATE calibration (BLP, GATES) lives in estimation/calibration.py: it fits cross-fitted nuisance
    # models, and validate may not import estimation (Section 5)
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
- `counterfactual`, `futures`, `agents`, `experiments` may import `core`, `simulate`,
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
| `reference` | causal-learn, lingam, econml, dowhy, doubleml, causalml | reference comparisons in tests and benchmarks only |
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
| `TemporalSCM`, `Context`, lag parsing | `futures/temporal.py` | well designed: lagged parents, state nodes, pre-history checks | becomes the futures engine (Phase 5). Phase 1 has its own unit-level temporal simulator, because exact counterfactual truth needs each unit's noise, which this engine (built around parameter draws) does not keep |
| `MechanismPrior`, `SupportReport`, `OutOfSupport` | `futures/mechanism.py` | declared extrapolation that flags out-of-support use | results carry the flags as `Diagnostics` |
| `StructuralIntervention`, `StructuralRule` | `futures/structural.py` | edge removal and rewiring as interventions, fixed in the audit | also used by `SCM` structural edits |
| `Scenario`, `ramp`, `step` | `futures/scenario.py` | readable scenario definitions | becomes the `Scenario` query |
| Rolling backtest with exact binomial calibration | `futures/backtest.py` | audited (MAPE with zeros, calibration with small n) | enforce no data after origin |
| Overlap check (`check_overlap`, effective sample size) | `_overlap.py` | small, correct, matches principle 2 | returns a `Check` (Phase 3: written fresh in `validate/overlap.py` rather than ported, because it also needs the ATT/ATC populations and several arms; the 10% effective-sample-size threshold was raised to 25% after checking it against worlds with known overlap) |
| Cinelli–Hazlett robustness value and bounds | `validation/` | replaced a validator that never used the data | generalised beyond linear outcome models where possible (Phase 3: written fresh in `validate/sensitivity.py` rather than ported, because causalsim's version is tied to its simulator class; the formulas are the published ones. The generalisation is the Riesz-representer bound of Chernozhukov et al. (2022), exposed as `AIPW.sensitivity` and `DML.sensitivity`) |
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
| `NOTEARS` | causal-learn or gcastle (Apache-2.0) | SHD to truth comparable over seeds (not run in Phase 2: causal-learn has no NOTEARS and gcastle needs PyTorch; see docs/discovery.md) |
| `Granger` | statsmodels | identical F-statistics on the same lags |
| `AIPW`, `DML` | DoubleML (`DoubleMLIRM`, `DoubleMLPLR`), EconML (`LinearDML`, `DRLearner`), DoWhy | identical estimate and standard error to DoubleML, and identical estimate to EconML's `LinearDML`, given identical folds and nuisance models; within one standard error of `DRLearner`, which fits one outcome model instead of one per arm |
| `IPW`, `RegressionAdjustment` | DoWhy, statsmodels | identical estimates (DoWhy propensity weighting; OLS with treatment interactions, Lin 2013) |
| `S/T/X/R/DR` learners | CausalML, EconML | CATE predictions correlated above a stated threshold, ATE within one standard error (Phase 3: S and T identical to CausalML with linear models; X and R correlated above 0.999; DR above 0.99 with CausalML given the same propensities and with EconML's `DRLearner`, whose linear coefficient lies within one standard error; see docs/uplift.md) |
| Qini, AUUC | CausalML | identical curves on identical scores (checked in Phase 3; CausalML is installed in CI without its version pins) |
| refuters | DoWhy | same conclusions on the same refutation (checked in Phase 3 for placebo treatment, random common cause and data subset) |
| `linear_sensitivity` | PySensemakr | identical robustness values, benchmark bounds, adjusted estimates and standard errors (checked in Phase 3) |
| `AIPW.sensitivity`, `DML.sensitivity` | DoubleML `sensitivity_analysis`, `sensitivity_benchmark` | identical bounds, robustness value and benchmark strengths given the same folds (checked in Phase 3; the bounds' standard errors are exchanged in DoubleML 0.11, see docs/sensitivity.md) |
| `e_value` | DoWhy `EValueSensitivityAnalyzer` | identical E-values for risk ratios, odds ratios and standardised differences (checked in Phase 3) |
| `kaplan_meier`, `KaplanMeierEffect` | lifelines `KaplanMeierFitter`, `restricted_mean_survival_time` | identical curves (with ties, censoring and weights), log(−log) intervals and restricted means (checked in Phase 3b) |
| `FittedSCM` counterfactuals | DoWhy `gcm` | same counterfactual samples for additive noise models (checked in Phase 4: identical to 1e-9 with linear and boosted mechanisms fitted on all rows; see docs/counterfactuals.md) |
| `TwoStageLS`, `Wald`, `CampaignEstimator` (CACE) | linearmodels `IV2SLS`, DoWhy IV estimator | identical point estimates and robust standard errors on identical data (checked in Phase 3: estimates and HC0, HC1 and clustered errors equal linearmodels to 1e-8, the robust first-stage F equals its partial F, and `Wald` equals DoWhy; see docs/experiments.md) |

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

### 9.1 Public benchmark suite (Phase 8)

*Status: accepted 2026-12-20 (PR 27); built in Phase 8, part 3.*

**Goal.** A fixed, versioned set of named tasks with frozen seeds that anyone
can rerun and cite: causal-finder and EconML, CausalML and DoWhy (the
`reference` extra) on identical data, scored against known truth. It lives in
`benchmarks/suite/`, not in the package: library code never imports it.

**Tasks, version 1** (names are stable; a change to a task's data or scoring
makes a new version, `v2`, and `v1` stays reproducible):

| Task | World | Estimand | Scored on | Compared |
|---|---|---|---|---|
| `ate-churn-confounded` | `churn` (observational, one offer versus none) | ATE on the churn rate | bias, RMSE, 95% coverage, width | cf AIPW and DML; EconML `LinearDML`, `DRLearner`; CausalML meta-learner ATE; DoWhy backdoor (regression, weighting) |
| `ate-weak-overlap` | generator with propensities near 0 and 1 | ATE | as above, plus failures | as above |
| `ate-hidden-confounder` | `churn(hidden_confounding=...)` | ATE | bias (every method should be biased); whether cf's sensitivity bounds contain the truth | as above |
| `cate-nbo-multiarm` | `nba_nbo` (observational, four arms) | CATE of each offer versus none | PEHE and policy value on held-out rows | cf DR and X learners; EconML `DRLearner`; CausalML X and DR learners |
| `uplift-random-campaign` | `nba_nbo(randomized=True)` | uplift ranking | Qini, AUUC, uplift at top 10% and 30% on held-out rows, against the true uplift | cf T, X, DR learners; CausalML uplift tree and forest, meta-learners; EconML |
| `campaign-2x2-contaminated` | `campaign_2x2` (10% random, 15% targeted contamination) | ITT, CACE, model effect | bias, coverage | cf `CampaignEstimator`; DoWhy instrumental variable for the CACE |
| `discovery-linear-gaussian` | random linear-Gaussian SCM, 10 nodes | CPDAG | SHD, adjacency and orientation F1, runtime | cf PC, GES; causal-learn PC, GES |
| `discovery-linear-nongaussian` | random linear non-Gaussian SCM, 10 nodes | DAG | as above | cf DirectLiNGAM, NOTEARS; lingam DirectLiNGAM |

**Protocol** (Section 9's rules, made concrete):
- 50 seeds per task, frozen (`1000` to `1049`); data drawn once per seed and
  shared by every method.
- CATE and uplift are fitted on 70% of the rows and scored on the other 30%;
  never on training rows.
- Two configurations per method: the library's defaults, and a shared one
  (the same scikit-learn gradient boosting with fixed, stated
  hyperparameters for every nuisance model, where the library allows it).
  Nothing is tuned on the benchmark seeds.
- Every comparison is paired by seed, reported as the mean difference with a
  95% interval. Without that, the leaderboard says "no detectable
  difference", never "better".
- Failures (exceptions, NaN, no interval) are counted and shown, not
  dropped. Runtime is wall-clock with one thread, on stated hardware.
- Results are written per suite version and causal-finder version, with
  every library's version: `benchmarks/results/suite/v1/<cf-version>.json`
  and a generated `LEADERBOARD.md`.

**Dataset snapshots.** `python benchmarks/suite/build.py --version v1`
writes each task's data and truth per seed as CSV.gz (no new dependency)
with a `manifest.json` of SHA-256 checksums, generator parameters and the
causal-finder version that made them, plus a dataset card (tasks, how to
score, licence, citation). The checksums are committed; the data are not
(too large for git). A fast test regenerates two seeds per task and checks
them against the manifest, so a change to a simulator that alters a task is
caught and forces a new task version. Publishing the archive on Zenodo (a
DOI, which makes it citable) and, optionally, mirroring it on Hugging Face
is Calvin's step from his accounts; this session cannot reach either.

**Running.** `python benchmarks/suite/run.py --tasks all --libraries cf,econml,causalml,dowhy`.
Adapters in `benchmarks/suite/adapters/` map each task to each library's
API and return the same record (estimate, interval, CATE predictions,
graph). Reference library versions are pinned in
`benchmarks/suite/requirements.txt` (CausalML currently needs scikit-learn
below 1.10). CI runs a smoke version (2 seeds, every task and library) when
`benchmarks/suite/` changes; full runs are local and their results are
committed.

**Assumes and fails when.**
- **Home advantage.** The worlds are causal-finder's own simulators, which
  its methods were tested on. Mitigations: tasks and scoring are frozen in
  this note before any method is run on them; the generator code is public;
  and a later version can add an outside semi-synthetic dataset (for example
  IHDP or ACIC) once its licence is checked.
- Defaults differ in what they estimate (for example a CATE learner's ATE
  versus a dedicated ATE estimator); each adapter states which estimand and
  method it runs, and the leaderboard shows it.
- Fifty seeds detect large differences only; the paired intervals say how
  large.

As built (Phase 8, part 3): as above, with these details. The code is a
small package, `benchmarks/suite/cfbench/` (tasks, adapters, scoring,
runner, leaderboard, snapshot), with `run.py` and `build.py` beside it. In
the campaign task, contamination is targeted in both arms
(`contamination_by="baseline"`: 10% of rule and 15% of model holdouts, mostly
customers likely to convert), not random in one arm. The uplift task keeps
two of the four randomised arms (credit card versus none). CATE policy regret
uses the policy "the arm with the highest estimated effect, or none if no
effect is positive". The uplift score `qini_true` is the area between the
cumulative true-uplift curve and random targeting, divided by the oracle's
area (1 is a perfect ranking, 0 is random). DML is run as the partially
linear model, because DML's default (the interactive model) is AIPW. EconML
runs `LinearDML` and `LinearDRLearner` for the ATE, `LinearDRLearner` for the
CATE and `CausalForestDML` for uplift; CausalML runs `BaseXRegressor` and
`BaseDRRegressor` for all three, plus `UpliftRandomForestClassifier`; DoWhy
runs backdoor regression and weighting, and regression plus
`iv.instrumental_variable` for the campaign. In the `default` configuration,
CausalML estimates its own propensity (in-sample, clipped at 0.001), which
makes its DR learner unstable under weak overlap; the `shared`
configuration uses a cross-fitted, clipped propensity. The manifest keeps a
SHA-256 per file and a 6-significant-digit fingerprint, and the regeneration
test compares fingerprints, because numpy's vectorised `exp` and `sin` can
differ in the last bit between CPUs. First results (50 seeds, no failures)
are in `benchmarks/results/suite/v1/`; they show two places where
causal-finder is behind (AIPW under weak overlap, PC's orientations), listed
in `benchmarks/suite/README.md`.

### 9.2 Real-data track

*Status: accepted 2026-12-21 (PR 40, Open question 10's defaults); built in PR 41 (see As built at the end).*

**Why.** Every task in suite v1 and v2 runs on causal-finder's own
simulators. Only simulated data comes with an exact true graph and exact
true effects, so it stays the base for proving that a method is correct.
But simulated worlds can be easier than real data, and they share the
library's own assumptions (Section 9.1, "home advantage"). Reviewers and
users will ask how the methods do on real data. This section adds a small
set of public datasets where the right answer is known some other way:
from a randomised experiment run on the same people, from a simulated
outcome on real covariates and a real treatment assignment, or from a
reference graph built by domain experts.

The answer on real data is never as exact as on simulated data. Each task
below says what its "truth" is, how it was obtained and how it can be
wrong, and the scoring is built around that.

#### 9.2.1 Datasets

Proposed for the first version (`r1`):

| Dataset | What it is | Rows | What the "truth" is |
|---|---|---|---|
| **LaLonde / NSW** (LaLonde 1986; Dehejia and Wahba 1999) | A US job-training programme (National Supported Work) that was run as a randomised experiment. The classic test: drop the experiment's control group, use people from two national surveys (CPS, PSID) as controls instead, and see whether an observational method recovers the experiment's answer. Outcome: 1978 earnings in US dollars. | 185 treated, 260 experimental controls (Dehejia-Wahba sample); 15,992 CPS-1 and 2,490 PSID-1 survey controls | The experimental effect on the treated (about $1,794 with a standard error of about $670; Imbens and Xu 2025), and, for a second task, exactly zero (see below) |
| **IHDP** (Hill 2011) | Real covariates and treatment from a randomised trial of support for premature, low-birth-weight infants (Infant Health and Development Program), with part of the treated group removed so that treatment is no longer random, and an outcome simulated from those covariates ("response surface B"). The most-used benchmark for individual and heterogeneous effects. | 747 children (139 treated), 25 covariates, 100 simulated outcomes | Exact: both simulated potential outcomes (`mu0`, `mu1`) are known for every child |
| **Hillstrom email campaign** (Hillstrom 2008) | A retailer's randomised email test: one third of 64,000 recent customers got a men's merchandise email, one third a women's email, one third nothing. Outcomes over the next two weeks: visit, purchase, spend. The closest public analogue of a randomised NBO campaign (two offers and a holdout). | 64,000 (21,307 / 21,387 / 21,306) | Randomisation: the difference in means between arms is unbiased for the average effect, and uplift curves from observed outcomes on held-out rows are consistent estimates of a ranking's true uplift curve |
| **Sachs protein network** (Sachs et al. 2005) | Single-cell measurements of 11 proteins and lipids in human immune cells. The standard real-data test for causal discovery. | 853 cells (the CD3/CD28 condition without inhibitors), 11 variables | A reference graph from the biology literature, not an exact truth (see caveats) |

Optional, off by default (Open question 10):

| Dataset | What it is | Why optional |
|---|---|---|
| **Criteo uplift v2.1** (Diemert et al. 2018, 2021) | Randomised ad-exposure tests merged across advertisers: about 14 million users, 12 anonymised features, 85% treated; outcomes visit and conversion. | Licence is CC BY-NC-SA 4.0 (non-commercial). About 300 MB compressed. Diemert et al. report that common uplift methods only separate at around one million test rows, so it needs a large, slow run. |
| **Tübingen cause-effect pairs** (Mooij et al. 2016) | 108 real two-variable datasets (for example altitude and temperature), each with a direction known from domain knowledge. | causal-finder has no non-linear two-variable method (additive noise models), so this would mostly record a gap; most pairs are non-linear, where LiNGAM's assumptions fail. |

Considered and left for later: **Twins** (Louizos et al. 2017; real twin
pairs, both outcomes observed, confounding added by simulation),
**ACIC 2016** (Dorie et al. 2019; 77 simulated settings on real covariates;
its data ship in a GPL R package, so redistribution needs checking), the
**NSW female AFDC samples** (Calónico and Smith 2017), and the Lenta, X5 and
MegaFon uplift sets (competition data with unclear licences).

No dataset is from banking, and none can be: the project uses no
Techcombank data, and no bank has published a randomised campaign with
customer-level data. Hillstrom and Criteo are the nearest public analogues
for campaign uplift and NBO.

#### 9.2.2 Tasks

Each task keeps the suite's canonical layout (covariates, treatment `t`
coded 0 for control, outcome `y`), so the existing adapters run unchanged
where the family is the same.

| Task | Data | Estimand | Primary score | Truth and its error |
|---|---|---|---|---|
| `lalonde-att-cps`, `lalonde-att-psid` | NSW treated (Dehejia-Wahba sample) with CPS-1 or PSID-1 controls; covariates age, education, Black, Hispanic, married, no degree, 1974 and 1975 earnings and unemployment indicators | ATT on 1978 earnings | error against the experimental ATT, in dollars and in units of the benchmark's standard error | The experimental ATT has sampling error (SE about $670); the same 185 treated people are in both, so only the control side differs |
| `lalonde-zero-cps`, `lalonde-zero-psid` | The experiment's own controls (`t = 1`) against the CPS-1 or PSID-1 controls (`t = 0`) | ATT on 1978 earnings | absolute error against 0; whether the 95% interval contains 0 | 0, with no sampling error: no one in either group received the training, so a valid adjustment must find no difference. A non-zero estimate is selection bias that the method, with these covariates, did not remove; if every method misses, the covariates are not enough, which is a finding about the data rather than one method. This is the "evaluation bias" test of Heckman, Ichimura and Todd (1997) |
| `ihdp-cate` | IHDP response surface B, realisations 1 to 100 | CATE on held-out children; ATE | root PEHE on the held-out split; absolute ATE error | Exact (simulated outcomes); the covariates, the treatment assignment and its limited overlap are real |
| `hillstrom-uplift` | Men's email versus no email (the larger effect on visits: 18.3% against 10.6%), outcome `visit`; 70/30 split per seed | uplift ranking on held-out rows | Qini coefficient and AUUC from observed outcomes on held-out rows, plus uplift at the top 10% and 30% | Valid because treatment was randomised with known probability; no per-customer truth exists, so these are estimates with sampling noise, not exact scores |
| `hillstrom-nbo` | All three arms, outcome `visit`; 70/30 split per seed | best arm per customer (men's, women's or none) | policy value on held-out rows by inverse probability weighting with the known 1/3 assignment probability; regret against the best single arm for everyone | Unbiased estimate of the policy's true value, with sampling noise |
| `hillstrom-confounded` | Men's email versus none, made observational by **sampling from the experiment** (OSRCT; Gentzel, Pruthi and Jensen 2021): each customer is offered the email with probability `p = expit(z(log(1 + history)) - 0.5 z(recency))` (`z` standardises over the full data, `history` is past-year spend), and kept only if that draw matches the arm they were actually randomised to; about half of the 42,613 rows are kept | ATE on `visit` | absolute error; 95% coverage | The difference in means on the full experiment (0.077, SE about 0.003). Confounding is real-outcome but designed: it acts only through the two stated covariates, and the true propensity of every kept customer is known, so overlap and propensity diagnostics can be scored too |
| `hillstrom-hidden` | As `hillstrom-confounded`, with past spend (`history` and its banded copy `history_segment`) removed from the covariates | ATE | as above; whether causal-finder's sensitivity bounds contain the benchmark | Every backdoor method should be biased: the real-data mirror of `ate-hidden-confounder` |
| `sachs-graph` | Sachs CD3/CD28 condition, 853 cells, log-transformed | CPDAG or DAG | adjacency F1 against the reference graph; SHD and orientation F1 as secondary scores | A literature-based reference, not ground truth (see caveats) |
| `criteo-uplift` (optional) | Criteo v2.1, outcome `visit`, fixed 80/20 split; models fitted on a fixed 1,000,000-row sample of the training part | uplift ranking on the full held-out part (about 2.8 million rows) | Qini and AUUC from observed outcomes | As Hillstrom: unbiased, noisy, and only informative at this test size |

**Seeds on fixed datasets.** A real dataset gives one number per method.
To show how stable that number is, and to keep the suite's paired
comparisons, the tasks use 50 frozen seeds (1000 to 1049), each a
different draw of something that is random by design:

- LaLonde and Sachs: a random 80% subsample without replacement (with
  replacement would put copies of one person into both halves of a
  cross-fitting split). The full-data result is reported as well and is
  the headline number.
- IHDP: the first 50 of the 100 outcome realisations, so seeds stay 50 as
  in v1 and v2; the other 50 are kept back to check that the leaderboard's
  conclusions hold on outcomes no one looked at while building it.
- Hillstrom: a different 70/30 split (uplift, NBO) or a different OSRCT
  draw (confounded tasks) per seed.
- Criteo: one split only (one run is already long).

Seeds on one dataset overlap, so a plain paired t-interval across them is
too narrow. For LaLonde, Sachs and Hillstrom the leaderboard uses the
corrected resampled t-test of Nadeau and Bengio (2003) for paired
differences, which widens the interval for that overlap. IHDP realisations
share covariates but not outcomes; there the plain paired interval is used,
plus the median difference and the share of realisations each method wins,
because IHDP errors are heavy-tailed (Curth et al. 2021).

**Nothing is evaluated on training rows.** CATE, uplift and NBO methods
are fitted on the training part and scored on the held-out part, as in
v1. For IHDP the held-out part is the test file that ships with the
Shalit et al. (2017) data (about 10% of the children), so the numbers line
up with published ones.

#### 9.2.3 Caveats, task by task

- **LaLonde.** Results depend on the sample (LaLonde's original 297
  treated, the Dehejia-Wahba 185, or later subsets) and the covariates
  (Smith and Todd 2005). We use the Dehejia-Wahba sample with its standard
  covariates, fixed here. The PSID controls overlap poorly with the treated
  (most have much higher earnings), so PSID is a limited-overlap test:
  estimators that trim or weight for overlap answer a different question
  from the ATT, and the leaderboard notes it (as for ATO in v2). Imbens and
  Xu (2025) find that modern estimators agree with each other on these data
  but that agreement does not prove they recover the experiment, which is
  why the zero tasks are included. With 185 treated and an SE of about $670
  on the benchmark, only large errors can be detected; that is a property
  of the data and is stated next to the scores.
- **IHDP.** The outcome is simulated, so IHDP tests estimators on real
  covariates and a real (non-random) assignment, not on real outcomes.
  Surface B is exponential and favours methods that model the two outcomes
  separately (Curth et al. 2021); a few realisations with very large effect
  spread dominate the mean. The held-out split is small (about 75
  children), so PEHE per realisation is noisy.
- **Hillstrom.** The experiment is from 2008 and retail email, not
  banking. Effects are small (several percentage points on visits, under one
  on purchases), and the uplift
  scores are estimates, so differences between methods can be within
  noise; the corrected interval says so. Customers were last active within
  12 months, which limits who the results describe.
- **OSRCT tasks.** The confounding is designed, so it is only as hard as
  the stated selection function. It acts through observed covariates
  alone (except in `hillstrom-hidden`), and keeping about half the rows
  loses power. The benchmark is itself an estimate (SE about 0.003), the
  same for every seed, so a small constant offset across seeds is expected.
- **Sachs.** The reference graph is contested. The common 17-arc graph
  (as distributed by bnlearn) and the 20-edge `GroundTruth.csv` of the
  CC BY 4.0 Zenodo copy disagree on several edges and directions; the
  latter also has a two-way link between PKA and PIP3. Real signalling has
  feedback loops, the cells are not identical, and the data are skewed and
  non-linear, so no method is expected to score well, and published SHDs
  vary widely with preprocessing. Adjacency F1 against both references is
  the primary score, since directions are the least reliable part; SHD is
  reported against both. The build commits the exact list of edges where
  the two references differ.
- **Criteo.** Features are anonymised; the data were sub-sampled, so
  absolute rates are not the real ones; v1 of the data had a leak (the merged tests
  had different treatment ratios) that v2 fixed, so only v2.1 is used.

#### 9.2.4 Licences: download, never bundle

None of these datasets is redistributed in the repository or on Zenodo.
A fetch script downloads each from its source on the user's machine and
checks its SHA-256 against a committed manifest; a mismatch stops the run.

| Dataset | Source | Licence / terms | Plan |
|---|---|---|---|
| LaLonde / NSW | Dehejia's NBER page (`users.nber.org/~rdehejia/data/`); mirror: `github.com/xuyiqing/lalonde` (MIT code, Imbens and Xu) | No licence stated; published with LaLonde's permission and widely used | Download; cite LaLonde 1986 and Dehejia and Wahba 1999 |
| IHDP | Files of Shalit, Johansson and Sontag (2017), `ihdp_npci_1-100` (train and test); mirror of the first 10: `github.com/AMLab-Amsterdam/CEVAE` | No licence stated | Download; cite Hill 2011 and Shalit et al. 2017 |
| Hillstrom | Hillstrom's MineThatData blog (2008); mirror: scikit-uplift's GitHub release (checked: 64,000 rows, MD5 matches scikit-uplift's) | Released as an open challenge; no licence stated | Download; cite Hillstrom 2008 |
| Sachs | Zenodo record 10.5281/zenodo.7681811 | CC BY 4.0, granted by G. Nolan and D. Lauffenburger | Download (it could be bundled; downloading keeps one rule for all) |
| Criteo v2.1 | Criteo AI Lab, hosted on Hugging Face (`criteo/criteo-uplift`) | CC BY-NC-SA 4.0 | Opt-in download only, with the licence printed before download; never in default or CI runs |
| Tübingen pairs | MPI Tübingen (`webdav.tuebingen.mpg.de/cause-effect/`) | No licence stated; cite Mooij et al. 2016; pairs 1 to 41 come from UCI | Opt-in download only |

What is ours to publish, under CC-BY-4.0 like v1 and v2: the task code,
the source checksums, the derived split, subsample and OSRCT indices per
seed, and the results. That set can go to Zenodo as `cfbench-r1` without
any third-party data in it.

Scores are aggregate numbers computed from the data, not copies of it, so
publishing them is not redistribution. The exception to watch is Criteo's
non-commercial term: running it inside a company may count as commercial
use, which is why it is opt-in and separate.

#### 9.2.5 How it fits the suite

- **A separate track, not v3.** The real-data tasks live in a track named
  `r1`, next to the simulated `v1` and `v2`, which stay frozen. A separate
  track because the truths are of a different kind (a benchmark estimate
  with its own error, a reference graph), the licences stop the data from
  going into the CC-BY archive, and mixing exact and approximate scores in
  one ranking would mislead. Its leaderboard opens by saying what its
  truths are.
- **Code.** `benchmarks/suite/cfbench/real/` (sources with URLs, checksums,
  licences and citations; loaders; tasks) and `benchmarks/suite/fetch.py`
  (download and verify). Downloads go to `benchmarks/suite/data/real/`,
  which is git-ignored like the v1 and v2 data. Only the standard library is
  used to download (`urllib`, `hashlib`); numeric files are read with
  pandas, and `.npz` files with `allow_pickle=False`. Library code never
  imports any of it, and no new dependency is added.
- **Running.** `python benchmarks/suite/fetch.py --track r1` then
  `python benchmarks/suite/run.py --track r1`. Optional datasets need
  `--include criteo,tuebingen`. Results go to
  `benchmarks/results/suite/r1/<cf-version>.json` and `LEADERBOARD.md`.
- **Versioning.** A change to a task's data, preprocessing, split or
  scoring makes `r2`; `r1` stays reproducible from its checksums and
  indices. A source that changes its file (a new checksum) is a new track
  version too, never a silent update.
- **CI.** Fast tests run the loaders and tasks offline on small synthetic
  files with the same layout. A smoke job (2 seeds, every r1 task and
  library) runs on GitHub's runners when the real-data code changes; it
  downloads LaLonde, IHDP, Hillstrom and Sachs (a few tens of MB) and
  caches them by checksum. Criteo is never run in CI.
- **Methods.** The same adapters as v1 and v2 by family: ATT tasks use
  each library's ATT where it has one (causal-finder's `ATT` with AIPW,
  IPW and DML; DoWhy's backdoor estimators with `target_units="att"`;
  EconML and CausalML through the average of their CATE over the treated,
  noted in the leaderboard); CATE and uplift use the v1 learners; discovery
  uses causal-finder's PC, GES, DirectLiNGAM and NOTEARS against
  causal-learn's PC and GES and lingam's DirectLiNGAM.

#### 9.2.6 Reference comparisons and published numbers

Two kinds of comparison, kept apart:

- **Libraries run on the same rows** (EconML, CausalML, DoWhy,
  causal-learn, lingam), as in v1 and v2. These are the comparisons the
  leaderboard ranks, with the paired intervals above. For the uplift
  metrics on observed outcomes, causal-finder's `qini_coefficient` and
  `auuc` are also checked against CausalML's `qini_score` and `auuc_score`
  on the Hillstrom rows (a test, not a leaderboard entry).
- **Published numbers**, as a sanity check only: the experimental and
  observational estimates in Dehejia and Wahba (1999) and Imbens and Xu
  (2025) for LaLonde; the PEHE and ATE errors in Shalit et al. (2017) for
  IHDP; the arm means in Hillstrom (2008), which our loader must reproduce
  exactly (visit rate 18.3% men's email, 15.1% women's, 10.6% none). These
  used other splits, tuning and preprocessing, so the leaderboard lists
  them beside ours, never in the ranking.

#### 9.2.7 What this track can and cannot show

- It can show whether a method's answer on real data agrees with an
  experiment or a reference, within the stated error of each. It cannot
  show that a method is better in general: each task is one dataset, and
  the rule of Section 9 stands (a "better" claim needs paired evidence
  across many worlds). A real-data result supports a claim like "recovers
  the LaLonde experimental effect within its standard error with CPS
  controls", not "beats X".
- Where no method does well (likely on Sachs and on PSID), that is a
  finding about the data and the assumptions, and it is reported as such.
- Results that disagree with the simulated tracks are the point of the
  track: they go in the README's findings, not in a footnote.

#### 9.2.8 Build plan (after this section is accepted)

1. Sources, fetch script, loaders and their offline tests; loaders checked
   against the published arm means and sample sizes.
2. Effect tasks: LaLonde (four), IHDP, Hillstrom (four), with adapters
   and scoring, and the corrected paired intervals.
3. Discovery task: Sachs, scored against both references.
4. Full run, results, leaderboard, README section, docs, and the
   `cfbench-r1` index archive for Calvin to put on Zenodo.
5. Optional tasks (Criteo, Tübingen) only if Open question 10 says so.

Done when: every r1 task runs for every library without unexplained
failures, the loaders reproduce the published sample sizes and arm means,
and the first results with their caveats are committed.

#### 9.2.9 As built (PR 41)

As above, with these details.

- **Code.** `benchmarks/suite/cfbench/real/`: `sources.py` (URLs,
  SHA-256, sizes, licences, citations; `fetch`), `data.py` (loaders that
  check published facts), `tasks.py` (the tasks), `snapshot.py` (the index
  snapshot). `benchmarks/suite/fetch.py` downloads; `run.py --track r1`
  runs; `build.py --version r1` writes the index snapshot.
- **Sources.** One URL per file, checked by SHA-256: Dehejia's NBER page
  (LaLonde), Shalit's `ihdp_npci_1-100` train and test files (IHDP), the
  scikit-uplift GitHub release (Hillstrom: the original blog file cannot be
  checked byte for byte from the build environment, so the loader checks
  the published arm sizes and visit rates instead), and Zenodo (Sachs).
  The loaders reproduce the experimental ATT ($1,794.34, SE $671.0), the
  IHDP ATT of 4.0 per realisation, and Hillstrom's 21,306 / 21,307 /
  21,387 customers with visit rates 10.6% / 18.3% / 15.1%.
- **IHDP is two tasks**, `ihdp-cate` (CATE on the files' own test split,
  75 children) and `ihdp-ate` (the sample ATE of all 747), because the
  suite scores one family per task.
- **Hillstrom covariates.** `recency`, `history`, `mens`, `womens` (past
  purchases, not the arms), `newbie`, and one-hot `zip_code` and
  `channel`. `history_segment` is left out because it is a banded copy of
  `history`, so `hillstrom-hidden` drops `history` alone. The OSRCT
  selection standardises over all 64,000 customers. The sensitivity bounds
  in `hillstrom-hidden` use `recency` as the benchmark covariate.
- **Seeds.** Seed 0 (the full data) is run for LaLonde and Sachs and
  reported in its own column; it is left out of the averages and paired
  comparisons. The corrected paired intervals use a correlation of 0.8
  between 80% subsamples, 0.3 between 70/30 splits (Nadeau and Bengio's
  `n_test / n_train`) and 0.5 between OSRCT draws.
- **NBO score.** The policy value is `mean(1{T = policy} Y) / (1/3)` on
  held-out rows. `gain` subtracts the best single arm's observed mean on
  the same rows.
- **ATT adapters.** causal-finder `AIPW` and `IPW` with
  `population="treated"`; DoWhy's weighting, matching and regression with
  `target_units="att"`; EconML's `LinearDML` and `LinearDRLearner` through
  their CATE averaged over the treated, with their interval for that
  average; CausalML's X and DR learners through their in-sample CATE
  averaged over the treated, without an interval.
- **Index snapshot.** Per task and seed, the rows of the source files
  used (and the split), the benchmark values and, for Sachs, both
  reference graphs; plus `sources.json`, a manifest and a dataset card.
  Its checksums are committed as `manifest-r1.json`, and a test checks two
  seeds per task against them when the data are present.
- **CI.** The benchmark-suite job fetches the four sources (cached by
  their checksums), checks the index snapshot and runs a 2-seed r1 smoke.
- **Runner.** Every finished task and seed is appended to
  `<results>.partial.jsonl`, and `run.py --resume` continues from it; each
  unit runs in a fresh worker process (the first full run lost its results
  when a worker ran out of memory). `--held-back` runs IHDP realisations 51
  to 100 into `LEADERBOARD-held-back.md`.
- **Heavy tails.** As 9.2.2 says for IHDP, the r1 leaderboard adds the
  median paired difference and the share of seeds the baseline wins to every
  comparison; the verdict still uses the mean and its interval.
- **Published numbers are not listed** beside ours (a change from 9.2.6):
  the published LaLonde and IHDP tables use other samples, numbers of
  realisations and splits, and their figures differ between versions of the
  papers. The loaders check the published sample facts instead.
- **First results** (commit e55036c, 6,813 runs and 1,200 held-back, none
  failed) are in `benchmarks/results/suite/r1/` and summarised in
  `benchmarks/suite/README.md`. The run found that causal-finder's IPW and
  AIPW clipped both arms' propensities for the ATT, which biases IPW by
  about $5,000 on LaLonde with CPS controls. 0.3.1 fixes it, and the
  leaderboard has been updated with a rerun on that version.
- **Not built.** Criteo stays opt-in and is not built yet: it needs
  `huggingface.co`, about 300 MB, and a run of several hours. Tübingen
  waits for a non-linear two-variable method (Open question 10).

---

## 10. Campaign experiments: incremental effect and model effect

This section covers a common banking campaign design and states what the
library can and cannot conclude from it. It is the test case for "does
causal-finder answer the business question", so it gets its own estimator,
diagnostics and known-truth simulator.

### 10.1 The design

Two factors, each with two levels:

| Group | How customers were selected (S) | Assigned to (Z) | Planned contact |
|---|---|---|---|
| B1 | random or rule | holdout | none |
| B2 | random or rule | campaign | yes |
| B3 | model | holdout | none |
| B4 | model | campaign | yes |

A third variable matters in practice: **D, whether the customer was actually
contacted**. Planned and actual contact can differ in two ways:

- **Contamination:** a holdout customer (B1 or B3) is contacted anyway, for
  example because an operational list was built from the wrong file.
- **Non-delivery:** a campaign customer (B2 or B4) is never reached (no valid
  contact details, opted out, channel failure).

The clean reading of the design rests on three assumptions:

- **A1. Randomised holdout.** Within each selection arm, holdout versus
  campaign was decided at random (with a known share), after selection.
- **A2. Comparable arms.** The two selection arms draw from the same eligible
  base over the same period. The cleanest version splits the eligible base at
  random into a rule arm and a model arm first, and lets each arm select
  within its share. If both methods instead pick from the whole base, a
  customer can be selected by both, and the overlap has to be handled
  explicitly (Section 10.7).
- **A3. Same measurement.** The same outcome, window and definitions are used
  in all four groups.

The library checks what it can (holdout balance, holdout share, timing) and
lists the rest on the result as assumptions.

### 10.2 What each comparison answers

| Comparison | Estimand | Question it answers | Causal? |
|---|---|---|---|
| B2 − B1 | campaign effect among rule-selected customers | how much did the campaign change the outcome for the customers the rule picked | yes, under A1 |
| B4 − B3 | campaign effect among model-selected customers | the same for the customers the model picked | yes, under A1 |
| (B4 − B3) − (B2 − B1) | **model effect on incrementality** (interaction) | does the model pick customers who respond more to the campaign | yes, under A1 and A2; it compares two targeting policies, not the effect of a customer trait |
| B3 − B1 | difference in baseline between selected groups | does the model pick customers who would have converted (or churned) anyway | **no**: it describes who was picked, nothing was done to cause it |
| B4 − B2 | difference between campaigned groups | mixes the baseline difference and the uplift difference | **no**, and misleading on its own |
| volume × campaign effect, per arm | total incremental outcomes delivered by each policy at its volume and cost | which selection policy delivers more incremental outcome for the budget | yes, under A1 and A2 |

The model effect is the interaction, not B4 − B2. A response or propensity model
can make B4 look excellent by picking customers who were going to act anyway
("sure things"): B4 is high, but so is B3, and the interaction is near zero.
For churn, the sign flips (a good campaign lowers churn), and the model can
even pick customers whom contact pushes towards leaving ("sleeping dogs"); the
result reports signs and their meaning explicitly.

**Evaluating the model's ranking.** If the B1/B2 arm is truly random, scoring
those customers with the model and computing Qini and AUUC there is the
cleanest held-out test of the model's uplift ranking, and the natural training
data for the next uplift model. If that arm was chosen by a rule rather than at
random, the evaluation only covers the rule's population, and the result says
so.

### 10.3 Contamination: holdouts who were contacted

With contamination, assignment Z and contact D differ. Under the usual
potential-outcomes framing (Angrist, Imbens and Rubin, 1996), customers fall
into four types:

| Type | Contacted if assigned to campaign | Contacted if assigned to holdout |
|---|---|---|
| Complier | yes | no |
| Always-taker | yes | yes (these are the contaminated holdouts) |
| Never-taker | no (these are the non-delivered) | no |
| Defier | no | yes (assumed not to exist) |

Estimands reported, per selection arm and for the interaction:

- **ITT (intention to treat):** the effect of being assigned to the campaign
  group, `E[Y | Z=1] − E[Y | Z=0]`. Valid under A1 whatever the contamination,
  because assignment was random. It measures the campaign *as executed*,
  leaks included, and is pulled towards zero by contamination and
  non-delivery.
- **CACE (complier average causal effect, also called LATE):** the effect of
  contact on compliers, `ITT_Y / ITT_D`, estimated by two-stage least squares
  with assignment as the instrument for contact. It needs A1 plus:
  - *exclusion*: assignment affects the outcome only through contact (this
    fails if, for example, the holdout flag also suppresses other
    communications);
  - *monotonicity*: no one is contacted *because* they were put in holdout;
  - *relevance*: assignment clearly changes the contact rate.
- **Not identified:** the effect of contact on always-takers, and so the
  average effect of contact over everyone. The result says so; for binary
  outcomes it can report Balke–Pearl bounds instead of a point (not yet
  implemented after Phase 3; see docs/experiments.md).

What the library does **not** do by default:

- **Per-protocol** (drop contaminated holdouts) and **as-treated** (compare by
  actual contact) analyses. Both are biased whenever contamination is not
  random, for instance if the people added by mistake were high-value
  customers. They are available only with an explicit `naive=True`, labelled
  as sensitivity analyses, next to the ITT and CACE.

For the model effect, the ITT interaction is the policy-relevant number (the
two policies as executed). The CACE interaction compares compliers in two
arms; if the arms have different contamination or non-delivery rates, their
complier populations differ, and the result warns that the CACE interaction
mixes the model's targeting with that difference.

*Change (2026-12-23): Section 10.12 adds the rollout effect, because
the ITT interaction answers for the test as run, not for a rollout, when the
arms leak at different rates.*

### 10.4 Diagnostics

Each is a `Check` on the result (Section 3.7):

| Check | What it measures | Why it matters |
|---|---|---|
| Contamination rate | `P(D=1 \| Z=0)` for B1 and B3, with intervals | the size of the problem; warns above a configurable threshold |
| Non-delivery rate | `P(D=0 \| Z=1)` for B2 and B4 | the other kind of non-compliance |
| Contamination gap | difference in contamination between B1 and B3 | biases the model effect on any scale other than ITT |
| Who was contaminated | standardised mean differences in pre-period covariates and model scores between contaminated and clean holdouts | large differences mean contamination was not random, so per-protocol and as-treated numbers would be biased |
| First-stage strength | `ITT_D` and its F statistic per arm | weak first stages make CACE unstable; Anderson–Rubin intervals are used instead |
| Holdout balance | pre-period covariates by Z within each arm | tests A1 |
| Sample ratio mismatch | observed vs planned holdout share (exact test) | a classic sign of an assignment bug |
| Timing | contacts dated before assignment or outside the outcome window | contacts that cannot be part of the campaign |
| Arm overlap | customers selected by both rule and model | needed to interpret the arm comparison under A2 |

### 10.5 Uncertainty

- Per-arm ITT: difference in means with heteroskedasticity-robust (HC2)
  standard errors, or regression adjustment on pre-period covariates with
  treatment-by-covariate interactions (Lin, 2013), which keeps the estimate
  unbiased under randomisation and usually narrows the interval.
- Interaction: the saturated regression `Y ~ S * Z` (plus centred covariates)
  with robust standard errors, so the four group means and all contrasts come
  from one fit with a joint covariance. (Phase 3: fitted as one stacked
  regression with per-arm blocks, which is the same model; each arm's HC2
  error is then exactly its Neyman variance.)
- CACE and its interaction: two-stage least squares with `Z` and `S × Z` as
  instruments for `D` and `S × D`, robust standard errors, Anderson–Rubin
  intervals when the first stage is weak.
- Binary outcomes: risk differences by default, relative lift by the delta
  method; bootstrap as an option.
- Repeated waves: standard errors clustered by wave or by customer when a
  customer appears in more than one wave.

### 10.6 Interface

```python
design = cf.experiments.FactorialCampaign(
    selection="selection_arm",  # "rule" or "model"
    assigned="group",  # holdout or campaign (Z)
    contacted="contacted",  # what actually happened (D)
    planned_holdout_share=0.1,
)
data = cf.CausalData(df, treatment="contacted", outcome="churned_90d", covariates=pre_period_cols)

res = cf.experiments.CampaignEstimator(design, estimands=("itt", "cace"), adjust="lin").fit(data).estimate()
res.table()  # campaign effect per arm, model effect, selection difference (labelled descriptive)
res.diagnostics["contamination[model]"]  # rates; also who_contaminated[arm], contamination_gap[model - rule]
cf.evaluate.qini(model_scores, data.subset(selection="rule"))  # model ranking on the random arm
```

(Phase 3: the design is passed to the estimator rather than stored on
`CausalData`, which keeps the data object free of experiment-specific roles.
Checks are named per arm, for example `contamination[rule]`. See
docs/experiments.md.)

`CampaignEffects` joins the query table (Section 3.5), and `CampaignResult`
the result types (Section 3.7). The design object generalises to more than
two selection methods and more than two campaign arms (several offers).

### 10.7 Known-truth simulator

`cf.simulate.worlds.campaign_2x2(...)` generates the whole design with every
quantity known:

| Knob | Options |
|---|---|
| base and volumes | eligible base size, volume per selection arm, holdout share, how arms are formed (random split of the base, or overlapping picks) |
| outcome | binary (churn or conversion) with a chosen base rate, or continuous |
| response types | mix of persuadables, sure things, lost causes and sleeping dogs, set through the baseline and uplift functions |
| model quality | the model score is a noisy mix of true uplift and baseline propensity, so one world can have a model that targets responders, one that targets sure things, and one no better than the rule |
| contamination | rate per holdout group and mechanism: random, by model score, by a value covariate, by baseline propensity |
| non-delivery | rate and mechanism |
| failure knobs | exclusion violation (the holdout flag has its own effect), defiers, weak first stage, sample ratio mismatch |
| heterogeneity | different effects for compliers and always-takers |

`Truth` holds each customer's `Y(0)`, `Y(1)`, compliance type, `Z` and `D`, and
gives the true ITT, CACE and contact effect per arm, the true interaction on
each scale, and the true incremental total per policy.

Known-truth tests (Phase 3):

1. **No contamination:** ITT and CACE equal the true campaign effect in each
   arm; intervals reach nominal coverage; the model effect matches truth.
2. **Random contamination:** ITT is attenuated by the expected factor; CACE
   recovers the true complier effect; per-protocol happens to be close, and the
   "who was contaminated" check shows balance.
3. **Targeted contamination** (high-value customers added to holdouts): ITT
   and CACE stay valid; per-protocol and as-treated are biased by the amount
   the simulator predicts; the imbalance check fires.
4. **Sure-things model:** B4 − B2 is large, the true interaction is about zero,
   and the library reports the interaction near zero with the B3 − B1
   difference labelled as descriptive.
5. **Contamination gap between arms:** the ITT interaction stays valid; the
   CACE interaction warning fires.
6. **Exclusion violation:** CACE is biased by the predicted amount; this is a
   documented failure mode, and the assumption is listed as untestable.
7. **Weak first stage:** Anderson–Rubin intervals keep coverage where Wald
   intervals do not.
8. **Sample ratio mismatch:** detected.

Reference comparisons: two-stage least squares against statsmodels or
linearmodels, and DoWhy's instrumental-variable estimator, on identical data.

### 10.8 Questions about a real campaign

To apply this to a real campaign, these need answers first (also in
Section 12):

- Were the rule and model arms formed by splitting the eligible base at
  random, or did each method pick from the whole base?
- Is the first arm random selection or a business rule? (Only a random arm
  gives a clean evaluation of the model's ranking.)
- Was holdout decided at random within each arm, and with what planned share?
- Is actual contact recorded per customer, with dates, including for holdout
  customers?
- Is there a record of how the contaminated holdouts came to be contacted
  (one list, one channel, one date)? It decides whether contamination looks
  random or targeted.

### 10.9 Planning a test: power, MDE and sample size (Phase 8)

*Status: accepted 2026-12-18 (PR 24); built in Phase 8, part 1.*

**The question.** Before a campaign runs: can this test detect the effects we
care about, above all the model effect? If not, how many customers, what
holdout share or how much variance reduction would it take?

**Why the model effect is the hard one.** With two arms of equal size and
variance, the model effect `(B4 − B3) − (B2 − B1)` adds the variances of two
independent arm effects, so its standard error is √2 times one arm's. Against
the campaign effect pooled over both arms (the number teams usually power
for), it is 2 times, so detecting it at the same effect size and power needs
about 4 times the customers. Two things make it worse in practice: the model
effect is usually smaller than the campaign effect itself, and holdouts are
small. Holdout share enters as `1/h + 1/(1 − h)`: 4 at 50%, 6.25 at 20%,
11.1 at 10%.

A worked example (normal approximation, two-sided α = 0.05): 20,000
customers per arm, 20% holdout, 5% conversion without contact, campaign
effect 1.0 pp (rule) and 1.5 pp (model), so a model effect of 0.5 pp.

| Quantity | SE | Power | MDE at 80% power |
|---|---|---|---|
| campaign effect, rule arm | 0.39 pp | 72% | 1.10 pp |
| campaign effect, model arm | 0.40 pp | 97% | 1.11 pp |
| **model effect** | 0.56 pp | **15%** | 1.56 pp |

Detecting the 0.5 pp model effect at 80% power needs about 195,000 customers
per arm (9.8 times). A 50% holdout raises power to 19%; covariates that explain
30% of the outcome variance raise it to 19%. With 5% and 15% contamination and
10% non-delivery, the ITT model effect shrinks to 0.27 pp and power to 8%.
The test as planned cannot answer the model question, and the tool should say
so before the money is spent.

**Interface.** A plan describes sizes and assumptions; it does not need data.
`FactorialCampaign` stays what it is (which column is which).

```python
# template: proposed interface, not built yet
plan = cf.experiments.CampaignPlan(
    arms={"rule": 20_000, "model": 20_000},   # customers per selection arm; one arm = plain A/B test
    holdout_share=0.2,                        # or {arm: share}
    outcome="binary",                         # or "continuous" (then sd= per arm)
    baseline=0.05,                            # holdout mean (rate) per arm, or {arm: value}
    effect={"rule": 0.010, "model": 0.015},   # assumed campaign effect per arm
    effect_scale="itt",                       # or "contact": effect of actual contact on compliers
    contamination={"rule": 0.05, "model": 0.15},
    non_delivery=0.10,
    r2=0.0,                                   # outcome variance explained by pre-period covariates (10.10)
    design_effect=1.0,                        # > 1 when customers repeat across waves or cluster
    reference_arm="rule",
)
pw = cf.experiments.power(plan, alpha=0.05, target_power=0.8)
pw.table()   # one row per quantity, below
cf.experiments.power_curve(plan, vary="holdout_share", values=[0.1, 0.2, 0.3, 0.5])   # what-ifs
plan = cf.experiments.CampaignPlan.from_history(history, design, arms=..., effect=...)  # inputs from data
res.mde(power=0.8)   # on a finished CampaignResult: the effect it could have detected (10.9, last point)
```

`pw.table()` rows: campaign effect per arm, campaign effect pooled over arms
(for contrast), model effect per non-reference arm; all ITT. Columns: assumed
effect, SE, power, MDE at the target power, customers per arm needed for the
target power (all arms scaled by one factor, keeping their ratio), and the MDE
on the contact scale (MDE / complier share). The result carries the plan, the
formulas' assumptions and warnings (below).

**Formulas.** For arm *a* with `n_a` customers, holdout share `h_a`, holdout
mean `μ_a0` and ITT `τ_a`:

- `Var(τ̂_a) = deff · (1 − R²_a) · ( v_a0 / (n_a h_a) + v_a1 / (n_a (1 − h_a)) )`,
  with `v = μ(1 − μ)` for a binary outcome (so the campaign group's variance
  uses `μ_a0 + τ_a`) and `v = sd²` for a continuous one.
- Model effect: `Var(τ̂_m − τ̂_r) = Var(τ̂_m) + Var(τ̂_r)` (arms are
  independent samples under A2).
- Contact scale: `τ_a = κ_a · δ_a`, with complier share
  `κ_a = 1 − non_delivery_a − contamination_a` and `δ_a` the effect of contact
  on compliers. The test of "no effect" is the same for the ITT and the CACE,
  so contamination does not change *which* test to run: it lowers power for
  both by shrinking the ITT, and the CACE's MDE is the ITT's divided by `κ_a`.
- Power: two-sided Wald test with the unpooled variance under the
  alternative, `Φ(|τ|/SE − z) + Φ(−|τ|/SE − z)`, `z = z_{1−α/2}`. This is the
  test `CampaignEstimator` runs (HC2 errors are unpooled), except that the
  estimator uses the t distribution, which matters below about 50 customers in a
  group: `small_cells` warns there. One-sided via
  `alternative=`. MDE and sample size are found by root-finding, because the
  binary variance depends on the effect.
- `method="simulate"` instead draws the four cells (with contamination and
  non-delivery) `n_sims` times, runs `CampaignEstimator`, and reports the
  rejection rate with its Monte Carlo interval. Slower; for rare outcomes,
  small cells, or CACE power with a weak first stage.

**Inputs from history.** `CampaignPlan.from_history(history, design, ...)`
takes a frame from a comparable earlier period (or the previous campaign's
holdouts) and fills `baseline`, `sd` and `r2` per arm. `r2` is the
**cross-fitted** R² of the outcome on the pre-period covariates (5 folds),
never in-sample, which overstates the gain. Contamination and non-delivery can
come from a previous `CampaignResult`.

**Achieved MDE, not observed power.** For a finished test, `res.mde()` gives
the smallest effect each row could have detected at the stated power, from
the test's own SEs. "Observed power" (power at the estimated effect) is not
offered: it is a function of the p-value and adds nothing.

**Assumes.** Randomised holdout within each arm (A1); independent customers
(or a stated `design_effect`); arms that are independent samples (A2;
overlapping picks make them dependent, ignored here); one analysis at the end;
for `effect_scale="contact"`, exclusion and monotonicity, and the planned
contact effect is the compliers' effect.

**Fails when (and says so).**
- The assumed effect and variance are wrong. They are the largest source of
  error; `from_history` and `power_curve` over the effect are the remedy.
- Rare outcomes or small cells: warns when a cell expects fewer than 30
  events (or non-events) and points to `method="simulate"`.
- Repeated looks at the data (peeking) inflate the false-positive rate; this
  plans one look. Several quantities tested together: lower `alpha` yourself.
- Contamination turns out higher than planned: the ITT shrinks further.

**Known-truth tests.**
1. Single arm, continuous outcome: equal to statsmodels `NormalIndPower`
   (checked: identical to 1e-15 on one case). Binary: equal to statsmodels
   `normal_power_het` with the unpooled SD; `power_proportions_2indep`
   (pooled SD under the null) differs slightly and the test bounds the gap.
2. Monte Carlo against `CampaignEstimator` on simulated 2 × 2 tests
   (`campaign_2x2` and the plan's own generator): the rejection rate is within
   3 Monte Carlo SEs of the predicted power at predicted powers near 0.2, 0.5
   and 0.8, and equals α under no effect; with contamination, and with
   `adjust="lin"` and a known R².
3. Round trips: power at the MDE equals the target; power at the returned
   sample size equals the target.
4. Property tests: power rises with customers, effect and R², falls with
   contamination, non-delivery and `design_effect`.

As built (Phase 8, part 1): `cf.experiments.CampaignPlan`, `power`,
`power_curve`, `simulate_plan` and `CampaignResult.mde` as above. The table's
scale column is named `size_factor`; MDE and required size stay analytic with
`method="simulate"`, which reports the simulated power next to the formula's.
`CampaignEstimator` accepts one selection arm. `CausalData` now leaves a text
column with a single value untyped (a history of holdouts only has a constant
group column). Validation numbers are in docs/experiments.md.

### 10.10 Variance reduction: CUPED and CUPAC (Phase 8)

*Status: accepted 2026-12-18 (PR 24).*

**What already exists.** CUPED (Deng et al., 2013) subtracts
`θ (X − mean X)` from the outcome, with `X` a pre-period covariate (often the
same metric before the test) and `θ` the pooled regression slope. That is
regression adjustment with one slope for both groups. `CampaignEstimator`'s
`adjust="lin"` already does the version with a slope per group (Lin, 2013),
which is never less efficient asymptotically and stays consistent when
effects vary with `X`. So the core of CUPED is in place for the ITT, and
`adjust="lin"` also adds the covariates to the CACE's two-stage least squares.
What is missing is everything around it:

| Addition | What it does |
|---|---|
| `cf.experiments.cuped(frame, outcome, covariates, groups=None)` | the textbook transform: adjusted outcome column, `θ`, variance reduction. For dashboards and to reconcile with other A/B tools' numbers. |
| `adjust="cupac"` (Li, Tang and Bauman, 2020; Guo et al., 2021) | a cross-fitted machine-learning prediction of the outcome from pre-period covariates, used as the one covariate in Lin's adjustment. For non-linear signal (balances, transaction counts) and many covariates. Learner set by `adjust_learner=` (default scikit-learn `HistGradientBoostingRegressor`, 5 folds). The learner never sees assignment or contact. |
| missing pre-period values | `missing="indicator"`: fill with the mean and add a missing flag (new customers have no pre-period). |
| `variance_reduction[arm]` check | adjusted versus unadjusted SE and the cross-fitted R² per arm, so a finished test shows what adjustment bought, and the next plan's `r2` can come from it. |
| one-arm designs | `CampaignEstimator` accepts a single selection arm (a plain A/B test); model-effect rows are then left out. |
| simulator knob | `campaign_2x2(pre_period=ρ)` adds a pre-period outcome with known correlation `ρ` to the outcome without contact, so the expected SE ratio `√(1 − ρ²)` is known. |

No new dependency. `experiments` already may import `estimation` (for
cross-fitting) and `validate`.

**Assumes.** Covariates measured before assignment; for `cupac`, out-of-fold
predictions (cross-fitting) and a learner that never uses assignment, contact
or the outcome window.

**Fails when (and says so).**
- A covariate is affected by the campaign (for example a balance measured
  after the first contact): the estimate is biased. `holdout_balance[arm]`
  warns when a "pre-period" covariate differs between holdout and campaign.
- Many covariates relative to customers: HC2 errors can under-cover; prefer
  `cupac`, which uses one covariate.
- Binary outcomes such as conversion usually have low R² from the pre-period,
  so expect small gains there; balances and transaction counts gain the most.
  No claim of a size of gain without the `variance_reduction` check.
- Winsorising heavy-tailed balances is the user's choice and changes the
  estimand to the winsorised outcome; the library does not do it silently.

**Known-truth tests.**
1. With `pre_period=ρ`: unadjusted, `cuped`, `lin` and `cupac` estimates are
   unbiased (mean over replications within 3 Monte Carlo SEs of the true ITT),
   95% intervals cover 93% to 97%, and the SE ratio is close to `√(1 − ρ²)`.
2. `cuped()` `θ` and estimate equal statsmodels OLS (ANCOVA) on the same data;
   the one-arm Lin estimate equals statsmodels OLS with interactions and HC2.
3. A post-treatment covariate gives the predicted bias and the balance check
   fires (documented failure mode).
4. Closing the loop: `CampaignPlan.from_history` on a simulated pre-period
   predicts the SE of the next simulated test within 10%.

As built (Phase 8, part 2): as above. `cupac` fits the learner on all arms'
rows together with `CausalData.folds`, and the predictions replace the
covariates in the adjustment only; the balance checks still use the
covariates as given. `cuped()` returns a `CupedResult` (adjusted column,
`theta`, in-sample variance reduction, adjusted effect with two groups).
`pre_period` is drawn after every other random number, so worlds without it
are unchanged. Validation numbers are in docs/experiments.md.

### 10.11 One readout per campaign (Phase 8, optional)

*Status: accepted 2026-12-20 (PR 27); built in Phase 8, part 4. Convenience
only: it adds no estimate and no test.*

```python
# template: proposed interface, not built yet
rep = cf.experiments.report(res, plan=plan, better="lower", title="Retention offer, wave 3")
print(rep.to_markdown())    # or rep.to_html(), or rep.sections["checks"]
```

`report(result, plan=None, better="higher", uplift=None, title=None)` takes
a `CampaignResult` and returns a `CampaignReport` with these sections:

1. **Design.** Arms, customers, holdout share against plan, contamination
   and non-delivery rates, first-stage strength.
2. **Answer.** Campaign effect per arm and the model effect (ITT, and CACE
   when estimated), with intervals, relative lift and incremental totals, in
   a sentence each. The wording follows the interval only: "the model
   effect is between -0.2 and +0.9 points; the test cannot tell it from
   zero" rather than "not significant". `better="lower"` (churn) sets which
   sign is good.
3. **Sensitivity.** `res.mde()` per row; with a `plan`, the planned against
   the achieved standard error, and the `variance_reduction` checks.
4. **Checks.** Every diagnostic, warnings first, with its message.
5. **Assumptions.** Testable and untestable, as listed on the result.
6. **Descriptive rows.** Selection difference and campaign-group difference,
   labelled as not causal.
7. **Model ranking (optional).** With `uplift=` (the output of
   `cf.evaluate.uplift_report` on the random arm), Qini and AUUC; otherwise
   a note that the ranking was not evaluated. The report formats a result
   computed outside it, so `experiments` keeps its import rules.

Markdown and plain HTML from string templates (no new dependency); every
value from the data is escaped in HTML.

**Fails when.** It cannot fix a bad design: it repeats the result's
warnings, never hides them, and never calls a descriptive row an effect.

As built (Phase 8, part 4): as above, as `cf.experiments.report`, returning
a `CampaignReport` whose `sections` are `ReportSection` objects (plain-text
blocks rendered by `to_markdown()` and `to_html()`). The power arguments are
`target_power` and `alpha`, as in `power()`. To fill the design section,
`CampaignResult` gained an `arms` table (customers per group, achieved and
planned holdout share, holdout mean, contamination, non-delivery and
first-stage F). The HTML page is standalone, with no scripts and no external
resources.

### 10.12 Impact when holdouts leak (Phase 10, flagship)

*Status: accepted 2026-12-23 (PR 46, with Open question 11's defaults); being
built in the order of 10.12.9. "As built" notes are at the end.*

**The problem.** Calvin's choice for the next phase: "reliable measurement of
incremental model-driven campaign impact under imperfect holdout compliance".
In plain words: some holdout customers were contacted anyway; what did the
campaign add, and did the model add anything on top of the rule? This section
proposes one new quantity, one verdict, and a test plan whose pass marks are
set before anything is run. It adds no new family of algorithms.

**Scope.** Two sources of evidence: simulation and public data. Real campaign
data is out of scope (Calvin, 2026-12-23). So whatever the results, the library
may not claim to be proven on a live campaign.

#### 10.12.1 What is missing today

Section 10.3 calls the ITT model effect "the policy-relevant number". That
holds for the test as it was run, not for the decision that follows it. A
leaked holdout is an accident of the test. When the campaign is rolled out
there is no holdout to leak, so the decision needs the effect of running the
campaign against contacting nobody. When holdouts leak, neither current
number is that:

| Number | What it measures | Problem for a rollout decision |
|---|---|---|
| ITT | campaign group against a partly contacted holdout group | too small, by more in the arm that leaks more, so **a leak gap alone can create or hide a model effect** |
| CACE | effect of contact on compliers only | leaves out the customers who leaked and ignores delivery; the two arms' compliers can be different kinds of customer |

A probe with today's code shows the size of it. The model here picks almost
the same customers as the rule, so it adds nothing (true difference 0.01
points). Holdouts leak at random, 15% in the rule arm and 5% in the model arm:

| Customers per arm (20% holdout) | ITT model effect, true value | Useless model declared a winner by the ITT interval |
|---|---|---|
| 20,000 | +0.29 points | 5.8% of 400 tests |
| 100,000 | +0.28 points | 13% of 200 tests |
| 500,000 | +0.28 points | about 39% (normal approximation, not simulated) |

The nominal rate is 2.5%, and a bigger test makes it worse, because the ITT
gap is real and only its reading is wrong. The error also goes the other way:
with a good model whose arm leaks 15% against 5%, the ITT is +3.3 points and
the effect of rolling out is +4.2, and at 100,000 customers per arm the ITT
interval contains the rollout value in 28% of tests.

#### 10.12.2 The proposed quantity: the rollout effect

For one arm, `rollout = E[Y(contact as delivered to the campaign group)] −
E[Y(no contact)]`, per targeted customer. The model effect on this scale is
the model arm's rollout effect minus the rule arm's. Each arm keeps all its
customers and its own delivery rate, so the comparison no longer depends on
who the compliers are.

With `p1` and `p0` the contact rates in the campaign and holdout groups, and
under the CACE's assumptions (10.3), compliers are a share `p1 − p0` and
leaked customers (always-takers) a share `p0`. The data identify the
compliers' effect. They do **not** identify the effect on leaked customers,
because nobody saw them without contact. Write that effect as `λ` times the
compliers' effect. Then

`rollout(λ) = ITT × (1 + λ × p0 / (p1 − p0))`

- `λ = 0`: leaked customers gained nothing. The rollout effect is the ITT.
- `λ = 1`: they gained as much as compliers. The rollout effect is
  `CACE × p1`.
- No leak (`p0 = 0`): the rollout effect is the ITT whatever `λ` is, so
  clean tests are unchanged.

Reported for every arm and for the model effect:

1. the estimate at `λ = 1`, labelled as an assumption;
2. an interval over a stated range of `λ`, proposed default 0 to 2, each arm
   with its own `λ`. It runs from the lowest 95% limit to the highest over the
   range, so it covers at 95% or more whenever the true values are in the range;
3. the break-even `λ` (the same in both arms) at which the model effect
   changes sign, if there is one;
4. on request, for a yes/no outcome, bounds that assume nothing about `λ`.
   Their width is the leak rate, so 5% and 15% leaks give a 20-point-wide
   answer. They are honest and usually useless.

Errors come from the joint covariance of the ITT and both contact rates
(delta method). The idea is not new: Chen, Flores and Flores-Lagunes
(2018) go from compliers to everyone with bounds, in the Job Corps trial, and
Aronow and Carnegie (2013) do it by reweighting compliers on covariates.

**A leak costs precision that more customers cannot buy back.** With an
8-point campaign effect in both arms, full delivery, and leaks of 5% and 15%,
the range 0 to 2 alone moves the model effect by about ±1.6 points. No sample
size shrinks that. The planner (10.9) should say so before a campaign runs:
`power(plan, estimand="rollout")` returns the smallest model effect the test
could ever confirm at the planned leak rates.

#### 10.12.3 Wrong or missing contact records

The ITT does not use contact records, so it is unaffected. The CACE and the
rollout effect are. If the holdout list misses contacts, `p0` looks too small
and the rollout effect is understated: with a true leak of 15% recorded as 5%
and full delivery, the correction at `λ = 1` is ×1.05 instead of ×1.18.

- `contacted` may hold missing values. They are counted as all contacted and
  as none contacted, and the interval covers both.
- `contact_errors=` states a range for the share of contacts missed and
  falsely recorded, per group; the interval runs over it as it does over `λ`.
- If holdout contacts were never recorded, the user must give a leak range.
  Without one, only the ITT is reported.

#### 10.12.4 Verdict, including "cannot say"

`res.verdict()` gives one line per arm and one for the model, by fixed rules:

| Verdict | Rule |
|---|---|
| adds / reduces | the whole interval over the `λ` range is above / below zero |
| cannot say: too few customers | the interval at `λ = 1` already includes zero |
| cannot say: depends on the leaked holdouts | the interval at `λ = 1` excludes zero, the one over the range does not; the break-even `λ` is shown |
| do not use | the sample ratio, holdout balance or timing check fails (all numbers), or the first stage is weak (CACE and rollout only) |

Numbers are still shown under "do not use", next to the reason. `better=`
says which direction is good, as in `report()`.

**What no verdict can catch.** These go on the result as assumptions:

- The business team **moved** contacted holdouts into the campaign group and
  the file shows only the final group. Randomisation is then broken and the
  ITT is wrong too. The sample ratio check sees it only when enough moved: if
  5% of holdouts moved, it fires in 58% of tests with 20,000 customers per
  arm and in all with 100,000 (400 draws each). Ask for the original
  assignment list.
- Being a holdout changed something besides this contact (exclusion fails),
  or leaked customers got a different contact, or got it late.
- Considered and left out: a formal test of the instrument's assumptions
  (Kitagawa, 2015). In a simplified version, 60 tests each with 1 and 3-point
  exclusion violations and with 5% and 20% defiers gave no rejection at all.
  A check that never fires would only reassure.

#### 10.12.5 Interface

```python
# template: proposed interface, not built yet
res = cf.experiments.CampaignEstimator(
    design,
    estimands=("itt", "cace", "rollout"),   # "rollout" is new
    leaked_response=(0.0, 2.0),             # range for λ; or {arm: (low, high)}
    contact_errors=None,                    # or {"holdout": {"missed": (0.0, 0.05)}}
).fit(data).estimate()
res.row("model effect (model - rule), rollout")   # estimate at λ = 1, interval over the range
res.verdict(better="higher")
cf.experiments.power(plan, estimand="rollout", leaked_response=(0.0, 2.0))
```

Existing rows, names and values do not change. `report()` leads with the
rollout effect when it was estimated and holdouts leaked. No new dependency.

#### 10.12.6 Evidence step 1: simulation

`campaign_2x2` gains the true rollout effect and three knobs: contact-record
errors, holdouts moved to the campaign group, and late contact. The grid:

| Worlds | Purpose |
|---|---|
| useless model (`rule_like`), sure-things model, responders model | false winners, and real ones |
| leaks of 0, 5% and 15%, equal and unequal between arms; who leaks: random, by model score, by baseline | the main problem |
| leaked customers respond 0, 1, 2 and 3 times as strongly | 3 is outside the default range on purpose |
| non-delivery, equal and unequal | complier mix |
| record errors inside and outside the stated range | 10.12.3 |
| moved holdouts, exclusion violation, defiers, late contact | cases where the method should fail or refuse |

2,000 tests per world, at 20,000 and 100,000 customers per arm. Every world is
scored for the rollout effect and, side by side, for the ITT, CACE,
per-protocol, as-treated and B4 − B2 readings.

#### 10.12.7 Evidence step 2: public data

**What exists.** The search for this section found no public dataset with the
B1 to B4 design, and no public marketing test with leaked holdouts. So real customers and outcomes are
available, but the groups and the leak have to be built by us:

| Dataset | Real | Built by us | Role |
|---|---|---|---|
| Hillstrom (64,000 customers, already in track r1) | customers, randomised e-mail, visits | rule and model arms, holdouts, leak | development; one near-zero and one clearly positive model effect |
| Criteo v2.1 (about 14 million users) | users, randomised ad assignment, visits, and **real non-delivery**: about 3.65% of assigned users saw an ad, no control user did (Rahier et al., 2020) | the same, including the holdout leak, since Criteo has none | confirmation, run once |
| Job Corps (9,240 people; R package `causalweight`, MIT) | a **real leak**: 51% of controls got training in year one, 85% of those assigned | nothing | worked example only; the right answer is unknown |

**How a leak is built without inventing outcomes.** Every customer in the
source has a real outcome under the arm they were randomised to.

1. Split the rows. Train the model on one part; use only the other part below.
   The rule and the model each pick from it.
2. Give each customer a fixed type (complier, leaked, not reached), by a rule
   that may depend on their covariates.
3. Draw a test: pick a type, pick holdout or campaign at random, then draw a
   real row of that type **whose real arm matches the contact that customer
   would get**. A leaked holdout is thus a real customer who really was
   e-mailed.

The rows act as the population, so the true rollout effect is known exactly
(a difference of row means), and tests of any size can be drawn. This differs
from `hillstrom-confounded` (9.2.2), whose benchmark is itself an estimate.

**What a probe on Hillstrom showed** (men's e-mail, rule = highest past spend,
1,000 tests each):

- The two targeting models tried hardly beat the rule: 8.0 and 8.6 points
  against 8.1, with standard errors of about 0.6. So the men's e-mail can test
  false winners, not power. The women's e-mail can test power: +7.3 points for
  past buyers of women's goods, +1.1 for the others.
- Rule against rule with 15% and 5% leaks at 100,000 per arm: the ITT declares
  a winner in 23% of tests (true difference −0.15 points). The range interval
  declared none.
- With leaks aimed at likely visitors, leaked customers responded 0.8 to 1.7
  times as strongly as compliers. The estimate at `λ = 1` then covered in only
  71% to 95% of tests, and the range in over 99%. That is why the verdict uses
  the range.
- The price: with leaks of 5% and 15%, the range interval named a winner or
  loser in at most 0.5% of tests. The true differences there were all under one
  point, so that is the honest answer.

**Independence, stated plainly.** The customers, outcomes and effects are not
ours. The arms and leaks are. This shows the method works on real customer
behaviour under leaks we designed. It does not show that real leaks look like
ours. No Hillstrom or Criteo result will be described as a real leaked campaign.

#### 10.12.8 Pass marks, fixed before the runs

Accepting this section fixes them. With 2,000 tests per world, 3 Monte Carlo
standard errors are 1.5 points at 95% and 1.0 point at 2.5%.

| # | Question | Pass mark |
|---|---|---|
| 1 | Is the interval right? | rollout interval (over the range) covers the truth in at least 93.5% of tests, in **every** world whose assumptions hold |
| 2 | Is a useless model declared a winner? | in at most 3.5% of tests, in every such world where the true rollout model effect is at most 0.02 points, at both sizes |
| 3 | Does it still find a good model? | "adds" in at least 80% of tests in the `responders` world with 5% and 15% leaks and 20,000 per arm (probe: 95%, against 99% for the ITT) |
| 4 | Is the planner right? | simulated rate of "adds" within 3 Monte Carlo standard errors of the predicted power, including the women's e-mail case |
| 5 | Is bad data refused? | "do not use" in at least 95% of tests with 5% of holdouts moved at 100,000 per arm; in at most 1% of clean tests |
| 6 | Does the arithmetic agree? | `rollout` at `λ = 1` equals `linearmodels` two-stage least squares times the delivery rate, to 1e-8 |
| 7 | Does it hold on data nobody tuned on? | marks 1 and 2 on Criteo, run once with the code frozen |

Worlds built to break the assumptions have no pass mark. Their bias and
coverage are published in the same table as the passes.

**If a mark is missed**, the miss stays in the results file. A fix is developed
on other seeds and rerun on fresh ones. Pass marks do not move after a run.
Development uses seeds 0 to 999 and reported runs start at 10,000. The probes
above used Hillstrom, so it counts as development data. Criteo has not been
opened.

#### 10.12.9 Build plan, after acceptance

1. Rollout effect, contact-record ranges and verdict in `CampaignEstimator`,
   with reference tests.
2. Simulator knobs, the step 1 grid and its results.
3. Hillstrom resampling and its results.
4. Planner support, `report()`, docs, and the README evidence. The README's
   campaign example then says which number is for the rollout decision.
5. Criteo, once, last.

One pull request each. Done when all seven marks are reported, passed or not.

#### 10.12.10 As built

**Part 1: estimator and verdict.** As above, with these details.

- `"rollout"` is in the default `estimands`. The estimate is always at
  `λ = 1`, so `leaked_response` must contain 1.
- `contact_errors` also takes `"rate"`, the holdouts' (or campaign group's)
  contact rate itself, for contacts that were never recorded. With missing or
  doubtful records the CACE row is the ITT over the corrected difference in
  contact rates, with an interval over the ranges, instead of two-stage least
  squares.
- "Do not use" for balance needs the existing check to warn (a standardised
  difference above 0.1) **and** a Bonferroni p-value below 0.001. On the
  first condition alone, small sound tests would be refused by chance.
- "Do not use" is also the verdict when the records allow that holdouts were
  contacted as often as the campaign group.
- `res.mde()` leaves rollout rows out: their interval is not a multiple of a
  standard error.

**Part 2: simulator and simulation grid** (`benchmarks/leaky_holdouts/`).

- With a yes/no outcome and no covariates, a test is fully described by how
  many customers fall in each group, contact and outcome cell. So each world is
  one simulated population of 100,000 customers per arm, and each test is a
  random draw of those counts. The interval comes from the library's own code,
  and in every world one test is also run row by row through
  `CampaignEstimator`, which must agree to 1e-9.
- The grid keeps the 100,000 customers of a world fixed, so its true effect is
  exact. Marks 3 and 5 use whole simulated campaigns with covariates instead.
- "Assumptions hold" is decided from the truth: the response the contacted
  holdouts would need for the formula to be exact must lie in the stated range,
  give or take 0.02. Chance differences between customers count towards it.
- "Useless" means a true rollout model effect of at most 0.02 points.
- New `campaign_2x2` knobs: `unrecorded`, `moved_holdouts`, `late_contact`.
- **Result: marks 2, 3 and 5 passed, mark 1 missed.** Coverage was 93.2%
  against a mark of 93.5%, in one of 554 worlds and sizes. That world has no
  leak, so its interval is the ordinary ITT interval. On 40,000 new tests from
  the same customers it covered in 95.1% (± 0.2), and the 18 worlds and sizes
  without a leak averaged 95.0% in the reported run. So the miss is chance, not
  a fault, and nothing was changed. The mark stays missed: asking for 93.5% in
  every one of 18 such worlds with 2,000 tests each fails about 1 time in 40
  for a perfect interval.

**Part 3: Hillstrom** (`run.py hillstrom`).

- Men's and women's e-mail, each against no e-mail. A third of the customers
  train a two-model logistic uplift learner; the rule (past spend) and the
  models (visits expected without an e-mail, or uplift) each pick half of the
  rest. The arms of a test may share customers, as in `campaign_2x2`.
- Instead of drawing rows one by one, each arm is reduced to its cell
  probabilities, which gives the same tests.
- How strongly the leaked customers really responded is not set by us. It came
  out between -0.2 and 2.9 times the others' response; 20 of 240 worlds and
  sizes fell outside 0 to 2 and carry no mark.
- **Result: marks 1 and 2 passed.** The interval covered in at least 94.0% of
  tests and named a useless model a winner in at most 2.9%. In the same worlds
  the ITT covered the rollout effect in as few as 14% of tests, and named a
  useless model a winner in up to 81%.

**Part 4: planner, report and docs.**

- The interval excludes zero over the whole range only if it does at its least
  favourable end, so the power is the power at that end. A leaked customer is
  assumed to have the others' base rate; this only enters through a small
  covariance term.
- `mde_floor` is the "smallest model effect the test could ever confirm" of
  10.12.2, with the reference arm's effect as planned.
- There is no pooled row, and no planning for `contact_errors`.
- **Result: mark 4 passed.** Over 24 plans (simulated campaigns and the women's
  e-mail, sized for 50%, 80% and 95% power) the share of "adds" was at most 2.3
  Monte Carlo standard errors from the prediction.
- Job Corps is a worked example in docs/experiments.md, not evidence.

**Part 5: Criteo** (`fetch.py --sources criteo`, then `run.py criteo`).

- The code was committed before the file was downloaded, after a rehearsal on
  made-up data of the same size. `--dev` is refused for this step. One run was
  made. Its criteria and code were not changed afterwards.
- Contact is the real `exposure`. A holdout who leaks is treated like an
  assigned user, so is shown an ad only as often as assigned users were. The
  rule picks a random half, because the features are anonymous. A size of
  1,000,000 per arm was added, since so few users were shown an ad.
- **Result: mark 7 passed.** The interval covered in at least 94.8% of tests
  over 90 worlds and sizes, and named a useless model a winner in at most 3.1%.
  In the same worlds the ITT named a useless model a winner in up to 86%.
- The price is also visible: at 100,000 per arm with leaks of 5% (rule) and 15%
  (model), a model that truly adds 0.9 points is confirmed in about 24% of
  tests, against 95% without a leak.

**All seven marks:** 1 missed in the simulation (by chance, as far as the
recheck can tell) and passed on Hillstrom and Criteo; 2, 3, 4, 5, 6 and 7
passed. Mark 6 is `tests/test_reference_iv.py`.

### 10.13 General A/B tests (Phase 11)

*Status: accepted 2026-12-24 (PR 51, with Open question 12's defaults); being
built in the order of 10.13.9. "As built" notes are at the end.*

**The gap.** `CampaignEstimator` answers the B1 to B4 design, one outcome at a
time. An everyday test has a control and one or more variants, several metrics,
some of them ratios, and a few things that must not get worse. This section adds
one estimator for that. It finishes Phase 1 of the follow-on roadmap, whose
other two parts, planning (10.9) and CUPED (10.10), are built. The probe numbers
below come from small throwaway simulations. They shaped the design and are not
benchmark results.

**Which one to use.** With rule and model arms, or when some customers got the
wrong treatment, stay with `CampaignEstimator`. `ABTest` measures the effect of
being **assigned** to a variant and nothing else.

#### 10.13.1 Interface

```python
# template: proposed interface, not built yet
from causal_finder.experiments import ABTest, Metric, Ratio

test = ABTest(
    group="variant", control="none",
    planned_shares={"none": 0.5, "offer_a": 0.25, "offer_b": 0.25},
    primary=[Metric("took_product")],                     # what the test is meant to improve
    guardrails=[                                          # what must not get worse by more than the margin
        Metric("complained", better="lower", margin=0.002),
        Metric("closed_account", better="lower", relative_margin=0.05),
    ],
    secondary=[Ratio("fees", "transactions")],            # for understanding, never for the verdict
    segments=["region"],                                  # known before assignment
    adjust="lin",                                         # None, "lin" or "cupac", as in 10.10
    cluster=None,                                         # a column, if branches or households were randomised
)
res = test.fit(cf.CausalData(df, covariates=pre_period_columns)).estimate()
res.table()      # per metric and variant: difference, relative lift, interval, p, adjusted p, finding
res.verdict()    # per variant: go, no go, cannot say or do not use, with the reason
res.segments     # effects by segment, labelled exploratory

cf.validate.adjust(p_values, method="holm")               # for p-values from anywhere
```

Every variant is compared with the control. `ABResult` is a `Result` like the
others, with checks and assumptions. No new dependency.

#### 10.13.2 Estimates

**Means and rates.** The difference between a variant's mean and the control's,
with HC2 errors or Lin's adjustment: the same regression `CampaignEstimator`
uses. With one variant the two must agree to 1e-12.

**Ratios.** `Ratio("fees", "transactions")` is total fees divided by total
transactions, compared between groups. Customers were randomised, not
transactions, so the error must be computed per customer. For group mean `Ȳ` of
the numerator, `X̄` of the denominator and `R = Ȳ / X̄`, customer `i` contributes
`(Yᵢ − R·Xᵢ) / X̄`, and the variance follows from those contributions (the delta
method; Deng, Knoblich and Lu, 2018). With `adjust=`, both means are adjusted
first.

A probe with no true effect shows why this matters. Treating each order as
independent declared a difference in 22% to 32% of tests, against 5% promised.
The delta method gave 4% to 5% (1,000 tests per case, 500 and 5,000 customers per
group).

**A ratio can mislead even when its error is right.** The variant may change the
denominator. In Hillstrom's test the men's e-mail raised spend per customer by
$0.77 (0.49 to 1.05), but spend per buyer by −$0.48 (−23 to +22), because the
e-mail brought in more buyers. So a ratio row always comes with the effects on
its numerator and denominator per customer, and `denominator[metric]` warns when
the denominator moved.

**Clusters.** If branches were randomised, `cluster="branch"` gives
cluster-robust errors and a t distribution. Few clusters remain a problem: in a
probe with 10, 20 and 40 clusters the intervals covered 92%, 93% and 94%, so a
check warns below 40.

#### 10.13.3 Many metrics, variants and segments

With no effect anywhere, 5 independent metrics tested at 5% give a false winner
in 23% of tests, and 10 metrics in 40%. Each group of metrics gets its own rule:

| Group | Rule | What it controls |
|---|---|---|
| primary metrics × variants | Holm at 5% | chance of any false finding |
| guardrails | one-sided 2.5%, divided by the number of variants, **not** by the number of guardrails | chance of passing a harmful variant (10.13.4) |
| secondary metrics × variants | Benjamini–Hochberg at 5% | share of false findings among those reported |
| segments | Benjamini–Hochberg at 5%, plus one test per segment column of "is the effect the same everywhere?" | the same |

`validate.adjust` offers `"holm"`, `"bh"`, `"by"` and `"bonferroni"`. The table
keeps the ordinary 95% interval and adds an adjusted one (Bonferroni) for
primary metrics. Findings use the adjusted p-value. Holm is slightly stronger
than Bonferroni, so a finding can occasionally sit next to an adjusted interval
that touches zero; the row then says so.

**More primary metrics cost power.** A real effect that a single metric would
find 80% of the time is found 66% of the time among 3 primary metrics, 59%
among 5 and 50% among 10. The docs will recommend one primary metric.

**Left out:** corrections that use the correlation between metrics (max-T). In a
probe with 3 metrics they gained nothing when the metrics were unrelated and 7
points of power at a correlation of 0.9. They can be added later.

#### 10.13.4 Guardrails

"No significant harm" does not mean "safe". A small test finds nothing harmful
because it finds nothing at all. Take account closure at 5%, a margin of 0.5
points, and a variant that truly does 0.5 points of harm (20,000 tests per row):

| Customers per group | "No significant harm" passes it | Guardrail with a margin passes it |
|---|---|---|
| 2,000 | 89% | 2.6% |
| 10,000 | 65% | 2.6% |
| 20,000 | 39% | 2.6% |

So a guardrail must state a **margin**, the largest harm you would accept, and
the variant has to show it is within it (a non-inferiority test). A guardrail
without a margin raises an error. The finding comes from the interval for the
distance to the margin:

- **holds**: the whole interval is on the safe side;
- **breached**: the whole interval is on the harmful side;
- **unclear**: anything else.

A **relative** margin ("at most 5% worse than the control") is tested as variant
mean − 1.05 × control mean, not read off the relative lift's interval. In a
probe with 5,000 customers per group and rates of 1% and 5%, reading the lift
passed a variant exactly at the margin in 3.5% to 4.8% of tests, against 2.5%
promised. The direct test passed it in 2.4% to 2.5%.

A variant passes only if **every** guardrail holds. That is why adding
guardrails needs no stricter level (Schultzberg, Ankargren and Frånberg, 2024).
Adding variants does: each is another chance to pass a harmful one. In a probe
with one harmful guardrail per variant, the undivided level let one through in
6% of tests with 3 variants and 9% with 5.

The price of more guardrails is power. If each of 5 guardrails would hold 80% of
the time for a harmless variant, all 5 hold in only 33% of tests if they are
unrelated, and 51% at a correlation of 0.5.

#### 10.13.5 Verdict

One line per variant, by fixed rules, checked from the top:

| Verdict | Rule |
|---|---|
| do not use | group sizes do not match the plan (chi-square p below 0.001), or the groups differed before the test (the rule of 10.12.10) |
| no go | a guardrail is breached, or a primary metric got worse |
| go | at least one primary metric improved, none got worse, and every guardrail holds |
| cannot say | anything else; the reason names the metric that is unclear |

A wrong "go" means a variant that improves no primary metric, or harms a
guardrail by at least its margin. Across 30 probe cases (1 to 5 variants, 1 to 3
primary metrics, 3 guardrails; 100,000 tests each) at least one wrong "go" came
up in at most 3.3% of tests.

With no guardrails declared, "go" says so in its reason.

#### 10.13.6 Assumes, and fails when

**Assumes.** Random assignment; one customer's treatment does not affect
another's; one analysis, at the planned end; metrics, margins and segments
chosen before looking.

**Fails when (and says so where it can).**
- **Customers without activity are missing.** A file of customers who transacted
  is a selected group, not the randomised one. They belong in the data with
  zeros. Missing metric values raise an error with the count per group; the
  library does not guess that they mean zero. If whole rows are absent, only the
  group-size check can notice, and only when the loss differs between groups.
- **Repeated looks** at a running test inflate false findings. Sequential tests
  are Phase 2 of the follow-on roadmap.
- **Rare or heavy-tailed metrics.** A check warns when a control mean or a
  denominator has a standard error above 10% of its value. Capping extreme
  values stays the user's choice, as in 10.10.
- **A margin set after seeing the result.** No check can catch this.

#### 10.13.7 Planning additions

- `power(plan, margin=0.002, better="lower")`: the chance that a guardrail
  holds, and the customers needed.
- `CampaignPlan.from_history(..., ratio=("fees", "transactions"))`: baseline and
  standard deviation of a ratio.
- Several primary metrics or guardrails: a documented recipe, not new code. For
  `m` primary comparisons plan at `alpha = 0.05 / m`. For `G` guardrails and an
  overall 80%, each needs `1 − 0.2 / G`, so 96% for five.

`report()` accepts an `ABResult` and starts with the verdict.

#### 10.13.8 Evidence and pass marks, fixed before the runs

A new world, `cf.simulate.worlds.ab_test`, has variants, customers with
different activity and transaction values, correlated metrics, clusters,
segments, and a true effect for every metric. As in 10.12.8, development uses
seeds 0 to 999, reported runs start at 10,000, and misses stay in the results.
Phase 10's coverage mark could fail by chance with 2,000 tests per world, so
this grid uses 10,000 (Monte Carlo error 0.2 points at 95%).

| # | Question | Pass mark |
|---|---|---|
| 1 | Are the intervals right? | 95% intervals for means, ratios and lifts, with each `adjust`, cover in 93.5% to 96.5% of tests in every world with at least 5,000 customers per group and no rare-metric warning |
| 2 | Are false findings controlled? | any false primary finding in at most 5.7% of tests; false share of secondary and segment findings at most 5.7% on average |
| 3 | Do guardrails stop harm? | a variant exactly at the margin holds in at most 3.0% of tests with one variant, for absolute and relative margins |
| 4 | Is the verdict safe? | any wrong "go" in at most 5% of tests, in every world |
| 5 | Is the planner right? | guardrail and ratio power within 3 Monte Carlo errors of the simulated rate |
| 6 | Does the arithmetic agree? | to 1e-8: statsmodels for HC2 and Lin estimates and for Holm, Benjamini–Hochberg and Benjamini–Yekutieli p-values; `tea-tasting` (MIT) for unadjusted ratio standard errors |
| 7 | Does it hold on real customers? | Hillstrom's no-e-mail group split at random in two, 10,000 times: a false difference in 4% to 6% of tests for visits, spend and spend per visit |

Mark 7 was probed on 4,000 splits: 4.9% for spend per visit, 5.7% for spend per
buyer (about 60 buyers per half). Hillstrom counts as development data, and its
three-group test becomes the worked example in the docs. This tests false
findings only: no real test comes with a known true effect.

Worlds with small samples, few clusters, repeated looks or missing inactive
customers carry no mark. Their results are published next to the others.

#### 10.13.9 Build plan, after acceptance

1. `ABTest` with means, ratios, adjustment, clusters and checks, and the
   `ab_test` world.
2. `validate.adjust`, guardrails, segments and the verdict.
3. Planner additions, `report()`, README section and docs.
4. The simulation grid and Hillstrom, against the pass marks.

One pull request each. The release (0.5.0) is Calvin's to publish.

**Not in this phase:** sequential tests; ratio metrics, guardrails and several
metrics inside the B1 to B4 design (Open question 12); medians and other
quantiles; Bayesian tests. The roadmap's separate `ResultSet` is dropped: the
result table and `validate.adjust` cover it.

#### 10.13.10 As built

**Part 1: estimates and the simulated world.** As above, with these details.

- The table is indexed by metric and variant. `role` is `"component"` for a
  ratio's numerator and denominator when they were not listed as metrics.
- `cluster=` names what was randomised, so a cluster may not appear in two
  groups, and group sizes are compared in clusters. It also covers data with one
  row per transaction: with `cluster="customer"`, the mean per row is the ratio
  of 10.13.2, with almost the same error (it differs by the correction for
  clusters of unequal size). With `"cupac"`, a cluster stays in one cross-fitting fold.
- If the data declare a `unit` that repeats, it is the default cluster.
- Cluster-robust errors are corrected per group, counting every adjustment
  coefficient against the group's clusters, and the t distribution has Welch's
  degrees of freedom. So a group with 3 of 50 clusters is not hidden by the
  other 47, and the check warns below 20 clusters **in a group**. Clusters of
  unequal size count as fewer: `1 / sum(p**2)` for shares `p` of the group's rows.
  Without that, one branch of 1,000 customers next to 24 of 20 gave 45% coverage.
  With 40 and 60 branches and up to 10 useless branch-level covariates, intervals covered in
  94.1% to 95.9% of 3,000 tests each; with 3 branches in one group, 90%. These
  errors differ slightly from `CampaignEstimator`'s; without clusters the two
  agree to 1e-12, as planned.
- Lin's adjustment centres covariates on all groups together, so every variant
  is compared for the same customers. Its intervals are for the customers in the
  test. If the effect varies strongly with a covariate, they are too narrow for
  the population the customers came from.
- A covariate that is constant within a group, or a combination of others, is
  left out for all groups and named in the `adjustment` check.
- The balance check warns on the p-value alone (below 0.001, Bonferroni). The
  0.1 rule for standardised differences misses small shifts in large tests and
  warns by chance in small ones. "Do not use" (part 2) still needs both.
- `relative_error[metric]` is the check for rare and heavy-tailed metrics.
- `ab_test` draws customers from a population whose means have a closed form, so
  the truth is exact.

**Part 2: findings, guardrails, segments and the verdict.** As above, with these
details.

- Findings are `"improved"`, `"got worse"` or `"unclear"`, by `better=` on the
  metric. The parts of a ratio (`"component"`) get no finding.
- With a confidence `level` other than 95%, every rule scales with it: findings
  use `1 - level`, guardrails half of that divided by the number of variants.
- A group without any spread, such as no complaints at all, has a standard error
  of zero, but its rate is not known exactly. It gets the other group's spread,
  so 4 events against none in 1,000 customers each is no finding (Fisher's exact
  test: p = 0.12). Without this, a rare metric with no true effect gave a false
  finding in up to 40% of tests when the variant had a tenth of the customers.
- For a 0/1 guardrail, each group gets at least the spread it would have if the harm were exactly the margin, given the other
  group's rate. With only its own spread, a group that shows few events by luck
  also gets too small an error. Computed exactly for 1,120 cases (rates of 0 to
  100%, absolute margins of 0.1 to 2 points and relative ones of 5 to 50%, 500 to
  20,000 customers per group, splits of 50/50 and 90/10, more or less is better), a
  variant at the margin passed in up to 8.6% of tests with the groups' own spread,
  and was called breached in up to 7.7%; with this rule both are at most 2.5%. The
  price is power when events are few: a harmless variant holds in 25% of tests
  instead of 54% in the worst of those cases. In large tests it makes no
  difference.
- Two groups without any event can then hold too, in a test large enough: with a
  margin of 0.1 points, from about 3,900 customers per group. This needs a
  True/False column. Zeros alone could also be an amount, whose spread nobody
  knows, so then the guardrail is `"unclear"`, as for every amount or ratio
  without spread in a group.
- A finding has to pass two tests: Welch's, with each group's own spread, and
  Student's, with equal spread. Each alone fails for rare events with an uneven
  split, one on low counts and the other on high ones. For 0/1 metrics each gave up
  to 3.7 and 4.1 times the promised false findings in 108 cases at two levels,
  computed exactly (rates of 0.05% to 99.9%, 500 to 20,000 customers, splits from
  50/50 to 95/5); both together at most 1.07 times. For amounts and ratios with
  about 5 active customers in the smaller group, Welch's test alone gave false
  findings in 14% and 20% of 4,000 simulated tests, both together in 0.2% and 6%.
  With equal groups it changes nothing; with uneven ones it costs power if the
  smaller group has the smaller spread.
- `relative_error[metric]` looks at every group, not only the control. If it warns
  for a primary metric or a guardrail, or the denominator of such a ratio moved, the
  reason of a "go" or "no go" says so. It matters: with a heavy-tailed amount that
  0.3% of the customers have, or 60 clusters and an event rate of 0.1%, a variant at
  the margin passed in 5% and 7% of simulated tests.
- Intervals and tests use Student's t with Welch's degrees of freedom for
  customers too, not only for clusters. In a large test it makes no difference;
  in small segments the normal distribution gave false findings.
- "Do not use" for imbalance needs one covariate that is both clearly and largely
  different.
- Each segment is analysed as a test of its own, with the same adjustment. A
  segment that cannot be, for example because a group has no customers there, is
  named in the `segments` check. A column needs at most 20 values, none missing.
  The check also names segments with few clusters, dropped covariates or a
  metric too rare for a lift.
- Whether the effect differs between segments is tested with Cochran's Q and
  Welch's (1951) correction for small segments, per
  metric and variant, Benjamini-Hochberg adjusted over all of them. It is not run
  when clusters span several segments, because their effects are then related.

**Part 3: planning and the report.** As above, with these details.

- `power(plan, margin=)` tests one-sided at `alpha / 2`, the level of a guardrail
  with one variant; with more variants, pass `alpha = 0.05 / variants`. It has one
  row per arm and adds `margin_needed`, the smallest margin that the planned test
  would show with the target power. For 0/1 metrics it allows for the wider spread
  that guardrails are tested with (part 2).
- The margin in `power` is absolute. A relative margin times the baseline is
  close: at 5%, the true standard error is at most 5% larger.
- The report's minimum detectable effects use the primary metrics' Bonferroni
  level, so they match the adjusted intervals next to them.
- The Hillstrom worked example is with the Hillstrom results of part 4.

**Part 4: evidence.** `benchmarks/ab_tests`, results in
`benchmarks/results/ab_tests`. 281,000 simulated tests in 33 worlds, 12 plans and
10,000 splits of Hillstrom's customers without an e-mail, seeds from 10,000.

- Marks 1 to 4, 6 and 7 passed. Mark 5 was missed: for ratios with an effect of
  4%, `power()` is up to 4.5 Monte Carlo errors (1.8 points) too optimistic. It
  uses one spread for both groups, while an effect that multiplies fees raises
  the spread by the same 4%. The variant's own spread explains the 1.8 points
  (a separate check); `power()` has no input for it, so the docs state the limit.
- Guardrail plans for ratios were within 0.5 Monte Carlo errors.
- The rules for unequal and few clusters changed after the main run (see Part 1).
  The two worlds with branches were run again in full; for every other world the
  first, middle and last 50 tests were repeated and were identical.

### 10.14 Looking at a running test (Phase 12)

*Status: accepted 2026-12-28 (PR 64, with Open question 13's defaults);
built in Phase 12 in the order of 10.14.9. "As built" notes are at the end. The numbers up to
there come from calculations and small throwaway simulations. They shaped the
design and are not benchmark results.*

**The gap.** `ABTest` is valid for one analysis, at the planned end. People look
every day. With no true effect and a look on each of 28 days, an ordinary 5%
test shows a difference on at least one day in 27% of tests. This section adds
`ABTest.monitor`: look as often as you like, stop early when the answer is
clear, and keep the promised error rate. It is Phase 2 of the follow-on roadmap.

#### 10.14.1 When looking early can help

A look may only use customers whose outcome is **final**. If the metric is "took
the product within 14 days", a customer counts from day 14 on, not before.
Results that still change break even the methods made for repeated looks: in a
probe with customers entering over time and amounts that were not final, limits
meant for 5% gave 4% to 13% false findings (1,500 tests per case; Spotify calls
this "the peeking problem 2.0"). An unfinished outcome also answers another
question: an offer that only brings purchases forward looks like a winner on day
5 and like nothing on day 30.

So how customers enter the test decides what there is to gain:

| Customers enter | Outcome is final after | What daily looks give |
|---|---|---|
| over 8 weeks | 3 days | a real early stop: fewer customers get a bad offer, or more get a good one |
| over 8 weeks | 30 days | an earlier answer, but hardly fewer customers: half of the outcomes are final on day 58, after everyone has entered |
| all on one day | any time | nothing: all outcomes become final on the same day |

**A campaign sent on one day cannot be stopped early this way.** Sending it in
random waves can: each wave has its own holdout, and each finished wave is a
look.

#### 10.14.2 Interface

```python
# template: proposed interface, not built yet
watch = test.monitor(                  # the ABTest of 10.13, unchanged
    cf.CausalData(df, covariates=pre_period_columns),
    entered="assigned_on",             # the day each customer entered
    outcome_days=14,                   # when an outcome is final; required, 0 is allowed
    start="2027-01-04",                # first and last day of assignment,
    end="2027-02-28",                  # fixed before the test
    as_of="2027-02-01",                # today
)
watch.decision()   # per variant: stop or continue, with the reason
watch.path()       # per look, metric and variant: estimate, interval, level used, finding
watch.result       # the ABResult of the latest look, with intervals that allow for the looks
```

One row per customer, as before. Customers who are not final yet are left out
and counted; their metrics may be missing. Every day from the first final
outcome to `as_of` is treated as a look, whether or not anyone looked, so nobody
has to record it. `looks=` takes a list of days instead, such as one per wave.

#### 10.14.3 Method

**Choice.** Three ways to allow for 28 daily looks, for an effect that a single
look at the end finds 80% of the time:

| | Needs | Finds it | Customers needed to get back to 80% |
|---|---|---|---|
| **Planned end** (group sequential, error spending) | a fixed end | 78% | 1.05 times |
| No planned end (always-valid intervals) | nothing | 50% | 1.7 times |
| Bonferroni over looks | a fixed number of looks | 48% | 1.8 times |

The first is the default, because a test planned with `power()` has an end. When
the effect is real, it stops after 75% of the test on average. The second is for
tests without an end (`end=None`); the price is high and the docs will say so.
Bonferroni is left out. So is a separate mSPRT, which the roadmap named: for
means it is the same formula as the always-valid interval. In Spotify's
comparison, with a larger effect, the planned end also led by a wide margin: 90%
to 92% against 73%.

**How it works.** The 5% is a budget, spent bit by bit until the end (Lan and
DeMets, 1983). At each look:

1. The share of the assignment period whose outcomes are final says how much of
   the budget may be spent by now. All of it is spent at the end.
2. The spread collected so far (customers squared times the squared standard
   error) says how strongly this look is related to the earlier ones. From both
   follows today's level: with 28 looks 0.003 halfway and 0.032 on the last day.
3. `ABTest` runs on the final customers, and its own p-value is compared with
   that level. So its rules for rare events, small groups, ratios and adjustment
   all carry over.

The levels never depend on which group is ahead. Counting customers in step 2,
as is common, is not enough when outcomes drift: with a rate that tripled during
the test it gave 5.7% false findings, and the spread gave 5.0% (40,000 tests).
Spending by date also avoids a known trap: Spotify's planned-end test gave 7% to
8% false findings when twice the planned customers arrived. Here the end is a
date, and later customers are not used.

**Good news late, bad news early.** The budget for "improved" and "guardrail
holds" is spent carefully (O'Brien-Fleming type), so an early win needs very
strong evidence. The budget for "got worse" and "breached" is spent evenly
(Pocock type). Harm twice the size the test was planned for is then found after
27% of the test on average instead of 42%. The price: harm of the planned size
is found by the end in 69% of tests instead of 78%. Finding improvements costs
nothing extra.

**Several metrics and variants.** The primary budget is divided by the number of
primary metrics times variants (Bonferroni, not Holm). Guardrails use the
one-sided level of 10.13.4 as their budget. Secondary metrics and segments get
no findings, only intervals. The group-size and balance checks divide their
level by the number of planned looks; at 0.001 on each of 28 days, the size
check would raise a false alarm in 0.9% of tests.

#### 10.14.4 Decision

Per variant, checked from the top. A finding stays once it is made, and the
first "stop" is the decision; later looks are still shown.

| Decision | Rule |
|---|---|
| stop: do not use | the group sizes or the groups themselves do not match (10.13.5), or the split changed during the test |
| stop: no go | a guardrail is breached, or a primary metric got worse |
| stop: go | a primary metric improved, none got worse, and every guardrail holds |
| stop: too small | the effect on every primary metric is shown to be below the `smallest_effect` you declared for it |
| continue | anything else before the end; at the end it becomes "cannot say" |

`Metric("took_product", smallest_effect=0.002)` is optional. It works like a
guardrail margin with its own 2.5% budget, so a worthwhile effect is given up in
at most 2.5% of tests. A test planned for that effect, with a variant that does
nothing, then stops after 75% of the test on average instead of running to the
end. Ignoring a "too small" and going on does not raise the false winners.

**After an early stop the estimate is too high**, because tests stop when luck
helps. In a probe with an effect that a single look finds 80% of the time,
winners showed 1.3 times the true effect on average, and those that stopped in
the first half 1.9 times; winners with a single look at the end showed 1.13
times. The interval still allows for it: it held the true effect in 98% of
tests. The standard correction (median-unbiased estimate) only brought the 1.3
down to 1.2, so it is left out. The report warns instead, and recommends the
interval's lower end for a business case, or the estimate made once everyone who
had already entered is final.

#### 10.14.5 Campaigns

- **Covered:** campaign against holdout within one arm, as assigned, with the
  holdout as `control`, if customers enter over time or in waves.
- **Not covered yet:** the model effect of the B1 to B4 design, and holdouts
  that leaked. The model effect has about twice the standard error of a plain
  comparison with the same customers, so early stops would be rare. And the
  verdict of 10.12 covers a range of assumptions, so it needs its own evidence.
  The daily levels do not depend on the estimator, so this can be added later
  without redoing the daily levels. Until then, `CampaignEstimator` is for one
  analysis at the end.

#### 10.14.6 Assumes, and fails when

**Assumes.** What 10.13.6 assumes, except the single analysis. Also: outcomes no
longer change once final; start, end, metrics and margins fixed before the test.

**Fails when (and says so where it can).**
- **The outcome column counts more than `outcome_days` of activity**, or is
  corrected later. Past looks then change. No check can see this.
- **The end is moved** because the result is nearly there. Start a new test.
- **The split changes during the test**, such as 5% at first and 50% later. If
  outcomes also drift over time, the groups then differ for that reason alone.
  In a probe where the rate fell from 6% to 4%, a useless variant showed an
  effect in 98% of tests, also with a single look at the end. A new check
  compares the shares over time, and a clear change gives "do not use".
- **The effect changes over time**, such as novelty. An early stop measures the
  customers so far, not the later ones. Run at least one full week or pay cycle.
- **A cluster enters over several days.** Then looks are related in a way the
  levels do not allow for. This is an error: each cluster needs one entry day.

#### 10.14.7 Planning

`power(plan, looks=28)` adds the power with that many looks, the customers
needed for the target power, and the average share of the test used if the
assumed effect is true and if there is none. These are calculated, not
simulated.

#### 10.14.8 Evidence and pass marks, fixed before the runs

`worlds.ab_test` gets entry days and a drift in outcomes over time. As before:
development on seeds 0 to 999, reported runs from 10,000, 10,000 tests per
world, misses stay in the results.

| # | Question | Pass mark |
|---|---|---|
| 1 | Are false winners controlled with daily looks? | a false primary finding at any look in at most 5.7% of tests, for means, rates and ratios, each `adjust`, 28 and 56 looks, with and without drift, with and without a planned end |
| 2 | Do guardrails stop harm? | a variant exactly at the margin holds at any look in at most 3.0% of tests with one variant |
| 3 | Is the decision safe? | a wrong "go" in at most 5% of tests |
| 4 | Is "too small" safe? | an effect of exactly `smallest_effect` is given up in at most 3.0% of tests |
| 5 | Do the intervals hold when the test stops? | they contain the true effect in at least 94.3% of tests |
| 6 | Is the planner right? | power and average length within 3 Monte Carlo errors of the simulation |
| 7 | Is the arithmetic right? | limits equal the published Lan-DeMets tables to their printed digits, for both types |
| 8 | Does it hold on real customers? | Hillstrom's no-e-mail group split at random, with a random entry order and 28 looks, 10,000 times: a false finding in at most 5.7% |

Published next to them without a mark: ordinary daily peeking, looks at
unfinished outcomes, a split that changes, the power lost against a single look,
and how much estimates overstate the effect after an early stop.

A first look at marks 1 and 7: with 0/1 metrics and 2,000 to 100,000 customers,
the planned-end limits gave 1.8% to 5.1% false findings without drift. For five
looks, the last limits (2.03 careful, 2.39 even) match a published table
([PMC4024106](https://pmc.ncbi.nlm.nih.gov/articles/PMC4024106/table/T2)); the
earlier looks are not checked against one yet.

A reference library is compared where one works. The Python package `gsdesign`
(MIT) calls itself experimental, so it has to match the published tables first.

#### 10.14.9 Build plan, after acceptance

1. Error spending, `monitor` for primary metrics, entry days in the world.
2. Guardrails, "too small", several variants, checks and the decision.
3. No planned end, planning, `report()`, README section and docs.
4. The evidence run against the pass marks.

One pull request each, no new dependency. The release (0.6.0) is Calvin's to
publish.

**Not in this phase:** outcomes that still change between looks, the B1 to B4
model effect, dropping a variant and moving its customers to another, bandits,
and corrected estimates after an early stop.

#### 10.14.10 As built

**Part 1: levels, looks at the primary metrics, entry days in the world.** As
above, with these details.

- `ABTest` needs `planned_shares`, so that the groups are known from the first
  look on. `adjust="cupac"` needs a whole number as `random_state`.
- Every look is analysed again each time, from the customers who were final on
  that day. Nothing is stored between days, and past looks come out the same as
  long as the data for them do.
- A finding "got worse" also replaces an earlier "improved", never the other way
  round.
- A look without an analysis uses up no budget: a group with fewer than two final
  customers, or nobody who differs, such as no conversion yet.
- The table shows the levels on the scale of the two-sided p-value.
- The interval is the wider of the two tests a finding has to pass (10.13.10), so
  it excludes zero exactly when there is a finding.
- Text dates must be year-month-day: 04/01/2027 could be April or January.
- The levels agree with SciPy's multivariate normal distribution to 0.002 points
  for up to four looks, also when a look adds almost nobody.

**Part 2: guardrails, "too small", checks and the decision.** As above, with these
details.

- A problem with the groups found later ("do not use") also spoils an earlier
  "stop". Otherwise the first stop is the decision.
- The guardrail and "too small" budgets are divided by the number of variants. If one
  primary metric has a `smallest_effect`, all need one.
- A "go" for an effect that is also shown to be below its `smallest_effect` says
  so in its reason.
- The check of the shares over time splits the customers into up to ten periods with
  about the same number each and compares every group's share per period with its
  share overall. This check and the group sizes use exact p-values: with the
  chi-square test of 10.13.5, early looks with few customers stopped 2% of
  healthy tests with a 2% group.
- "Too small" is tested as a guardrail is (10.13.10), with the spread that a 0/1
  metric would have at the `smallest_effect`. With the ordinary error, rare
  events gave up a worthwhile variant in 7% of tests.
- The verdict of `result` is the monitor's decision, so the two cannot disagree.
- Secondary metrics, the parts of a ratio and the plain effects on guardrail metrics get
  intervals with a careful budget of their own, each metric for itself. So do
  the segments, with the level of the whole test on that day; the test whether
  the effect differs between segments is not shown.

**Part 3: no planned end, planning, `report()` and the docs.** As above, with these
details.

- Without an end, the levels come from the one-sided normal mixture (Robbins, 1970;
  Howard et al., 2021), the same for good and bad news. It has one tuning number,
  set by the first week so that the levels are most generous after about 28 days
  if customers keep entering at that pace. A bad guess costs power, not
  validity. So such a test cannot stop in its first week. Setting the number on the
  first day instead lost much of the power after a small start or a large first wave.
- Without an end the number of looks is not known, so the group checks at look
  `k` use their level divided by `k (k + 1)`, which adds up to the level.
- Without an end, `looks=` may name any days, and "cannot say" never appears.
- `power(looks=)` is for the plain comparison of one variant with the control on one
  primary metric. It adds `length_if_none_declared` next to the two average lengths:
  the length without an effect if the assumed effect is declared as `smallest_effect`,
  which is what the 75% of 10.14.4 refers to. Guardrail margins, the rollout effect,
  the pooled and the model effect have no such columns.
- The readout of a running test leaves out the smallest detectable effect, whose
  formula is for a single look.

**Part 4: the evidence run** (`benchmarks/running_tests`). As above, with these details.

- A trial run on development seeds found a mistake before the reported run. For a
  ratio, the spread of 10.14.3 has to count what the ratio is divided by, such as transactions, not customers.
  With the number of customers, looks counted as more alike than they are when
  the transactions per customer changed during the test, and a test with 100 branches per group
  had a false finding on fees per transaction in 7.4% of tests (1,400 tests).
- In worlds with three metrics each metric is judged as if it were the only primary one:
  the test runs at 85%, which gives each of the three the budget of one metric at 95%.
- The planner's plans use the true baseline, because chance in an earlier period would
  count as an error of the planner.
- The Python package `gsdesign` was not tried. The limits are compared with those printed in the
  technical manual of the R package gsDesign, and with a slow calculation that
  shares no code with the library.
- 234,000 simulated tests in 17 worlds and 4 plans (each with and without its effect), and 10,000 splits of
  Hillstrom's customers, seeds from 10,000. Results in `benchmarks/results/running_tests`.
- Marks 1 to 5 and 8 passed; mark 1 narrowly (5.64% with 100 branches per group), and so did
  mark 5 (94.36% in the same world).
- Mark 6 was missed: 5 of 16 numbers are more than 3 Monte Carlo errors off, at most 5.9. `power()` is up to
  2.3 points too optimistic for transactions with an effect of 5%, as in 10.13.10, and the average
  lengths are at most 1.2 points off. The docs state the limit.
- Mark 7 was missed by one digit: the fourth Pocock-type limit is 2.350030 in the gsDesign
  manual, and 2.350036 in the library and in the slow calculation.

---

## 11. Roadmap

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
structural interventions, a unit-level `TemporalSCM` with stored noise, `NetworkSCM`,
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
- The churn world gives exact truth for both the yes/no outcome at a horizon
  and the time to churn (survival curves and restricted mean survival time
  under each arm), with censoring.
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
refuters, coverage harness, CATE calibration); effect and uplift metrics;
instrumental variables (`Wald`, `TwoStageLS`, Anderson–Rubin intervals); the
`experiments` module with `FactorialCampaign` and `CampaignEstimator`
(Section 10) and the `campaign_2x2` world.

Done when:
- AIPW and DML intervals reach nominal coverage on at least three worlds where
  their assumptions hold, including a binary low-base-rate outcome.
- Poor overlap and hidden confounding worlds trigger the right diagnostics and
  sensitivity output.
- Agreement with EconML and CausalML on the comparison suite.
- Uplift metrics refuse training rows; multi-arm uplift works on the NBO world.
- All eight campaign known-truth tests in Section 10.7 pass, including the
  failure-mode ones, and 2SLS agrees with the reference implementations.

### Phase 3b: time-to-event outcomes (churn as time to churn)

Kaplan–Meier and discrete-time hazard estimation with censoring;
`SurvivalEffect` estimands (survival probability difference at a horizon,
restricted mean survival time difference); inverse probability of censoring
weighting and doubly robust (augmented) estimators with cross-fitting, where
the censoring model is a nuisance model like any other; conditional effects
through pseudo-observations or discrete-time learners; uplift ranking on
restricted mean survival time. Implemented with the core dependencies
(discrete-time hazards fitted with scikit-learn classifiers on person-period
data); lifelines (MIT) is a reference library only. scikit-survival is
GPL-3.0, so it is not used as a source.

(Phase 3b as built: the hazards are piecewise constant and fitted by Poisson
regression on person-period rows with the time at risk as exposure, still with
scikit-learn only. Discrete-time classifiers treat a customer censored inside
an interval as surviving it, which left a small bias under dependent censoring
in the Monte Carlo checks; the Poisson version is exact in continuous time.
Conditional effects and RMST uplift are not built yet. See docs/survival.md.)

Done when:
- On the churn world, survival-probability and restricted-mean differences
  reach nominal coverage under independent censoring and under
  covariate-dependent censoring (the latter only with the censoring model).
- Ignoring censoring (treating censored customers as non-churners) shows the
  bias the simulator predicts, as a documented failure-mode test.
- Kaplan–Meier curves match lifelines exactly on identical data.
- The yes/no and time-to-churn answers agree where they should (survival at
  horizon h versus "churned within h" without censoring before h).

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

As built in Phase 7 (part 1): `cf.parallel_map` runs every loop of
independent fits (cross-fitting folds in `predict_out_of_fold`, FittedSCM and
survival nuisances, `BootstrapEnsemble`, refuters, `coverage_study`) on the
backend chosen with `cf.parallel_backend` / `cf.set_backend`: sequential
(default), joblib, or Spark (`spark` extra). Random draws are made before the
tasks are handed out, in sequential order, so results do not depend on the
backend (tests/test_parallel.py; a CI job runs the Spark checks). Tasks run
their own inner loops sequentially. See docs/scale.md.

As built in Phase 7 (part 2): `cf.tracking` (`mlflow` extra, imported
lazily) logs a result's `to_dict()` as a run artifact plus searchable params
(method, settings, seed, query), metrics (estimate, SE, interval, numeric
diagnostics) and tags; `load_result` returns the same record. Coverage
studies and benchmark result files have their own log and load functions.
Round trips are tested on a local SQLite store in the CI `extras` job.

As built in Phase 7 (part 3), and extended after 0.6.0: a documentation site
with mkdocs-material and mkdocstrings (`docs` extra): an introduction,
tutorials, the guides in docs/, a page per subpackage made from its README, an
API reference generated from the numpy-style docstrings, and this document.
`tools/docs` runs every example during the build and shows its output. CI
builds the site with `--strict`, and `docs.yml` publishes it to GitHub Pages
after every merge. The build, and so the pull request, fails if a result no
longer matches the number or statement in the text of the introduction and
tutorials (hidden comments, see `tools/docs/run_page.py`), or if a public name
is missing from its README or the API reference. Benchmark numbers in the
guides are not checked: they belong to the committed result files.

### Phase 8: test planning, variance reduction, public benchmarks

Calvin's order, 2026-12-18: 1 → 2 → 3, then 4 if time allows. Power and
CUPED change decisions before money is spent; the benchmark suite is what
makes the library citable.

1. **Power, MDE and sample size** in `experiments` (Section 10.9).
2. **CUPED and CUPAC** in `experiments` (Section 10.10).
3. **A public benchmark suite** in `benchmarks/suite/`, not a new module
   (Section 9.1).
4. **Optional: `experiments.report()`**, one readout for a campaign
   (Section 10.11). Convenience only; last.

Done when: every method has the known-truth and reference tests listed in
10.9 and 10.10, each with a section in `causal_finder/experiments/README.md`
whose examples run in CI, and the suite's first results are recorded. The
release (0.2.0) is Calvin's to publish.

### Phase 9: real-data benchmarks

A real-data track for the benchmark suite (Section 9.2): public datasets
whose answer is known from an experiment, a simulated outcome on real
covariates, or a reference graph. Built in the order of Section 9.2.8,
after the section is accepted. Done when the conditions in 9.2.8 hold.

### Phase 10: campaign impact when holdouts leak

Calvin's flagship problem, chosen 2026-12-23 ahead of further algorithms:
credible campaign and model effects when some holdouts were contacted
(Section 10.12). Simulation and public data only. Accepted 2026-12-23; built in
the order of Section 10.12.9.

### Phase 11: general A/B tests

One estimator for a control and one or more variants: ratio metrics, several
metrics at once, guardrails with margins, and a verdict (Section 10.13). It
finishes Phase 1 of the follow-on roadmap. Accepted 2026-12-24; built in the
order of Section 10.13.9.

### Phase 12: looking at a running test

Daily looks at an A/B test, with early stops and the promised error rate
(Section 10.14). It is Phase 2 of the follow-on roadmap. Accepted 2026-12-28;
built in the order of Section 10.14.9.

---

## 12. Open questions

### Decided (2026-12-17)

- **Licence: Apache-2.0.** It matches the ported causalsim code and gives
  users a patent grant.
- **Churn: both views.** Churn is supported as a yes/no outcome at a horizon
  and as time to churn with censoring. Simulation truth for both comes in
  Phase 1; yes/no estimation in Phase 3; time-to-event estimation in Phase 3b.
- **The rest of this document is accepted as proposed.** The questions below
  stay open; until they are answered, the proposal's default applies.

### Still open

1. **First public release.** Open-source after Phase 3 (simulation, discovery,
   estimation and validation working), or wait until Phase 7?
2. **Latent-variable discovery.** FCI (returns a PAG under hidden
   confounders) is listed as a later addition. Should it be part of Phase 2?
3. **Fast nuisance models.** Is one of LightGBM or XGBoost acceptable as an
   optional extra for large banking-scale data, and is there a preference?
4. **Time-series discovery beyond Granger and VARLiNGAM.** PCMCI is common,
   but its reference implementation (tigramite) is GPL-3.0, so it would be
   implemented from the paper. Include it, and when?
5. **Version floor.** Python 3.11+ is proposed. Do any target environments
   (for example a Databricks runtime) need an older Python?
6. **The B1–B4 campaign setup.** The five questions in Section 10.8 (how the
   arms were formed, whether the first arm is random or a rule, holdout
   randomisation, contact records, and how holdouts came to be contacted)
   decide which estimates in Section 10 are valid for real campaigns.
7. **Phase 8 planning inputs (proposed defaults).** Effects are given as
   absolute differences (percentage points for rates), with `lift=` accepted
   for relative effects; α = 0.05 two-sided and 80% power by default; plain
   A/B tests go through the same estimator with one arm; `cupac` defaults to
   scikit-learn's `HistGradientBoostingRegressor` with 5 folds.
8. **Benchmark suite (proposed defaults, Section 9.1).** The eight tasks
   listed, discovery included (causal-learn and lingam); CSV.gz snapshots;
   dataset licence CC-BY-4.0 (code stays Apache-2.0); Zenodo first for a
   DOI, Hugging Face as an optional mirror.
9. **Limited overlap (decided 2026-12-21, Section 4.2.1).** Add the
   overlap-weighted effect as `ATE(..., population="overlap")` for AIPW and
   IPW, with simulator truth and a `v2` benchmark task. The ATE stays the
   default. Built in PR #35; suite v2 follows.
10. **Real-data track (decided 2026-12-21, Section 9.2).** Calvin merged
    PR 40 without changes, so the defaults below apply. Built in PR 41.
    Defaults: a separate track `r1` (v1 and v2 stay frozen); LaLonde,
    IHDP, Hillstrom and Sachs in it; every dataset downloaded from its
    source and checked against a committed checksum, never bundled; no
    `cf.datasets` module in the library for now (loaders stay in
    `benchmarks/`). To decide:
    - **Criteo** (CC BY-NC-SA, non-commercial): include as an opt-in task,
      or leave it out? Default: opt-in, never in CI or default runs.
    - **Tübingen pairs**: include now (it would mostly show that
      causal-finder has no non-linear two-variable method), or wait until
      one exists? Default: wait.
    - **Public loaders**: should users get `cf.datasets.load_lalonde()` and
      the like, as scikit-learn does? Default: not now; it would put
      download code and dataset terms into the library.
    - **Zenodo**: publish `cfbench-r1` with our indices, checksums and
      results only (no third-party data)? Default: yes, from Calvin's
      account as before.
11. **Campaign impact when holdouts leak (decided 2026-12-23, Section
    10.12).** Calvin accepted these defaults with PR 46:
    - **Lead number**: the rollout effect leads the report when holdouts
      leaked; ITT and CACE stay in the table. Default: yes.
    - **Range for leaked customers' response**: 0 to 2 times the compliers'
      effect, each arm on its own. A narrower range decides more often and
      is wrong more often. Default: 0 to 2.
    - **Criteo**: opt-in, never in CI, as already decided in question 10. Its
      licence is non-commercial (CC BY-NC-SA 4.0), and running it needs
      `huggingface.co` allowed in the build environment. Default: use it as
      the one-time confirmation. Without it, pass mark 7 is dropped and the
      results say that nothing was confirmed on unseen data.
    - **Job Corps**: one worked example with a real leak, not counted as
      evidence. Default: include it.
12. **General A/B tests (decided 2026-12-24, Section 10.13).** Calvin accepted
    these defaults with PR 51:
    - **When is it a "go"?** One improved primary metric is enough, if none got
      worse and every guardrail holds. The alternative asks for all primary
      metrics to improve, which is stricter and finds less. Default: one is
      enough.
    - **Guardrails need a margin.** Without one, `ABTest` raises an error
      instead of falling back to "no significant harm". Default: required.
    - **B1 to B4 tests.** Ratio metrics and guardrails come to `ABTest` only.
      `CampaignEstimator` keeps one outcome at a time; its p-values can go
      through `validate.adjust`. Default: extend it later, if needed.
13. **Looking at a running test (decided 2026-12-28, Section 10.14).** Calvin
    accepted these defaults with PR 64:
    - **How customers enter.** Over time or in waves. For a campaign sent on
      one day, `monitor` has nothing to stop.
    - **B1 to B4 tests.** Default: campaign against holdout now, the model effect
      later.
    - **Tests without a planned end.** Default: included, as the last piece of
      code, with its lower power stated.

---

## 13. Appendix: assumptions and failure modes by method family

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
| Survival effects | as backdoor estimators, plus non-informative censoring given covariates (or a correct censoring model) | informative censoring; treating censored customers as non-churners; horizon beyond follow-up | censoring rates by arm, censoring-weight range, events in each arm before the horizon |
| Policy learning | as CATE, plus correct cost and constraint model | overfitting the value; optimising on noise | held-out doubly robust value with interval, regret in simulation |
| Network estimators | the exposure mapping is correct; known design probabilities; partial interference or bounded dependence | wrong exposure mapping mixes direct and spillover effects; dense networks give few comparable units | exposure probabilities per unit, sensitivity to the exposure mapping |
| Campaign ITT | randomised assignment within each selection arm; same measurement across groups | broken randomisation (sample ratio mismatch); for the model effect, arms not drawn from comparable bases | holdout balance, sample ratio test, arm overlap |
| Instrumental variables (CACE) | randomised instrument, exclusion, monotonicity, relevance | exclusion fails if assignment does more than change contact; weak first stage; complier populations differ between arms | first-stage F, contamination and non-delivery rates, contamination gap, who was contaminated |

---

## 14. References

- Andersen, P. K. and Pohar Perme, M. (2010). Pseudo-observations in survival analysis. *Statistical Methods in Medical Research*.
- Anderson, T. W. and Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. *Annals of Mathematical Statistics*.
- Angrist, J., Imbens, G. and Rubin, D. (1996). Identification of causal effects using instrumental variables. *JASA*.
- Aronow, P. M. and Samii, C. (2017). Estimating average causal effects under general interference. *Annals of Applied Statistics*.
- Aronow, P. M. and Carnegie, A. (2013). Beyond LATE: estimation of the average treatment effect with an instrumental variable. *Political Analysis*.
- Athey, S. and Wager, S. (2021). Policy learning with observational data. *Econometrica*.
- Balke, A. and Pearl, J. (1997). Bounds on treatment effects from studies with imperfect compliance. *JASA*.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *JRSS B*.
- Benjamini, Y. and Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics*.
- Calónico, S. and Smith, J. (2017). The women of the National Supported Work demonstration. *Journal of Labor Economics*.
- Chen, X., Flores, C. A. and Flores-Lagunes, A. (2018). Going beyond LATE: bounding average treatment effects of Job Corps training. *Journal of Human Resources*.
- Chernozhukov, V. et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal*.
- Chernozhukov, V., Demirer, M., Duflo, E. and Fernández-Val, I. Generic machine learning inference on heterogeneous treatment effects (BLP and GATES).
- Chickering, D. M. (2002). Optimal structure identification with greedy search. *JMLR*.
- Cinelli, C. and Hazlett, C. (2020). Making sense of sensitivity: extending omitted variable bias. *JRSS B*.
- Colombo, D. and Maathuis, M. (2014). Order-independent constraint-based causal structure learning. *JMLR*.
- Crump, R., Hotz, V. J., Imbens, G. and Mitnik, O. (2009). Dealing with limited overlap in estimation of average treatment effects. *Biometrika*.
- Curth, A., Svensson, D., Weatherall, J. and van der Schaar, M. (2021). Really doing great at estimating CATE? A critical look at ML benchmarking practices in treatment effect estimation. *NeurIPS Datasets and Benchmarks*.
- Dehejia, R. and Wahba, S. (1999). Causal effects in nonexperimental studies: reevaluating the evaluation of training programs. *JASA*.
- Deng, A., Knoblich, U. and Lu, J. (2018). Applying the delta method in metric analytics: a practical guide with novel ideas. *KDD*.
- Deng, A., Xu, Y., Kohavi, R. and Walker, T. (2013). Improving the sensitivity of online controlled experiments by utilizing pre-experiment data. *WSDM*.
- Diemert, E., Betlei, A., Renaudin, C. and Amini, M.-R. (2018). A large scale benchmark for uplift modeling. *AdKDD workshop, KDD*.
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T. and Rahier, T. (2021). A large scale benchmark for individual treatment effect prediction and uplift modeling. arXiv:2111.10106.
- Dorie, V., Hill, J., Shalit, U., Scott, M. and Cervone, D. (2019). Automated versus do-it-yourself methods for causal inference: lessons learned from a data analysis competition. *Statistical Science*.
- Dudík, M., Langford, J. and Li, L. (2011). Doubly robust policy evaluation and learning. *ICML*.
- Gentzel, A., Pruthi, P. and Jensen, D. (2021). How and why to use experimental data to evaluate methods for observational causal inference. *ICML*.
- Guo, Y., Coey, D., Konutgan, M., Li, W., Schoener, C. and Goldman, M. (2021). Machine learning for variance reduction in online experiments. *NeurIPS*.
- Heckman, J., Ichimura, H. and Todd, P. (1997). Matching as an econometric evaluation estimator: evidence from evaluating a job training programme. *Review of Economic Studies*.
- Hill, J. (2011). Bayesian nonparametric modeling for causal inference. *Journal of Computational and Graphical Statistics*.
- Hillstrom, K. (2008). The MineThatData e-mail analytics and data mining challenge. MineThatData blog.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.
- Howard, S. R., Ramdas, A., McAuliffe, J. and Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics*.
- Hudgens, M. and Halloran, M. E. (2008). Toward causal inference with interference. *JASA*.
- Hyvärinen, A. et al. (2010). Estimation of a structural vector autoregression model using non-Gaussianity. *JMLR*.
- Imbens, G. and Xu, Y. (2025). Comparing experimental and nonexperimental methods: what lessons have we learned four decades after LaLonde (1986)? *Journal of Economic Perspectives*.
- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics*.
- Kitagawa, T. (2015). A test for instrument validity. *Econometrica*.
- Künzel, S. et al. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
- LaLonde, R. (1986). Evaluating the econometric evaluations of training programs with experimental data. *American Economic Review*.
- Lan, K. K. G. and DeMets, D. L. (1983). Discrete sequential boundaries for clinical trials. *Biometrika*.
- Lei, L. and Candès, E. (2021). Conformal inference of counterfactuals and individual treatment effects. *JRSS B*.
- Li, J., Tang, Y. and Bauman, J. (2020). Improving experimental power through control using predictions as covariate (CUPAC). DoorDash Engineering blog.
- Li, F., Morgan, K. L. and Zaslavsky, A. M. (2018). Balancing covariates via propensity score weighting. *JASA*.
- Li, F. and Li, F. (2019). Propensity score weighting for causal inference with multiple treatments. *Annals of Applied Statistics*.
- Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of Applied Statistics*.
- Louizos, C., Shalit, U., Mooij, J., Sontag, D., Zemel, R. and Welling, M. (2017). Causal effect inference with deep latent-variable models. *NeurIPS*.
- Mooij, J., Peters, J., Janzing, D., Zscheischler, J. and Schölkopf, B. (2016). Distinguishing cause from effect using observational data: methods and benchmarks. *JMLR*.
- Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*.
- Nie, X. and Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment effects. *Biometrika*.
- Pearl, J. (2009). *Causality*, 2nd edition.
- Radcliffe, N. (2007). Using control groups to target on predicted lift (Qini).
- Rahier, T., Héliou, A., Martin, M., Renaudin, C. and Diemert, E. (2020). Individual treatment prescription effect estimation in a low compliance setting. arXiv:2008.03235.
- Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. *Annals of Mathematical Statistics*.
- Robins, J. and Finkelstein, D. (2000). Correcting for noncompliance and dependent censoring in an AIDS clinical trial with inverse probability of censoring weighted (IPCW) log-rank tests. *Biometrics*.
- Royston, P. and Parmar, M. (2013). Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome. *BMC Medical Research Methodology*.
- Sachs, K., Perez, O., Pe'er, D., Lauffenburger, D. and Nolan, G. (2005). Causal protein-signaling networks derived from multiparameter single-cell data. *Science*.
- Schultzberg, M., Ankargren, S. and Frånberg, M. (2024). Risk-aware product decisions in A/B tests with multiple metrics. arXiv:2402.11609.
- Schultzberg, M. and Ankargren, S. (2023). Choosing a sequential testing framework: comparisons and discussions. Spotify Engineering blog.
- Schultzberg, M. and Ankargren, S. (2023). Bringing sequential testing to experiments with longitudinal data, part 1: the peeking problem 2.0. Spotify Engineering blog.
- Shalit, U., Johansson, F. and Sontag, D. (2017). Estimating individual treatment effect: generalization bounds and algorithms. *ICML*.
- Shimizu, S. et al. (2011). DirectLiNGAM. *JMLR*.
- Smith, J. and Todd, P. (2005). Does matching overcome LaLonde's critique of nonexperimental estimators? *Journal of Econometrics*.
- Spirtes, P., Glymour, C. and Scheines, R. (2000). *Causation, Prediction, and Search*.
- Tian, J. and Pearl, J. (2000). Probabilities of causation: bounds and identification. *Annals of Mathematics and Artificial Intelligence*.
- VanderWeele, T. and Ding, P. (2017). Sensitivity analysis in observational research: the E-value. *Annals of Internal Medicine*.
- Waudby-Smith, I., Arbour, D., Sinha, R., Kennedy, E. H. and Ramdas, A. (2024). Time-uniform central limit theory and asymptotic confidence sequences. *Annals of Statistics*.
- Zheng, X. et al. (2018). DAGs with NO TEARS. *NeurIPS*.
