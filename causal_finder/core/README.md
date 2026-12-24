# `causal_finder.core`: data, graphs, queries and results

The shared types every other module uses. Everything here is importable from
the top level (`cf.CausalData`, `cf.DAG`, `cf.ATE`, ...).

The library has one pattern:

```text
data  = cf.CausalData(frame, treatment=..., outcome=..., covariates=...)
query = cf.ATE(...)                    # what you want to know
res   = Method(options).fit(data, graph=G).estimate(query)
res.estimate, res.ci(), res.diagnostics, res.assumptions, res.summary()
```

| Section | Names |
|---|---|
| [Data](#data-causaldata-variablespec-varkind) | `CausalData`, `VariableSpec`, `VarKind` |
| [Graphs](#graphs) | `Graph`, `DAG`, `PDAG`, `ADMG`, `Edge`, `TimeGraph` |
| [Identification](#identification) | `identify`, `Identification`, `is_valid_adjustment`, `is_frontdoor` |
| [Queries](#queries) | `ATE`, `ATT`, `ATC`, `CATE`, `ITE`, `Uplift`, `Counterfactual`, `ProbabilityOfCausation`, `SurvivalEffect`, `Policy`, `Scenario`, `Ramp`, `NetworkEffects`, `CampaignEffects`, `ABEffects`, `Structure`, `Query` |
| [Results](#results) | `Result`, `EffectResult`, `CATEResult`, `GraphResult`, `CounterfactualResult`, `Uncertainty`, `Diagnostics`, `Check`, `Status`, `Assumption`, `Provenance`, `check_no_leakage` |
| [Methods](#the-method-interface) | `CausalMethod`, `Estimator`, `Discoverer` |
| [Parallel execution](#parallel-execution) | `parallel_map`, `parallel_backend`, `set_backend`, `get_backend`, `SequentialBackend`, `JoblibBackend`, `SparkBackend`, `Backend` |
| [Errors and warnings](#errors-and-warnings) | `CausalFinderError`, `NotIdentified`, `LeakageError`, `GraphError`, `NotFittedError`, `CausalFinderWarning`, `AssumptionWarning`, `OverlapWarning` |
| [Other](#other) | `check_random_state`, `FactorialCampaign` |

All the examples below run as written (CI runs them), in order.

## Data: CausalData, VariableSpec, VarKind

A data frame plus what its columns mean. Roles (`treatment`, `outcome`,
`covariates`) are defaults the methods use; `unit` and `time` mark panels;
`network` attaches an adjacency matrix between rows.

```python
import numpy as np
import pandas as pd

import causal_finder as cf

rng = np.random.default_rng(0)
n = 1_000
frame = pd.DataFrame({
    "age": rng.normal(40, 10, n),
    "segment": rng.choice(["mass", "affluent"], n),
    "offer": rng.integers(0, 2, n),
})
frame["spend"] = 2.0 * frame["offer"] + 0.1 * frame["age"] + rng.normal(size=n)

data = cf.CausalData(frame, treatment="offer", outcome="spend", covariates=["age", "segment"])
print(data.kind("segment"), data.kind("offer"))       # inferred: categorical, binary
train, test = data.split(0.3, random_state=0)  # roles carry over
print(data.subset(frame["segment"] == "mass"))        # a row subset
print(data.with_roles(outcome="age", covariates=["segment"]))   # same data, other roles
print(data.with_columns({"log_age": np.log(frame["age"])}, covariates=["log_age", "segment"]))
for train_rows, test_rows in data.folds(k=5, random_state=0, stratify="offer"):
    pass                                       # index arrays for cross-fitting
```

Types are inferred (two values: binary; strings or pandas categories:
categorical; small non-negative integers: count; else continuous). Override
with `types={"col": "ordinal"}`. A time-to-event outcome is declared with a
`VariableSpec` that names its duration and event columns:

```python
# template: needs a frame (df) with months_observed and churned columns
tte = cf.VariableSpec("churn", "time_to_event", duration="months_observed", event="churned")
cf.CausalData(df, treatment="offer", outcome="churn", types={"churn": tte})
```

`VarKind` lists the kinds: `continuous`, `binary`, `categorical`, `ordinal`,
`count`, `time_to_event`.

Missing values in the treatment, outcome or adjustment set are refused by the
estimators rather than dropped silently.

## Graphs

Immutable graphs with typed edges. `DAG` refuses cycles; `PDAG` (for CPDAGs)
allows undirected edges `"--"`; `ADMG` allows bidirected edges `"<->"` for
hidden common causes; `Graph` is the general base.

```python
import causal_finder as cf

G = cf.DAG(["age", "segment", "offer", "spend"],
           [("age", "offer"), ("segment", "offer"), ("age", "spend"), ("offer", "spend")])
print(G.parents("spend"), G.children("age"), G.ancestors("spend"), G.descendants("offer"))
print(G.d_separated("segment", "spend", ["offer", "age"]))     # True
print(G.d_separated("segment", "spend", ["age"]))              # False: segment -> offer -> spend is open
print(G.topological_order())
print(G.to_cpdag())                                            # its Markov equivalence class
print(G.has_directed_path("age", "spend"))
print(G.adjacency_matrix())

A = cf.ADMG(["x", "y", "z"], [("x", "y"), ("y", "z"), ("x", "z", "<->")])   # x and z share a hidden cause
print(A.district("x"))

print(cf.DAG.from_parents({"spend": ["offer", "age"], "offer": ["age"]}))
print(G.latent_projection(["age"]))                            # what the graph looks like if age is hidden
```

`Edge(u, v, mark_u, mark_v)` is one edge with its end marks. `to_networkx()`
converts (needs networkx).

**`TimeGraph`** is a lagged structure: edges `(source, target, lag)`; lag-0
edges must be acyclic.

```python
import causal_finder as cf

TG = cf.TimeGraph(["x", "y"], [("x", "x", 1), ("x", "y", 0), ("y", "y", 1)])
print(TG.parents("y"), TG.max_lag)
print(TG.unroll(3))                 # the DAG over x_t, y_t for 3 steps
print(TG.summary_graph())
```

## Identification

Is the effect of a treatment on an outcome identified by the graph, and how?

```python
import causal_finder as cf

ident = cf.identify(G, "offer", "spend")
print(ident.strategy)                 # "backdoor"
print(ident.adjustment)               # the optimal adjustment set: {"age"}
print(ident.alternatives)             # other valid sets
print(cf.is_valid_adjustment(G, "offer", "spend", ["age"]))          # True
print(cf.is_valid_adjustment(G, "offer", "spend", []))               # False: age confounds

H = cf.DAG(["u", "t", "m", "y"], [("u", "t"), ("u", "y"), ("t", "m"), ("m", "y")])
print(cf.identify(H, "t", "y", hidden=["u"]).strategy)               # "frontdoor"
print(cf.is_frontdoor(H, "t", "y", ["m"]))
```

Estimators call `identify` for you when you pass `graph=` to `fit`; they
raise `NotIdentified` when no adjustment set exists (front-door estimation is
not implemented yet).

## Queries

A query is what you want to know. Methods have a default query; pass one to
be explicit.

| Query | Means | Answered by |
|---|---|---|
| `ATE(t, y, contrast=(a, b))` | `E[Y(a) - Y(b)]` | `estimation` |
| `ATT`, `ATC` | the same, among units in arm `a` / arm `b` | `estimation` |
| `CATE(t, y, (a, b), by=(...))` | effect given covariates | CATE learners |
| `Uplift(t, y, arms, control)` | CATE of every arm against a control | CATE learners |
| `ITE(t, y, (a, b))` | each unit's own effect | `ConformalITE`, `Truth` |
| `Counterfactual(do, outcome, units)` | unit outcomes under another action | `FittedSCM` |
| `ProbabilityOfCausation(t, y, (a, b), measure)` | PNS, PN or PS | `PNSBounds` |
| `SurvivalEffect(t, y, (a, b), horizon, measure)` | effect on time to event | survival estimators |
| `Policy(t, y, cost, budget_per_unit, max_share)` | best assignment rule | `DRPolicyLearner`, `PolicyTree` |
| `Scenario(name).at(step, var=value)` | interventions over time | `futures` |
| `NetworkEffects(t, y, saturation, baseline)` | direct, spillover, total, overall | `agents` |
| `CampaignEffects(outcome)` | campaign and model effects | `CampaignEstimator` |
| `ABEffects()` | effect of each variant on each metric | `ABTest` |
| `Structure()` | the causal graph | `discovery` |

```python
import causal_finder as cf

q = cf.ATE("offer", "spend", contrast=(1, 0))
print(cf.ATT("offer", "spend"), cf.Uplift("offer", "spend", arms=(1,), control=0))
plan = cf.Scenario("push").at(3, outreach=cf.Ramp(0.4, over=3)).at(12, outreach=None)
print(plan.variables())
```

`scope="sample"` (the default) targets the effect in these units;
`scope="superpopulation"` the population they came from.

## Results

Every method returns a `Result` (or a subclass) with the same parts:

```python
import causal_finder as cf

res = cf.estimation.AIPW(random_state=0).fit(data, graph=G).estimate(q)
print(res.estimate)                   # the answer
print(res.ci(0.95))                   # interval (from res.uncertainty)
print(res.diagnostics)                # Diagnostics: an ordered set of Check, by name
print(res.diagnostics.warnings())     # the checks that warned
print(res.diagnostics.to_frame())
print(res.assumptions)                # Assumption(name, testable, status, note)
print(res.provenance)                 # method, settings, seed, versions, rows fitted on, runtime
print(res.summary())
print(res.to_json())                  # everything, for logging
```

- `EffectResult`: a scalar effect.
- `CATEResult`: conditional effects, with `.predict(new_data)`.
- `GraphResult`: a learned graph, with `represents` and `edge_confidence`.
- `CounterfactualResult`: unit counterfactuals as points or `bounds`.
- `Uncertainty`: `se`, `kind` (`"analytic"`, `"bootstrap"`, ...), `draws`, `.ci(level)`.
- `Check(name, status, value, threshold, message)` with `Status` one of
  `pass`, `warn`, `fail`, `not_run`. A `warn` also raises an `AssumptionWarning`.
- `check_no_leakage(provenance, index)` raises `LeakageError` if rows overlap
  the rows a result was fitted on; use it in your own metrics.

```python
import causal_finder as cf

print(cf.check_no_leakage(res.provenance, test.frame.index, allow_in_sample=True))   # True: test rows were fitted on
```

## The method interface

Every discoverer, estimator and simulator subclasses `CausalMethod`
(`Estimator` or `Discoverer`) and follows scikit-learn conventions:
constructor arguments are settings, `fit(data, graph=None)` learns,
`estimate(query)` answers, `fit_estimate(data, query)` does both, and
`get_params` / `set_params` / `clone` work.

```python
import causal_finder as cf

print(cf.estimation.DifferenceInMeans().fit_estimate(data, q).estimate)
```

To add a method, subclass `Estimator` and implement `_fit(data, graph)`,
`_estimate(query)` and `_default_query()`.

## Parallel execution

`parallel_map(fn, items)` runs `fn` on every item on the current backend and
returns results in order. Coverage studies, bootstrap ensembles and
benchmarks use it, so changing the backend spreads them out without changing
results for the same seeds.

```python
import causal_finder as cf

print(cf.parallel_map(lambda x: x**2, [1, 2, 3]))          # sequential by default
with cf.parallel_backend("joblib", n_jobs=2):        # processes on this machine
    print(cf.parallel_map(abs, [-1, -2, -3]))
print(cf.get_backend())                                     # SequentialBackend()
previous = cf.set_backend("sequential")              # set until changed
```

`SparkBackend` (needs `pip install "causal-finder[spark]"` and Java 17+)
runs one Spark task per item on the active `SparkSession`, or a new local one:
`with cf.parallel_backend("spark"): ...`. Subclass `Backend` (implement `map`)
for another executor.

## Errors and warnings

| Raised | When |
|---|---|
| `NotIdentified` | the graph does not identify the query (no valid adjustment set, hidden confounding) |
| `LeakageError` | a unit-level metric was asked to score rows the model was fitted on |
| `GraphError` | a malformed graph (a cycle in a DAG, unknown nodes) |
| `NotFittedError` | `estimate` before `fit` |
| `AssumptionWarning` | a check warned (overlap, balance, nuisance fit, ...) |
| `OverlapWarning` | extreme propensities or weights |

All errors subclass `CausalFinderError`; all warnings `CausalFinderWarning`.

## Other

- `check_random_state(seed)`: a `numpy.random.Generator` from an int, a
  generator, a seed sequence or `None`.
- `FactorialCampaign`: the description of a 2 x 2 campaign test; see
  [experiments](../experiments/README.md).
