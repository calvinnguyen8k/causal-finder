# `causal_finder.discovery`: learn a causal graph from data

Every discoverer works the same way:

```text
Method(options).fit(causal_data).estimate()  ->  GraphResult
```

The result's `estimate` is the learned graph, `represents` says what kind of
graph it is (`"cpdag"`, `"dag"` or `"time"`), `assumptions` lists what the
answer rests on, and `diagnostics` holds the checks that were run. Score it
against a known graph with `cf.evaluate.score(result, truth)`.

All the examples below run as written (CI runs them). They share this setup:

```python
import causal_finder as cf
from causal_finder.discovery import (
    GES, NOTEARS, PC, BootstrapEnsemble, DirectLiNGAM, Granger, Hybrid, ICALiNGAM, VARLiNGAM,
)

# a random 6-node graph and a linear world on it; the true graph is known
dag = cf.simulate.random_dag(6, expected_degree=2.0, random_state=0)
gauss = cf.simulate.simulate(cf.simulate.linear_gaussian_scm(dag, random_state=0), 3_000, random_state=0)
uniform = cf.simulate.simulate(
    cf.simulate.linear_gaussian_scm(dag, noise="uniform", random_state=0), 3_000, random_state=0
)
```

| Method | Returns | Use it when |
|---|---|---|
| [`PC`](#pc) | CPDAG | the default; any data type, through the right independence test |
| [`GES`](#ges) | CPDAG | you prefer a score-based search; often orients mixed data better |
| [`Hybrid`](#hybrid) | CPDAG | you want only edges that both GES and PC support |
| [`DirectLiNGAM`](#directlingam) | DAG | relations are linear and the noise is not Gaussian |
| [`ICALiNGAM`](#icalingam) | DAG | as DirectLiNGAM, the original ICA version |
| [`NOTEARS`](#notears) | DAG | a continuous-optimisation baseline (heuristic) |
| [`VARLiNGAM`](#varlingam) | TimeGraph | time series or panels, with within-step effects |
| [`Granger`](#granger) | TimeGraph | time series or panels, lagged effects only |
| [`BootstrapEnsemble`](#bootstrapensemble) | as its base | you want edge frequencies over resamples |

All of them assume **no hidden common causes** of the measured variables. If
one exists, the methods draw a direct edge where there is none. The longer
guide, with benchmarks and reference comparisons, is
[docs/discovery.md](../../docs/discovery.md).

## PC

PC-stable: removes edges between variables that a conditional independence
test finds independent, then orients colliders and applies Meek's rules.

```python
import causal_finder as cf
from causal_finder.discovery import PC

res = PC(alpha=0.01).fit(gauss.data).estimate()
print(res.estimate)                       # a PDAG: undirected edges are the ones the data cannot orient
print(res.represents)                     # "cpdag"
print(res.diagnostics)                    # tests run, collider conflicts, ...
print(cf.evaluate.score(res, gauss.truth))  # SHD, adjacency and arrowhead precision/recall
```

- **Options:** `alpha` (test level), `ci_test` (`"auto"`, `"fisherz"` for
  numeric, `"gsq"` for categorical, `"mixed"` for both; `"auto"` picks by
  column types), `max_cond_size`, `collider_rule` (`"majority"`, the
  default, `"conservative"` or `"standard"`; see
  [the benchmark](../../benchmarks/results/pc_collider_rules.md)), `variables`, and background knowledge
  (`tiers`, `required`, `forbidden`, see [below](#background-knowledge)).
- **Assumes:** no hidden common causes, faithfulness, acyclicity, and a test
  that suits the data (Fisher-z means linear Gaussian relations).
- **Fails when:** there are hidden confounders, paths nearly cancel, the
  dependence is non-linear (Fisher-z misses `y = x**2`), or samples are small
  (it then misses edges rather than inventing them). The default rule reads a
  collider from every separating set, so one wrong test rarely flips it;
  conflicting colliders are left undirected and counted.

## GES

Greedy equivalence search: adds, then removes, edges while a score improves.

```python
from causal_finder.discovery import GES

res = GES().fit(gauss.data).estimate()
print(res.estimate)
```

- **Options:** `score` (`"auto"`, `"bic"`, `"bdeu"` for categorical,
  `"mixed_bic"`), `penalty` (larger means sparser), `max_parents`, background
  knowledge.
- **Assumes:** no hidden common causes and a consistent score that gives
  equivalent graphs the same value (BIC, BDeu).
- **Fails when:** as PC. With mixed data the regression BIC is not score
  equivalent, so orientations are heuristic (a `score_equivalence` diagnostic
  says so). Slower than PC on wide data.

## Hybrid

GES first, then every edge that PC's tests separate is removed.

```python
from causal_finder.discovery import Hybrid

res = Hybrid(alpha=0.01).fit(gauss.data).estimate()
```

- **Options:** those of GES and PC together.
- **Assumes:** both GES's and PC's assumptions.
- **Fails when:** effects are weak: keeping an edge needs both methods to
  agree, so it misses more weak edges than either.

## DirectLiNGAM

Finds a full causal order, then prunes, when the relations are linear and the
noise is non-Gaussian. Can orient every edge, which no CPDAG method can.

```python
from causal_finder.discovery import DirectLiNGAM

res = DirectLiNGAM().fit(uniform.data).estimate()
print(res.estimate)                         # a DAG with every edge oriented
print(res.diagnostics["noise_gaussianity"]) # warns if residuals look Gaussian
```

- **Options:** `prune` (`"adaptive_lasso"`), `alpha`, background knowledge.
- **Assumes:** linear relations, independent non-Gaussian noise, no hidden
  common causes. Numeric data (binary columns are fine; unordered categorical
  columns with more than two levels are refused).
- **Fails when:** the noise is Gaussian (directions are then a coin toss; the
  `noise_gaussianity` diagnostic warns), relations are non-linear, or a
  confounder is hidden.

## ICALiNGAM

The original LiNGAM, by independent component analysis.

```python
from causal_finder.discovery import ICALiNGAM

res = ICALiNGAM(random_state=0).fit(uniform.data).estimate()
```

- **Options:** `prune`, `alpha`, `max_iter`, `random_state`, `forbidden`.
- **Assumes:** as DirectLiNGAM.
- **Fails when:** as DirectLiNGAM, plus FastICA can stop at a local optimum.
  Prefer DirectLiNGAM unless you need to match the ICA version.

## NOTEARS

Linear NOTEARS: least squares with a smooth acyclicity constraint.

```python
from causal_finder.discovery import NOTEARS

res = NOTEARS(standardize=True, w_threshold=0.3).fit(gauss.data).estimate()
print(res.diagnostics["convergence"])
```

- **Options:** `lambda1` (L1 penalty), `w_threshold` (drop smaller weights),
  `standardize`, `max_iter`, `tiers`, `forbidden`.
- **Assumes:** nothing that identifies the graph; it is a heuristic.
- **Fails when:** variables have different scales. On raw data it tends to put
  low-variance variables first, so its directions follow the variances, not
  the causes (multiply one column by 10 and the answer can flip). Pass
  `standardize=True` to remove that shortcut. Slow on 20+ variables.

## VARLiNGAM

VAR model plus LiNGAM on its residuals: lagged and within-step effects for
series or panels. The data needs `unit=` and `time=` roles.

```python
import causal_finder as cf
from causal_finder.discovery import VARLiNGAM
from causal_finder.simulate.mechanisms import Laplace, Linear

world = cf.simulate.TemporalSCM(
    {
        "x": Linear({"x[t-1]": 0.5}, noise=Laplace()),
        "y": Linear({"x": 0.7, "y[t-1]": 0.4}, noise=Laplace()),        # x(t) -> y(t), within the step
        "z": Linear({"y[t-1]": 0.6, "z[t-1]": 0.3}, noise=Laplace()),
    },
    init={"x": 0.0, "y": 0.0, "z": 0.0},
)
panel = world.simulate(n=200, n_steps=30, random_state=0)
series = cf.CausalData(panel.frame, unit="unit", time="time")

res = VARLiNGAM(lags=1).fit(series).estimate()
print(res.estimate)          # a TimeGraph: (source, target, lag) edges
print(res.estimate == world.graph)
```

- **Options:** `lags`, `prune`, `alpha`, `variables`.
- **Assumes:** a linear stationary VAR with non-Gaussian noise and the right
  lag length; no hidden common causes.
- **Fails when:** as DirectLiNGAM, plus non-stationarity or too few lags.

## Granger

F-tests of whether a variable's past improves the prediction of another,
given the other variables' past.

```python
from causal_finder.discovery import Granger

res = Granger(lags=1, alpha=0.01).fit(series).estimate()
print(res.estimate)          # lagged edges only
```

- **Options:** `lags`, `alpha`, `conditional` (condition on all other
  variables' past), `include_self`, `variables`.
- **Assumes:** no hidden common causes, no effects within a time step, enough
  lags.
- **Fails when:** there are within-step effects. In the world above it cannot
  see `x(t) -> y(t)` and reports `x(t-1) -> y(t)` instead (because `x` is
  autocorrelated); VARLiNGAM recovers the true graph from the same data.

## BootstrapEnsemble

Refits any discoverer on resamples and keeps edges found often enough. A single
run has no uncertainty; this gives edge frequencies.

```python
from causal_finder.discovery import BootstrapEnsemble, PC

stable = BootstrapEnsemble(PC(alpha=0.01), n_bootstrap=20, random_state=0).fit(gauss.data).estimate()
print(stable.edge_confidence)   # {(u, edge type, v): share of resamples}
print(stable.estimate)          # edges found in at least `threshold` (default 0.5) of resamples
```

- **Options:** `base`, `n_bootstrap`, `threshold`, `random_state`.
- **Assumes / fails:** as its base method. Edge frequencies measure stability,
  not the probability that an edge is right: a method that is wrong in the same
  way every time is stable.

## Background knowledge

`tiers={var: tier}` (no edge from a later tier to an earlier one),
`required=[(a, b)]` and `forbidden=[(a, b)]` are accepted by PC, GES, Hybrid
and DirectLiNGAM. NOTEARS accepts `tiers` and `forbidden`; ICALiNGAM accepts
`forbidden`. Contradictory knowledge raises an error.

```python
from causal_finder.discovery import PC

# x5 is an outcome: nothing points out of it
tiers = {v: (1 if v == "x5" else 0) for v in gauss.data.frame.columns}
res = PC(alpha=0.01, tiers=tiers).fit(gauss.data).estimate()
```

`Knowledge` is the object these options build; you rarely need it directly.

## Independence tests and scores

The tests and scores behind PC and GES are chosen by name:

| Name | Class | For |
|---|---|---|
| `ci_test="fisherz"` | `FisherZ` | numeric data, linear Gaussian relations |
| `ci_test="gsq"` | `GSquared` | categorical data (needs enough rows per cell) |
| `ci_test="mixed"` | `MixedLRT` | numeric and categorical columns together |
| `score="bic"` | `GaussianBIC` | numeric data |
| `score="bdeu"` | `BDeu` | categorical data |
| `score="mixed_bic"` | `MixedBIC` | mixed data (not score equivalent) |

`"auto"` (the default) picks from the column types declared in `CausalData`.
To use your own test or score, subclass `CITest` (implement `_pvalue`) or
`Score` (implement `local`) and pass the class.

```python
import causal_finder as cf
from causal_finder.discovery import GES, PC

mixed = cf.simulate.simulate(
    cf.simulate.random_scm(dag, kinds={"binary": 0.3, "continuous": 0.7}, random_state=0), 3_000, random_state=0
)
print(PC(alpha=0.01, ci_test="mixed").fit(mixed.data).estimate())
print(GES(score="mixed_bic").fit(mixed.data).estimate())
```
