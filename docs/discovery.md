# Causal discovery in causal-finder

This page covers what each discoverer assumes, how it fails, how it compares
with the reference libraries, and where the benchmark numbers come from. The
design is in [design.md](design.md), Sections 4.1, 7 and 11 (Phase 2).

```python
import causal_finder as cf
from causal_finder.discovery import PC, GES, DirectLiNGAM, BootstrapEnsemble

ds = cf.simulate.simulate(cf.simulate.linear_gaussian_scm(cf.simulate.random_dag(8, random_state=0)), 5_000)
res = PC(alpha=0.01).fit(ds.data).estimate()
print(res.estimate)  # a PDAG: the Markov equivalence class
print(res.represents)  # "cpdag"
print(res.diagnostics)  # tests run, collider conflicts, ...
print(cf.evaluate.score(res, ds.truth))  # SHD, adjacency and arrowhead precision/recall

stable = BootstrapEnsemble(PC(alpha=0.01), n_bootstrap=100, random_state=0).fit(ds.data).estimate()
print(stable.edge_confidence)  # {(u, type, v): share of resamples}
```

## Methods

| Method | Returns | Data | Identifies the truth when | Main ways to fail |
|---|---|---|---|---|
| `PC` | CPDAG | continuous (Fisher-z), categorical (G-squared), mixed (regression LRT) | causal sufficiency, faithfulness, a CI test that suits the data | hidden confounders, near-cancelling paths, non-linear dependence, small samples |
| `GES` | CPDAG | continuous (BIC), categorical (BDeu), mixed (regression BIC) | causal sufficiency, a consistent score-equivalent score | as PC; with mixed data the score is not score equivalent |
| `Hybrid` | CPDAG | as GES and PC | both of the above | keeps an edge only if both agree, so it misses more weak edges |
| `DirectLiNGAM` | DAG | numeric | linear, independent non-Gaussian noise | Gaussian noise, non-linearity, hidden confounders |
| `ICALiNGAM` | DAG | numeric | as DirectLiNGAM | as DirectLiNGAM, plus ICA local optima |
| `NOTEARS` | DAG | numeric | a heuristic, with no identification guarantee | directions follow variances; slow and unstable on wide data |
| `VARLiNGAM` | TimeGraph | numeric series or panels | linear VAR, non-Gaussian noise, right lag length | as DirectLiNGAM, plus non-stationarity |
| `Granger` | TimeGraph | numeric series or panels | no hidden common causes, no effects within a step, long enough lag | within-step effects show up as spurious lagged edges |
| `BootstrapEnsemble` | as its base | as its base | as its base | edge frequencies are stability, not probability of being right |

Every result lists its assumptions in `res.assumptions` and its checks in
`res.diagnostics`. A single run has no uncertainty (`res.uncertainty is None`,
with a diagnostic that says so); wrap the method in `BootstrapEnsemble` for
edge frequencies.

**Choosing.** With Gaussian-looking continuous data, the equivalence class is
all the data can give: use PC or GES and expect undirected edges. With
non-Gaussian noise and linear relations, DirectLiNGAM can orient every edge.
With mixed types, PC with `ci_test="auto"` (the regression LRT) is the most
direct; GES's mixed score works but is not score equivalent. Use background
knowledge (`tiers`, `required`, `forbidden`) whenever you have it: it settles
what the data cannot, such as that an outcome is not a cause.

## Data types

`CausalData` types decide the defaults. Binary, categorical and ordinal
columns are coded as categories; counts are treated as numbers.

- `ci_test="auto"`: Fisher-z if every column is numeric, G-squared if every
  column is categorical, the mixed regression LRT otherwise.
- `score="auto"`: Gaussian BIC, BDeu, or the mixed regression BIC.
- The linear methods (LiNGAM family, NOTEARS) refuse unordered categorical
  columns with more than two levels, because their codes have no order.

## Background knowledge

`tiers={var: tier}` (no edge from a later tier to an earlier one),
`required=[(a, b), ...]` and `forbidden=[(a, b), ...]` are accepted by PC,
GES, Hybrid and DirectLiNGAM. NOTEARS accepts tiers and forbidden edges;
ICA-LiNGAM accepts forbidden edges. Contradictory knowledge raises an error.
For PC, an adjacency removed by knowledge has no separating set, so no
collider is read from it.

## Failure modes

Each is pinned by a test in `tests/test_discovery_failure_modes.py`, so a
change in behaviour is caught.

1. **Gaussian noise for LiNGAM.** With Gaussian noise the direction of every
   edge is unidentified. On standardised, shuffled data DirectLiNGAM's
   arrows are then right about as often as chance, against 95%+ with uniform
   noise. The `noise_gaussianity` diagnostic (Jarque-Bera on the residuals)
   warns every time this happened in the test and never with uniform noise.
2. **Hidden confounders for PC and GES.** `x <- h -> y` with `h` unmeasured
   makes `x` and `y` look directly connected, and nothing in the data can say
   otherwise. The truth's ADMG (`ds.truth.admg`) shows `x <-> y`. FCI, which
   would mark such edges as possibly confounded, is not in Phase 2 (open
   question 2 in the design).
3. **Non-linearity for linear methods.** `y = x**2` with symmetric `x` has no
   linear association, so Fisher-z, the regression LRT, and BIC all miss the
   edge. Kernel CI tests would catch it and are a later addition.
4. **Variance ordering in NOTEARS.** On raw data NOTEARS tends to put
   low-variance variables first. Multiplying one column by 10 flips its
   answer on a two-variable chain, while PC's class is unchanged. Simulated
   benchmarks that do not standardise reward this shortcut (Reisach, Seiler
   and Weichwald, 2021); ours standardise and also report NOTEARS on raw data.
5. **Within-step effects for Granger.** `x(t-1) -> y(t) -> z(t)` looks like
   `x(t-1) -> z(t)` to lagged regressions. VAR-LiNGAM, which models the
   within-step graph, recovers it.
6. **Small samples.** With weak effects and few rows, PC misses edges (low
   recall) rather than inventing them (precision stays high).

Other limits to know:

- PC's orientations depend on single tests; one wrong independence can flip
  or block a collider. Conflicting colliders are left undirected and counted
  in the `collider_conflicts` diagnostic. `collider_rule="conservative"` or
  `"majority"` uses every separating set instead of the first one found.
- The mixed regression BIC is not score equivalent, so GES orientations on
  mixed data are heuristic (a `score_equivalence` diagnostic says so).
- G-squared needs enough rows per cell; sparse tables lose power.
- NOTEARS is a non-convex heuristic and can take minutes on 20 variables; it
  reports a `convergence` diagnostic.

## Reference comparisons

`tests/test_reference_discovery.py` (marker `reference`, run in CI's
slow-and-reference job):

| causal-finder | Reference | Result |
|---|---|---|
| `GES` | causal-learn `ges`, BIC | identical CPDAGs on every case |
| `PC` | causal-learn `pc`, Fisher-z, stable, `uc_rule=0` | identical skeletons on every case; identical graphs on 12 of 20 random 7-node graphs; where they differ, ours is closer to the truth every time |
| `DirectLiNGAM` | lingam `DirectLiNGAM` | same causal order, same adjacency, weights within 1e-6 |
| `ICALiNGAM` | lingam `ICALiNGAM`, same FastICA seed | same causal order, same adjacency, weights within 1e-6 |
| `VARLiNGAM` | lingam `VARLiNGAM`, `criterion=None` | same order and lag-0 and lag-1 adjacency |
| `Granger` (bivariate) | statsmodels `grangercausalitytests` | identical F-statistics, p-values and degrees of freedom |
| `GSquared` (PC's categorical test) | causal-learn `gsq` | identical p-values |
| `NOTEARS` | none | gcastle needs PyTorch even for linear NOTEARS and the authors' code is not on PyPI; held to known truth and the benchmark instead |

**Where PC and causal-learn disagree.** causal-learn's stable PC tests every
conditioning set of a level and keeps the union of all sets that separated a
pair. One spurious independence that includes a collider then vetoes the
collider and, through Meek's rules, can orient other edges the wrong way.
causal-finder keeps the first separating set (causalsim's audited rule) and
drops conflicting colliders. On the 8 differing graphs out of 20, the known
truth sided with causal-finder each time (SHD to the true class lower, never
higher). The test asserts "never further from the truth", not equality.

## Benchmarks

- [`benchmarks/results/known_answers.md`](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/known_answers.md):
  causalsim's audited known-answer benchmark, rerun with the same data and
  grading. No number is worse than causalsim 0.7.0's.
- [`benchmarks/results/discovery.md`](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/discovery.md):
  SHD, adjacency and arrowhead precision/recall and runtime over graph size
  (5, 10, 20), sample size (500, 2,000, 10,000), noise (Gaussian, uniform) and
  variable types (continuous, mixed, categorical), plus time series.

Rerun them with `python benchmarks/known_answers.py` and
`python benchmarks/discovery.py` (about an hour on 4 cores, most of it NOTEARS).

What the grid shows (5 seeds per cell; "SHD" against what each method claims
to recover):

- **Gaussian noise.** PC and GES recover the equivalence class well and
  improve with n (20 variables, n = 10,000: SHD 2.0 and 1.2 for about 17
  true edges). The LiNGAM methods cannot orient Gaussian data and score SHD
  20 to 30 at 20 variables, as theory says; their `noise_gaussianity`
  diagnostic warns.
- **Uniform noise.** DirectLiNGAM and ICA-LiNGAM recover the full DAG almost
  exactly from n = 2,000 (SHD 0 to 0.2 at 20 variables), which no
  equivalence-class method can do.
- **NOTEARS** on standardised data reaches SHD 13 to 14 at 20 variables; on
  the raw simulated data it is nearly perfect. The difference is the variance
  shortcut (failure mode 4), not skill. It is also the slowest method by far
  (20 to 120 seconds per fit).
- **Categorical data.** Adjacencies are precise (precision 0.95 to 1.00), but
  orientations are weak at small n: PC's arrowhead precision is 0.04 at 10
  variables and n = 500, 0.59 at n = 10,000. Dependence fades along chains of
  categorical variables, so a marginal test can wrongly separate the ends of
  a chain and make the middle look like a collider. GES with BDeu orients
  fewer edges but more of them correctly. causal-learn's PC with the same
  G-squared test (identical p-values) does no better on the same data.
- **Mixed data.** GES with the regression BIC orients better than PC with the
  regression LRT (arrowhead precision 0.93 against 0.54 at 10 variables,
  n = 2,000) but takes about 10 times longer.
- **Time series.** Without within-step effects, Granger and VAR-LiNGAM are
  both exact. With one, Granger is never exactly right (one missing, one extra
  edge on average) and VAR-LiNGAM still is.
