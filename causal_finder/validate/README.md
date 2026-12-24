# `causal_finder.validate`: check whether an estimate can be trusted

Five kinds of check:

| Question | Tools |
|---|---|
| How strong would a hidden confounder have to be to change the conclusion? | [`linear_sensitivity`](#linear_sensitivity), [`AIPW.sensitivity` / `DML.sensitivity`](#general-bounds-for-aipw-and-dml), [`e_value`](#e_value) |
| Does the estimator find effects where there are none, or hinge on a few rows? | [`refute`](#refute) and the four refuters |
| Do treated and control units overlap, and are covariates balanced? | [`overlap_checks`](#overlap-and-balance), [`overlap_weights`](#overlap-and-balance), [`effective_sample_size`](#overlap-and-balance), [`standardized_mean_differences`](#overlap-and-balance), [`balance_check`](#overlap-and-balance) |
| Do the intervals cover the truth as often as they claim? | [`coverage_study`](#coverage_study), [`binomial_band`](#binomial_band) |
| Which of many tested effects are findings, and which are luck? | [`adjust`](#adjust) |

The estimators already run the overlap and balance checks and put them in
`result.diagnostics`; the functions here are for your own estimators and for
reading those checks. The longer guide is
[docs/sensitivity.md](../../docs/sensitivity.md).

All the examples below run as written (CI runs them). They use the
synthetic `churn` world: churn is a customer leaving the bank, the treatment
`offer` is a retention offer, and `churned_6m` is 1 if the customer left
within 6 months (see [simulate/README.md](../simulate/README.md#churn)). They
share this setup:

```python
import numpy as np

import causal_finder as cf
from causal_finder import validate
from causal_finder.estimation import AIPW

ds = cf.simulate.worlds.churn(n=4_000, random_state=0)
q = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))
est = AIPW(random_state=0).fit(ds.data, graph=ds.graph)
res = est.estimate(q)
```

---

## Sensitivity analysis

None of these can tell you whether a hidden confounder exists. They tell you
how strong one would have to be, so you can judge whether that is plausible,
for example by comparing it with the strongest covariate you did measure.

### linear_sensitivity

Cinelli-Hazlett sensitivity of the treatment coefficient in an OLS of
`outcome ~ treatment + covariates`.

```python
from causal_finder import validate

s = validate.linear_sensitivity(ds.data, contrast=("fee_waiver", "none"), benchmarks=["engagement"])
print(s.summary())
print(s.robustness_value)        # partial R-squared a confounder needs with both treatment and outcome to explain the effect away
print(s.scenarios)               # adjusted estimates for confounders 1, 2, 3 times as strong as "engagement"
```

- **Options:** `contrast`, `covariates` or `graph`, `benchmarks`, `kd` and
  `ky` (multipliers of the benchmark's strength), `r2dz_x` and `r2yz_dx`
  (strengths given directly), `q` (share of the estimate to explain away),
  `alpha`.
- **Fails when:** effects vary across units or the outcome is non-linear. It
  describes the OLS coefficient, which is then a variance-weighted average of
  effects, not the ATE. Use the general bounds below.

The pieces it uses are public too: `robustness_value(t, dof, q, alpha)` and
`ovb_bias(se, dof, r2dz_x, r2yz_dx)`.

```python
from causal_finder import validate

print(validate.robustness_value(t=5.0, dof=1_000))               # from a t-statistic alone
print(validate.ovb_bias(se=0.01, dof=1_000, r2dz_x=0.05, r2yz_dx=0.05))   # largest change in the coefficient
```

### General bounds for AIPW and DML

Bounds on a doubly robust or partially linear estimate with any nuisance
models (Chernozhukov et al., 2022). Call it on the fitted estimator:

```python
s = est.sensitivity(q, cf_y=0.03, cf_d=0.03, benchmarks=["engagement"], data=ds.data)
print(s.summary())
print(s.scenarios)               # estimate_lower, estimate_upper and confidence bounds for each scenario
print(s.checks)                  # benchmarked_confounding warns if a confounder as strong as a benchmark flips the sign
```

`cf_y` is the share of the outcome's residual variance the confounder would
explain, `cf_d` (roughly) the share of the treatment's residual variation,
`rho` the correlation between the two (1 is the worst case). Lists give
several scenarios.

Underneath it are `omitted_variable_bounds(elements, cf_y, cf_d, rho)`,
`benchmark_strength(long, short, var_y)` and `confounding_strength(cf_y, cf_d,
rho)`, which work on `ScoreElements`: an estimate, its influence function and
the unit-level terms of the outcome's residual variance and the Riesz
representer's second moment. Use them to add the bounds to your own doubly
robust estimator:

```python
import numpy as np
from causal_finder import validate
from causal_finder.estimation import aipw_score

rng = np.random.default_rng(0)
n = 2_000
x, t = rng.normal(size=n), rng.integers(0, 2, n)
y = 1.0 * t + x + rng.normal(size=n)
mu1, mu0, e1 = x + 1.0, x, np.full(n, 0.5)
theta, psi = aipw_score(y, t == 1, t == 0, mu1, mu0, e1, 1 - e1, "all")
riesz = t / e1 - (1 - t) / (1 - e1)
elements = [validate.ScoreElements(theta, psi, (y - np.where(t == 1, mu1, mu0)) ** 2, riesz**2)]
print(validate.omitted_variable_bounds(elements, cf_y=[0.01, 0.05], cf_d=[0.01, 0.05]).scenarios)
print(validate.confounding_strength(0.05, 0.05))        # multiplier of sqrt(sigma^2 nu^2) in the bias bound
```

- **Fails when:** overlap is poor: `nu^2` is then large and the bounds wide.
  The verdict is only as good as your judgement of which strengths are
  plausible.

### e_value

The minimum risk ratio a hidden confounder would need with both treatment and
outcome to explain the estimate away (VanderWeele and Ding, 2017). Needs no
model of the confounder.

```python
from causal_finder import validate

base = ds.data.frame.query("offer == 'none'")["churned_6m"].mean()
print(validate.e_value(res, kind="risk_difference", baseline=base))  # e_value, e_value_ci
print(validate.e_value(0.7, ci=(0.6, 0.85)))                         # from a risk ratio and its interval
```

- **Options:** `kind` is `"rr"`, `"or"`, `"hr"` (with `rare=`), `"smd"`,
  `"mean_difference"` (with `sd=`) or `"risk_difference"` (with `baseline=`).
- **Fails when:** the conversion is approximate (every kind except `"rr"`).

`Sensitivity` is the result type of all three analyses: `estimate`, `se`,
`robustness_value`, `robustness_value_alpha`, `scenarios`, `stats`, `checks`
and `.summary()`.

---

## Refutation tests

Each refuter refits a clone of the estimator on altered data and checks that
the answer changes the way it should. A correct estimator passes all four on a
known world.

| Refuter | Changes | Expect | Catches |
|---|---|---|---|
| `placebo_treatment` | permutes the treatment | estimates centre on zero | effects found where none exist |
| `placebo_outcome` | permutes the outcome | estimates centre on zero | the same, from the outcome side |
| `random_common_cause` | adds an independent normal covariate | the estimate barely moves | dependence on irrelevant inputs |
| `data_subset` | refits on 80% subsets | estimates centre on the original | results that hinge on a few rows |

### refute

Runs several refuters; returns one `Refutation` per test.

```python
from causal_finder import validate
from causal_finder.estimation import AIPW

out = validate.refute(AIPW(random_state=0), ds.data, q, graph=ds.graph, n_sims=5, random_state=0)
for r in out:
    print(r.summary())
```

### The four refuters one at a time

```python
from causal_finder import validate
from causal_finder.estimation import AIPW

r = validate.placebo_treatment(AIPW(random_state=0), ds.data, q, n_sims=5, random_state=0)
print(r.original, r.estimates, r.check.status)    # original estimate, placebo estimates, pass or warn
print(validate.placebo_outcome(AIPW(random_state=0), ds.data, q, n_sims=5, random_state=0))
print(validate.random_common_cause(AIPW(random_state=0), ds.data, q, n_sims=3, random_state=0))
print(validate.data_subset(AIPW(random_state=0), ds.data, q, fraction=0.8, n_sims=5, random_state=0))
```

- **Fails when:** you want them to detect an unmeasured confounder. They
  cannot: permuting the treatment removes the confounding with the effect.
  Use sensitivity analysis for that. Few refits (`n_sims`) make borderline
  results noisy.

---

## Overlap and balance

```python
import numpy as np
from causal_finder.validate import (
    balance_check, effective_sample_size, overlap_checks, standardized_mean_differences,
)

f = ds.data.frame
X = f[["tenure", "log_balance", "engagement"]].to_numpy()
in_a, in_b = (f["offer"] == "fee_waiver").to_numpy(), (f["offer"] == "none").to_numpy()

smd = standardized_mean_differences(X, ["tenure", "log_balance", "engagement"], in_a, in_b)
print(balance_check(smd, weighted=False))          # warns if any |SMD| > 0.1

e = 1 / (1 + np.exp(-f["engagement"].to_numpy()))   # some propensity model's P(fee_waiver)
print(overlap_checks(e, 1 - e, in_a, in_b))                # overlap and effective-sample-size checks
print(effective_sample_size(1 / e[in_a]))                  # Kish ESS of the arm's weights

from causal_finder.validate import overlap_population_check, overlap_weights

h = overlap_weights(e, 1 - e)                              # e (1 - e), in [0, 1/4]
print(overlap_population_check(X, ["tenure", "log_balance", "engagement"], h))   # who the ATO is about
```

- `standardized_mean_differences(X, names, in_a, in_b, w_a=None, w_b=None)`:
  `(mean_a - mean_b) / sqrt((var_a + var_b) / 2)` per column, optionally
  weighted.
- `balance_check(smd)`: a `Check` that warns when any absolute SMD exceeds 0.1.
- `overlap_checks(e_a, e_b, in_a, in_b, population)`: warns when more than 5%
  of target units have a propensity below 0.05 for an arm they are compared
  with, and when the effective sample size is below 25% of the arm. With
  `population="overlap"` it reports extreme propensities without warning,
  since overlap weights are bounded.
- `overlap_weights(e_a, e_b)`: `e_a e_b / (e_a + e_b)`, the weights of the
  overlap-weighted effect (`e (1 - e)` for two arms).
- `overlap_population_check(X, names, h)`: covariate means under weights `h`
  against the whole sample; informational, never warns.
- `effective_sample_size(weights)`: `(sum w)^2 / sum w^2`.

---

## Coverage studies

### coverage_study

Simulates fresh data many times, fits, and records how often the interval
covers the truth, with bias, RMSE and the ratio of the reported standard error
to the actual spread. This is how every estimator in the library is checked.

```python
import causal_finder as cf
from causal_finder import validate

study = validate.coverage_study(
    make_data=lambda seed: cf.simulate.worlds.churn(n=2_000, randomized=True, random_state=seed),
    make_method=lambda: cf.estimation.DifferenceInMeans(),
    query=q,
    n_reps=20,                     # use 500 or more for a real check
)
print(study.summary())                    # coverage, its binomial band, bias, RMSE, se / sd
print(study.frame.head())                 # one row per replicate
```

It returns a `CoverageStudy`: `frame` (one row per replicate), `level`,
`query` and `summary()`.

- **Options:** `truth` (`"superpopulation"`, `"sample"` or a number),
  `level`, `n_jobs`, `fit_kwargs` (for example `{"graph": G}`), `seed`.
  Replicates run on the current backend, so `cf.parallel_backend("spark")`
  spreads them over a cluster.

### binomial_band

The coverage rates consistent with the nominal level over `n_reps`
replicates: a coverage outside it is a real problem, not noise.

```python
from causal_finder import validate

print(validate.binomial_band(500, level=0.95))    # about (0.924, 0.974)
```

---

## Many tests at once

### adjust

With 10 independent tests at 5% and no effect anywhere, at least one looks like
a finding 40% of the time. `adjust` returns p-values that allow for that: an
effect is a finding at 5% when its adjusted p-value is at most 0.05.

```python
import pandas as pd

from causal_finder import validate

p = pd.Series({"converted": 0.004, "fees": 0.03, "visits": 0.04, "complaints": 0.6})
print(validate.adjust(p, "holm"))    # converted 0.016, fees 0.09, visits 0.09, complaints 0.6
print(validate.adjust(p, "bh"))      # converted 0.016, fees 0.053, visits 0.053, complaints 0.6
```

- `"holm"`: limits the chance of **any** false finding. For the few effects a
  decision rests on. `"bonferroni"` is simpler and never finds more.
- `"bh"` (Benjamini-Hochberg): limits the average **share** of false findings
  among those reported. For exploring many effects. Finds more than Holm.
- `"by"` (Benjamini-Yekutieli): the same for any dependence between the tests,
  at a cost in power. `"bh"` assumes they are independent or positively related.
- **Assumes:** you pass every test you ran, not only the promising ones, and
  each p-value is valid on its own.
- A missing p-value stays missing but still counts as a test.

`experiments.ABTest` already does this for its metrics and segments.
