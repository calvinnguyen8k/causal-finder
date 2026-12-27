# `causal_finder.estimation`: measure the effect of a treatment

Every estimator works the same way:

```text
Estimator(options).fit(causal_data, graph=None).estimate(query)  ->  Result
```

The query says what you want (`cf.ATE`, `cf.ATT`, `cf.ATC`, `cf.Uplift`,
`cf.CATE`, `cf.SurvivalEffect`). The result carries the `estimate`, an
interval (`res.ci(0.95)`), `diagnostics` (overlap, balance, nuisance fit, ...)
and the `assumptions` it rests on. `print(res.summary())` shows all of it.

**Which covariates are adjusted for.** Pass `graph=` to `fit` and the
adjustment set is chosen from the graph (`fit` raises `NotIdentified` when no
valid set exists). Otherwise it is `covariates=` if given, else the data's
declared covariates.

All the examples below run as written (CI runs them). They use the
synthetic `churn` world: churn is a customer leaving the bank, the treatment
`offer` is a retention offer (`none`, `fee_waiver` or `rate_bump`) targeted
on customer traits, and `churned_6m` is 1 if the customer left within 6
months. The uplift examples use the `nba_nbo` (next best offer) world, where
each customer gets one of three product offers or none and `converted` is 1
if they took up a product. Both are described in
[simulate/README.md](../simulate/README.md#ready-made-worlds). They share this setup:

```python
import numpy as np
import pandas as pd

import causal_finder as cf
from causal_finder.estimation import (
    AIPW, DML, IPW, DRLearner, DifferenceInMeans, KaplanMeierEffect, RegressionAdjustment, RLearner,
    SLearner, SurvivalAIPW, SurvivalIPW, TLearner, TwoStageLS, Wald, XLearner, cate_calibration,
)

ds = cf.simulate.worlds.churn(n=4_000, random_state=0)       # offers are targeted: confounded
q = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))
true_effect = ds.truth.answer(q)                               # known, because the data is simulated
```

| Question | Estimators |
|---|---|
| Average effect, randomised data | [`DifferenceInMeans`](#differenceinmeans), [`RegressionAdjustment`](#regressionadjustment) |
| Average effect, observational data | [`AIPW`](#aipw) (recommended), [`DML`](#dml), [`IPW`](#ipw) |
| Effect of a continuous treatment (dose, price) | [`DML(model="plr")`](#dml) |
| Who benefits most (uplift, CATE) | [`DRLearner`](#drlearner), [`XLearner`](#xlearner), [`RLearner`](#rlearner), [`TLearner`](#tlearner), [`SLearner`](#slearner) |
| Is a CATE model any good? | [`cate_calibration`](#cate_calibration) |
| Time to churn with censoring | [`SurvivalAIPW`](#survivalaipw), [`SurvivalIPW`](#survivalipw), [`KaplanMeierEffect`](#kaplanmeiereffect) |
| Hidden confounding, but a valid instrument | [`TwoStageLS`](#twostagels), [`Wald`](#wald) |

Every estimator except `DifferenceInMeans` assumes **no unmeasured confounding
given the adjustment set**, which no data can confirm. Check how much hidden
confounding would change your answer with [`est.sensitivity`](#sensitivity)
and the tools in [`validate`](../validate/README.md). Longer guides:
[docs/estimation.md](../../docs/estimation.md),
[docs/uplift.md](../../docs/uplift.md),
[docs/survival.md](../../docs/survival.md).

---

## Average effects (ATE, ATT, ATC, ATO)

All five handle any number of arms, and one fitted estimator answers every
contrast and population without refitting.

### DifferenceInMeans

Mean outcome in one arm minus another, with Neyman's standard error.

```python
import causal_finder as cf
from causal_finder.estimation import DifferenceInMeans

rct = cf.simulate.worlds.churn(n=4_000, randomized=True, random_state=1)
res = DifferenceInMeans().fit(rct.data).estimate(q)
print(res.estimate, res.ci())
```

- **Assumes:** treatment was randomised.
- **Fails when:** used on observational data. It is then biased, and its
  `randomization_balance` check warns (covariates differ between arms).

### RegressionAdjustment

G-computation with a least-squares model per arm (Lin, 2013). Under
randomisation it is usually narrower than `DifferenceInMeans`.

```python
from causal_finder.estimation import RegressionAdjustment

res = RegressionAdjustment().fit(rct.data).estimate(q)
```

- **Assumes:** randomisation, or an outcome that is linear in the covariates
  within each arm.
- **Fails when:** observational data with a non-linear outcome.

### IPW

Inverse propensity weighting.

```python
from causal_finder.estimation import IPW

res = IPW(random_state=0).fit(ds.data).estimate(q)
print(res.diagnostics["weighted_balance"])   # do the weights balance the covariates?
```

- **Options:** `propensity_model` (`"linear"`, `"boosting"` or any
  scikit-learn classifier), `n_folds`, `clip` (default 0.01), `normalize`.
- **Assumes:** the propensity model is right; overlap.
- **Fails when:** the propensity model is wrong (`weighted_balance` warns) or
  some units have propensities near 0 or 1 (`overlap`,
  `effective_sample_size` warn). Mainly a diagnostic companion to AIPW.

### AIPW

Augmented IPW, the doubly robust estimator: an outcome model per arm plus a
propensity model, both cross-fitted. **The default choice for observational
data.**

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

est = AIPW(random_state=0).fit(ds.data, graph=ds.graph)
res = est.estimate(q)
print(res.summary())
print(est.estimate(cf.ATT("offer", "churned_6m", ("fee_waiver", "none"))))   # effect on those who got it
print(est.estimate(cf.ATE("offer", "churned_6m", ("rate_bump", "fee_waiver"))))
```

- **Options:** `outcome_model` (default `"boosting"`), `propensity_model`
  (default `"linear"`), `n_folds` (5), `n_rep` (repeat cross-fitting with new
  folds), `clip`, `covariates`.
- **Assumes:** no unmeasured confounding, overlap, no interference; consistent
  if either model is right, valid intervals when both are learned well.
- **Fails when:** both models are wrong; overlap is poor (wider interval,
  `overlap` and `effective_sample_size` warn); you adjust for a mediator or a
  collider (with `graph=`, `fit` refuses the set).

### Limited overlap: the overlap-weighted effect (ATO)

When many customers were almost sure to get one arm (the `overlap` check
warns), the ATE rests on a few heavily weighted units. `population="overlap"`
asks a different question that the data can support: the effect averaged
with weights `h = e_a e_b / (e_a + e_b)` (`e (1 - e)` for two arms), so
customers who could have gone either way count most (Li, Morgan and
Zaslavsky, 2018). The weights are bounded, so nothing is clipped. `AIPW` and
`IPW` answer it.

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

ato = cf.ATE("offer", "churned_6m", ("fee_waiver", "none"), population="overlap")
res = AIPW(random_state=0).fit(ds.data).estimate(ato)
print(res.summary())
print(res.diagnostics["overlap_population"].value["weighted_mean"])   # who the number is about
print(ds.truth.ate(ato))                                               # the simulator knows it too
```

- **What you get:** the estimand is labelled "overlap-weighted effect (ATO)".
  The `overlap_population` check compares covariate means under the weights
  with the whole sample. With the default logistic propensity, `IPW`'s
  overlap weights balance every covariate's mean exactly.
- **Assumes:** no unmeasured confounding, as for the ATE. Overlap weights fix
  the variance problem, not hidden confounding.
- **Fails when:** the decision is about everyone (offer it to the whole
  base): then the ATE is the question, and thin overlap calls for the
  `overlap` warning and sensitivity analysis, not a change of estimand. The
  population it describes depends on the covariates and the propensity
  model. `IPW` with a flexible propensity model (`"boosting"`) is biased here
  (no exact balance); use `AIPW`. `sensitivity` is not available for it.
- **Evidence:** on a world where 11% of propensities are below 1% or above
  99%, AIPW's RMSE against the true ATO is 0.051 with 96% interval coverage
  over 300 simulated datasets, against 0.095 for AIPW on the ATE
  (docs/design.md, Section 4.2.1).

### DML

Double machine learning with cross-fitting.

- `model="irm"`: the same score as AIPW, for a discrete treatment.
- `model="plr"`: partially linear model, `Y = theta * D + g(X) + e`, for
  binary, multi-arm or **continuous** treatments.

```python
import causal_finder as cf
import numpy as np
import pandas as pd
from causal_finder.estimation import DML

res = DML(model="irm", random_state=0).fit(ds.data).estimate(q)

# a continuous treatment (a price) with a constant effect of 1.5
rng = np.random.default_rng(0)
x = rng.normal(size=3_000)
price = 0.8 * x + rng.normal(size=3_000)
sales = 1.5 * price + np.sin(x) + rng.normal(size=3_000)
dose = cf.CausalData(pd.DataFrame({"x": x, "price": price, "sales": sales}),
                     treatment="price", outcome="sales", covariates=["x"])
print(DML(model="plr", random_state=0).fit(dose).estimate(cf.ATE("price", "sales")).estimate)   # about 1.5
```

- **Options:** `model`, `outcome_model`, `treatment_model`, `n_folds`, `n_rep`, `clip`.
- **Assumes (PLR):** the effect is the same for every unit.
- **Fails when (PLR):** effects vary. It then estimates a variance-weighted
  average, not the ATE (2.45 against a true 1.8 in the test). Use AIPW or
  `model="irm"` for the ATE of a discrete treatment. `treatment_variation`
  warns when the covariates explain almost all of a continuous treatment.

### Sensitivity

`AIPW` and `DML` can bound their own estimate under a hidden confounder of a
given strength (Chernozhukov et al., 2022), and compare it with an observed
covariate.

```python
s = est.sensitivity(q, cf_y=0.03, cf_d=0.03, benchmarks=["engagement"], data=ds.data)
print(s.summary())
print(s.scenarios)           # bounds for each hypothetical confounder
```

`cf_y`: share of the outcome's residual variance the confounder explains;
`cf_d`: roughly the share of residual treatment variation it explains. See
[validate](../validate/README.md#sensitivity-analysis) for the other tools.

---

## Heterogeneous effects (uplift and CATE)

Each learner estimates the effect of every arm against a control arm, as a
function of the effect modifiers (`effect_modifiers=`, default the adjustment
set). Two queries:

- `cf.Uplift(treatment, outcome, arms, control)` gives one column per arm;
- `cf.CATE(treatment, outcome, (a, b), by=modifiers)` gives one contrast.

`res.predict(new_data)` scores new customers. Evaluate on rows the learner was
**not** fitted on (`cf.evaluate.uplift_report` refuses training rows). Qini
and AUUC are valid only if treatment was randomised in those rows, as it is here; after
targeting, use [`cate_calibration`](#cate_calibration).

```python
import causal_finder as cf

nba = cf.simulate.worlds.nba_nbo(n=8_000, randomized=True, random_state=5)   # offers given at random
train, test = nba.split(0.5, random_state=0)
uq = cf.Uplift("offer", "converted", arms=("credit_card", "personal_loan", "savings_plus"), control="none")
```

### DRLearner

Regresses doubly robust pseudo-outcomes on the effect modifiers (Kennedy,
2023). The only learner with pointwise intervals (with the default linear
final stage).

```python
import causal_finder as cf
from causal_finder.estimation import DRLearner

dr = DRLearner(random_state=0).fit(train.data)
res = dr.estimate(uq)
scores = res.predict(test.data)                  # predicted uplift per offer, for new customers
best = scores.idxmax(axis=1).where(scores.max(axis=1) > 0, "none")   # next best offer
print(dr.coefficients("credit_card"))                   # linear CATE: coefficient, se per modifier
print(dr.predict_interval(test.data, arm="credit_card").head())
print(cf.evaluate.uplift_report(res, test.data))        # Qini, AUUC, uplift in the top 10%
```

- **Options:** `final_model` (`"linear"` default, or `"boosting"` / any
  regressor for flexible shapes, without intervals), `outcome_model`,
  `propensity_model`, `n_folds`, `clip`, `control`.
- **Fails when:** overlap is poor: pseudo-outcomes get very large.

### XLearner

Imputes each unit's effect from cross-fitted outcome models, regresses it on
the modifiers in each arm, and combines by the propensity (Künzel et al., 2019).

```python
from causal_finder.estimation import XLearner

res = XLearner(random_state=0).fit(train.data).estimate(uq)
```

- **Fails when:** the outcome models are poor; it inherits their errors. No
  pointwise intervals.

### RLearner

Residual-on-residual loss (Nie and Wager, 2021).

```python
from causal_finder.estimation import RLearner

res = RLearner(random_state=0).fit(train.data).estimate(uq)
```

- **Options:** `final_model` must accept `sample_weight`.
- **Fails when:** propensities are near 0 or 1 (unstable weights).

### TLearner

One outcome model per arm; the effect is their difference.

```python
from causal_finder.estimation import TLearner

res = TLearner(random_state=0).fit(train.data).estimate(uq)
```

- **Fails when:** arms are unequal in size; the difference of two separate
  fits is noisy. Effect modifiers must include the adjustment set.

### SLearner

One outcome model with the arm as a feature.

```python
from causal_finder.estimation import SLearner

res = SLearner(random_state=0).fit(train.data).estimate(uq)
```

- **Fails when:** the model has no arm interactions. A linear model gives the
  same effect to everyone; regularisation shrinks effects toward zero.

All learners need the average-effect assumptions, plus effect modifiers the
treatment does not affect (with `graph=`, `fit` refuses a modifier that is a
descendant of the treatment).

### cate_calibration

Checks a CATE or uplift model on held-out data, adjusting for confounding (so
it works on observational data): regresses cross-fitted doubly robust
pseudo-outcomes on the model's scores (best linear predictor) and reports
group effects by score quantile (GATES).

```python
from causal_finder.estimation import cate_calibration

report = cate_calibration(dr.estimate(uq), test.data, arm="credit_card", random_state=0)
print(report.summary())
print(report.blp)      # slope about 1: score differences match effect differences; 0: no real signal
print(report.gates)    # effects by score quintile; should increase
```

It returns a `CalibrationReport` (`blp`, `gates`, `checks`, `in_sample`, `summary()`).

- **Fails when:** asked to score training rows (raises `LeakageError` unless
  `allow_in_sample=True`).

---

## Time to event (churn with censoring)

The time-to-event variable is declared on the data, as in the churn world
(`VariableSpec("churn", "time_to_event", duration="months_observed",
event="churned")`), or passed as `outcome=`. Queries are
`cf.SurvivalEffect(treatment, outcome, contrast, horizon, measure)` with
`measure` one of `"survival"`, `"risk"` or `"rmst"` (restricted mean
survival time: months gained before the horizon).

```python
import causal_finder as cf

cens = cf.simulate.worlds.churn(n=4_000, dropout=0.04, dropout_by=1.0, random_state=0)
sq = cf.SurvivalEffect("offer", "churn", contrast=("fee_waiver", "none"), horizon=6.0, measure="risk")
```

### SurvivalAIPW

Doubly robust survival effect with inverse probability of censoring weights.
**Recommended.**

```python
import causal_finder as cf
from causal_finder.estimation import SurvivalAIPW

est = SurvivalAIPW(horizon=6.0, random_state=0).fit(cens.data)
print(est.estimate(sq))                                                   # change in P(churn by month 6)
print(est.estimate(cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0, measure="rmst")))
```

- **Assumes:** no unmeasured confounding; non-informative censoring given the
  covariates; either the event model, or the propensity and censoring models,
  are right.
- **Fails when:** customers about to churn leave the data first (informative
  censoring given the covariates): undetectable. `follow_up` fails when no one
  is followed beyond the horizon.

### SurvivalIPW

Propensity and censoring weights only.

```python
from causal_finder.estimation import SurvivalIPW

print(SurvivalIPW(horizon=6.0, random_state=0).fit(cens.data).estimate(sq))
```

- **Fails when:** censoring depends on covariates and `censoring_model=None`.
  Its interval is conservative (about 1.6 times too wide in tests).

### KaplanMeierEffect

Difference between the arms' Kaplan-Meier curves.

```python
from causal_finder.estimation import KaplanMeierEffect

print(KaplanMeierEffect(horizon=6.0).fit(cens.data).estimate(sq))
```

- **Assumes:** randomised treatment; censoring independent of churn within each arm.
- **Fails when:** treatment is targeted (its `balance` check warns).

### kaplan_meier and SurvivalCurve

The Kaplan-Meier curve itself, with Greenwood variance and restricted mean.

```python
from causal_finder.estimation import kaplan_meier

f = cens.data.frame
curve = kaplan_meier(f["months_observed"], f["churned"])
print(curve.at(6.0), curve.variance_at(6.0))     # P(still a customer at month 6) and its variance
print(curve.rmst(6.0))                          # expected months as a customer in the first 6
```

---

## Instrumental variables

When a hidden confounder affects both treatment and outcome but an instrument
moves the treatment and affects the outcome only through it.

```python
import causal_finder as cf
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 5_000
z, u, x = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)   # u is hidden
d = z + u + 0.5 * x + rng.normal(size=n)
y = 2.0 * d + 2 * u + x + rng.normal(size=n)                            # true effect 2
iv = cf.CausalData(pd.DataFrame({"z": z, "d": d, "y": y, "x": x}), treatment="d", outcome="y", covariates=["x"])
```

### TwoStageLS

Two-stage least squares with one endogenous treatment and one or more
instruments, robust or clustered errors, and Anderson-Rubin intervals when the
instrument is weak.

```python
from causal_finder.estimation import TwoStageLS

est = TwoStageLS("z").fit(iv)
res = est.estimate()
print(res.estimate, res.ci())                 # about 2; least squares of y on d would be biased upward
print(res.diagnostics["first_stage"])         # robust first-stage F
print(est.anderson_rubin(0.95))               # ARSet: valid however weak the instrument
```

- **Options:** `instrument` (a name or a list), `covariates`, `cov_type`
  (`"HC0"`, `"HC1"`, ...), `cluster`, `weak_f` (10), `interval` (`"auto"`
  switches to Anderson-Rubin when F is below `weak_f`).
- **Assumes:** the instrument is as good as random given the covariates; it
  affects the outcome only through the treatment (exclusion, untestable);
  relevance (checked by the first stage). With a binary instrument and varying
  effects, monotonicity, and the estimate is the **compliers'** effect.
- **Fails when:** exclusion is violated (no check can see it), or the
  instrument is weak (Wald intervals under-cover; the Anderson-Rubin set
  stays valid but can be unbounded). With `cluster`, the `clusters` check warns
  when fewer than 20 clusters decide the estimate. One instrument with more than
  two values then gets the Anderson-Rubin set.

### Wald

The ratio estimator for one binary instrument: effect of the instrument on the
outcome over its effect on the treatment.

```python
import causal_finder as cf
import pandas as pd
from causal_finder.estimation import Wald

zb = (z > 0).astype(int)
db = ((0.8 * zb + u + rng.normal(size=n)) > 0.5).astype(int)
yb = 2.0 * db + u + rng.normal(size=n)
binary = cf.CausalData(pd.DataFrame({"z": zb, "d": db, "y": yb}), treatment="d", outcome="y")
w = Wald("z").fit(binary)
print(w.estimate().estimate)        # the compliers' effect (2 here, since the effect is constant)
```

### anderson_rubin and ARSet

`anderson_rubin(y, d, Z, W)` is the robust Anderson-Rubin confidence set on
arrays; `TwoStageLS.anderson_rubin` calls it for you. An `ARSet` has a `shape`
(`"bounded"`, `"union"` of two rays, `"unbounded"`, `"empty"`, `"disjoint"`),
`.contains(value)` and `.as_interval()`.

```python
import numpy as np
from causal_finder.estimation import anderson_rubin

ar = anderson_rubin(y, d, z, np.column_stack([np.ones(n), x]))
print(ar.shape, ar.contains(2.0))
```

---

## Building blocks

For writing your own estimators:

- `make_model(spec, target)`: a fresh nuisance model; `spec` is
  `"boosting"`, `"linear"` or a scikit-learn estimator, `target` is
  `"binary"`, `"categorical"` or `"continuous"`.
- `aipw_score(y, in_a, in_b, mu_a, mu_b, ea, eb, population)`: doubly robust
  estimate and influence function for one contrast (`population` is `"all"`,
  `"treated"`, `"control"` or `"overlap"`; for `"overlap"` pass unclipped
  propensities).
- `ipw_score(...)`: the same for IPW.
- `plr_score(y_res, d_res)`: the partialling-out estimate from residuals.

```python
import numpy as np
from causal_finder.estimation import aipw_score, make_model

print(make_model("boosting", "binary", random_state=0))        # HistGradientBoostingClassifier, tuned for low signal

# with known nuisances, AIPW is a mean of the influence-function terms
t = rng.integers(0, 2, n)
yy = 1.0 * t + x + rng.normal(size=n)
est_, phi = aipw_score(yy, t == 1, t == 0, x + 1.0, x, np.full(n, 0.5), np.full(n, 0.5), "all")
print(est_, phi.std() / np.sqrt(n))          # estimate (about 1) and its standard error
```
