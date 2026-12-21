# `causal_finder.counterfactual`: what would have happened to these units?

An average effect says what a treatment does to a population. A
counterfactual asks about **specific units**: "this customer churned without
the offer; would they have stayed with it?" That needs more than data: it
needs a structural model, or bounds that hold under every model consistent
with the data.

| Name | Answers | Gives |
|---|---|---|
| [`FittedSCM`](#fittedscm) | `cf.Counterfactual(do, outcome, units)`: each unit's outcome under another action | points for continuous variables; bounds, or probabilities under a stated noise model, for binary and categorical ones |
| [`PNSBounds`](#pnsbounds) | `cf.ProbabilityOfCausation`: the share of units the treatment changes (PNS, PN, PS) | bounds (Tian-Pearl), or a point under monotonicity |
| [`ConformalITE`](#conformalite) | `cf.ITE`: each unit's own effect | intervals with finite-sample coverage |
| [`weighted_conformal_quantile`](#weighted_conformal_quantile) | the building block of `ConformalITE` | a quantile per test point |

The longer guide, with the formulas and the checks against the truth, is
[docs/counterfactuals.md](../../docs/counterfactuals.md).

All the examples below run as written (CI runs them). They use the
synthetic `churn` world, where churn is a customer leaving the bank and the
treatment `offer` is a retention offer (see
[simulate/README.md](../simulate/README.md#churn)). They share this setup:

```python
import numpy as np

import causal_finder as cf
from causal_finder.counterfactual import ConformalITE, FittedSCM, PNSBounds

ds = cf.simulate.worlds.churn(n=4_000, random_state=0)
f = ds.data.frame
```

## FittedSCM

Learns one mechanism per variable from its parents in a graph, then answers
counterfactuals for rows of the data by **abduction** (what was each unit's
noise, given what was observed?), **action** (set the `do` values) and
**prediction** (recompute the descendants with each unit's own noise).

```python
import causal_finder as cf
from causal_finder.counterfactual import FittedSCM

# the true graph over the observed variables used here
sub = ds.truth.admg.subgraph(["tenure", "segment", "log_balance", "engagement", "offer", "churned_6m"])
G = cf.DAG(sub.nodes, sub.edges)

churned = f.index[(f["offer"] == "none") & (f["churned_6m"] == 1)][:300].tolist()
q = cf.Counterfactual(do={"offer": "fee_waiver"}, outcome="churned_6m", units=churned)

res = FittedSCM(G, random_state=0).fit(ds.data).estimate(q)
print(res.bounds)          # per customer: bounds on P(would still have churned), valid under any noise model

res = FittedSCM(G, discrete="noise-model", random_state=0).fit(ds.data).estimate(q)
print(res.estimate)        # per customer: P(would still have churned), under the threshold noise model
print(res.diagnostics)     # mechanism_fit, noise_independence, identification
print(ds.truth.counterfactual(q))   # simulation only: what each customer would really have done
```

- **Options:** `graph`, `mechanisms` (`"auto"` picks linear or boosting per
  variable out of fold; `"linear"`, `"boosting"`, an estimator, or
  `{variable: model}`), `discrete` (`"bounds"` default, or `"noise-model"`),
  `n_folds` (cross-fitted mechanisms; `None` fits on all rows), `n_samples`.
- **Queries:** `do` takes scalars, level labels or one value per unit;
  `units` are row labels (default all rows).
- **Assumes:** the graph is right, with no hidden common causes; the same
  mechanisms for every unit; independent noise; additive noise for continuous
  variables; for `"noise-model"`, the stated noise model for discrete ones
  (untestable: two models with the same data can disagree on every unit, so
  `"bounds"` is the default).
- **Fails when:** a mechanism is misspecified (`mechanism_fit` warns when the
  alternative model explains more), noise spread depends on the parents
  (`noise_independence` warns), or the graph has hidden confounders (raises
  `NotIdentified`). No interval is given: use `ConformalITE` for that.

## PNSBounds

Probabilities of causation for a binary treatment and outcome:

- **PNS**: share of units for whom the treatment makes the difference;
- **PN**: among treated units with the outcome, the share who would not have
  had it untreated ("was it the treatment?");
- **PS**: among untreated units without it, the share who would have had it
  if treated.

None is identified even by an experiment, so the default is bounds.

```python
import causal_finder as cf
from causal_finder.counterfactual import PNSBounds

two = ds.data.subset(f["offer"].isin(["none", "fee_waiver"]).to_numpy())
pq = cf.ProbabilityOfCausation("offer", "churned_6m", ("fee_waiver", "none"), measure="pns", outcome_value=0)

b = PNSBounds(random_state=0).fit(two).estimate(pq)
print(b.bounds, b.ci(0.9))                                   # identified set, and an interval covering it
print(PNSBounds(monotone=True, random_state=0).fit(two).estimate(pq).estimate)   # a point, if the offer never causes churn
```

- **Options:** `measure` on the query (`"pns"`, `"pn"`, `"ps"`),
  `outcome_value` (which value counts as the outcome; `0` here, staying),
  `monotone`, `covariates`, nuisance models.
- **Assumes:** what AIPW assumes for the interventional terms; for
  `monotone=True`, that the treatment never prevents the outcome (untestable,
  but its implications are checked).
- **Fails when:** monotonicity is asserted but false (the point is then
  wrong, the bounds are not). `experimental_observational_consistency` warns
  when the inputs are impossible in any causal model, which points to a wrong
  adjustment set or hidden confounding. Two arms only.

## ConformalITE

Intervals for each unit's own effect, covering the noise of the outcome
nobody saw, with a finite-sample guarantee on average over units (weighted
split conformal; Lei and Candès, 2021).

```python
import causal_finder as cf
from causal_finder.counterfactual import ConformalITE
from causal_finder.simulate.mechanisms import Custom, Gaussian, Linear, Threshold

def outcome(pa, u):   # effect 1 + z; noise grows with |z|
    return pa["z"] + pa["t"] * (1 + pa["z"]) + (0.5 + abs(pa["z"])) * u

scm = cf.simulate.SCM({"z": Linear(), "t": Threshold({"z": 0.8}), "y": Custom(outcome, ["z", "t"], noise=Gaussian())})
sim = cf.simulate.simulate(scm, 4_000, random_state=0, treatment="t", outcome="y", covariates=["z"])
train, test = sim.split(test_size=0.25, random_state=0)

m = ConformalITE(score="normalized", random_state=0).fit(train.data)
print(m.predict_interval(test.data, cf.ITE("t", "y"), level=0.9))   # new units: ite, lower, upper
res = m.estimate(cf.ITE("t", "y"))                            # calibration units, own outcome plugged in
print(res.ci(0.9))
```

- **Options:** `score` (`"absolute"`, or `"normalized"` for wider intervals
  where outcomes are noisier), `calibration_size` (0.5), nuisance models,
  `clip`.
- **Assumes:** units are exchangeable; no unmeasured confounding (the weights
  use the propensity).
- **Fails when:** the propensity model is badly wrong (coverage is then only
  approximate). Intervals for new units are conservative, since both outcomes
  are unseen. Coverage is on average over units, not for every unit.

## weighted_conformal_quantile

The weighted conformal quantile for each test point (Tibshirani et al.,
2019): the building block for covariate-shifted conformal intervals.

```python
import numpy as np
from causal_finder.counterfactual import weighted_conformal_quantile

rng = np.random.default_rng(0)
scores = np.abs(rng.normal(size=500))           # calibration residuals
w_cal = np.ones(500)                            # their weights
print(weighted_conformal_quantile(scores, w_cal, w_test=np.array([1.0, 5.0]), level=0.9))   # a larger test weight gives a larger quantile (inf if too large)
```
