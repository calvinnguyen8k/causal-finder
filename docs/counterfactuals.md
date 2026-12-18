# Counterfactuals in causal-finder

An average effect says what an offer does to customers on the whole. A
counterfactual asks about one customer: *this* customer churned without an
offer; would they have stayed with a fee waiver? This page covers the three
tools for such questions (design.md, Section 4.4 and Phase 4):

| Tool | Question | Answer |
|---|---|---|
| `FittedSCM` | what would these units' variables have been under `do(...)` | a value per unit (continuous), or bounds / a probability per unit (binary, categorical) |
| `PNSBounds` | what share of units does the treatment switch on (PNS), and how likely is it that the treatment caused an observed outcome (PN) or would have caused a missing one (PS) | bounds, or a point under monotonicity, with confidence intervals |
| `ConformalITE` | an interval for each unit's own effect `Y_i(a) - Y_i(b)` | per-unit intervals with a coverage guarantee |

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
# the true graph over the observed variables used here (churn_time, a hidden node with these parents, is projected out)
sub = ds.truth.admg.subgraph(["tenure", "segment", "log_balance", "engagement", "offer", "churned_6m"])
G = cf.DAG(sub.nodes, sub.edges)

f = ds.data.frame
churned = f.index[(f["offer"] == "none") & (f["churned_6m"] == 1)][:2000].tolist()
q = cf.Counterfactual(do={"offer": "fee_waiver"}, outcome="churned_6m", units=churned)

res = cf.counterfactual.FittedSCM(G, random_state=0).fit(ds.data).estimate(q)
print(res.bounds)          # per customer: bounds on P(would still have churned), valid under any noise model
res = cf.counterfactual.FittedSCM(G, discrete="noise-model", random_state=0).fit(ds.data).estimate(q)
print(res.estimate)        # per customer: P(would still have churned), under the assumed threshold noise
print(ds.truth.counterfactual(q))  # what each customer would really have done, from their stored noise
```

For these 2,000 churners, the average bound is [0, 0.71]; under the threshold
noise model the average probability of still churning is 0.71, and in truth
0.69 of them would still have churned (this world's churn time is a
threshold in its noise, so the noise model is right here; the gap is the
error of the learned churn model).

## FittedSCM: abduction, action, prediction

`FittedSCM(graph, mechanisms="auto", discrete="bounds", n_folds=5)` learns
one mechanism per variable from its parents in `graph`, then answers
`Counterfactual(do, outcome, units)` for rows of the data in three steps:

1. **Abduction**: what was each unit's noise, given what was observed about it?
2. **Action**: set the intervened variables to the `do` values (scalars,
   level labels, or one value per unit).
3. **Prediction**: recompute the descendants of the intervened variables, in
   causal order, with each unit's own noise. Everything else keeps its
   observed value.

What abduction recovers depends on the variable:

| Variable | Model | Counterfactual |
|---|---|---|
| continuous, count | additive noise `X = f(parents) + U` | a point: `f(parents') + (x - f(parents))` |
| binary, `discrete="bounds"` (default) | `P(X = 1 \| parents)` only | bounds on `P(X' = 1)` that hold under any noise model |
| binary, `discrete="noise-model"` | threshold `1[eta(parents) + U > 0]` | a probability: `U` drawn from its posterior given the observed value |
| categorical, `discrete="bounds"` | `P(X = k \| parents)` only | bounds per level |
| categorical, `discrete="noise-model"` | Gumbel-max `argmax_k(eta_k + G_k)` | probabilities per level: `G` drawn from its posterior (Oberst and Sontag, 2019) |

**Why bounds for discrete variables.** Two models with the same
`P(Y | parents)` can disagree on every unit's counterfactual: `Y = 1[U < p]`
and `Y = 1[U > 1 - p]` give the same data but pair each customer's two
worlds differently. Data cannot tell them apart (design.md, Section 3.3). For
a unit seen with `Y = y` whose outcome probability moves from `p` to `p'`,
every noise model satisfies the Fréchet bounds on
`P(Y = 1, Y' = 1)`, `[max(0, p + p' - 1), min(p, p')]`, which give

- seen `y = 1`: `max(0, p + p' - 1) / p <= P(Y' = 1) <= min(p, p') / p`
- seen `y = 0`: `(p' - min(p, p')) / (1 - p) <= P(Y' = 1) <= (p' - max(0, p + p' - 1)) / (1 - p)`

The threshold (monotone) noise model sits at one end: the upper bound for
`y = 1`, the lower for `y = 0`. With `discrete="noise-model"` the estimate is
that end, and the assumption is listed on the result. Bounds are implemented
when the outcome is the only discrete variable between the intervention and
the outcome; a discrete mediator needs `discrete="noise-model"` (otherwise
`NotIdentified` says so).

**Mechanisms.** `"auto"` fits linear and boosted models per variable and
keeps whichever predicts better out of fold; `"linear"`, `"boosting"`, a
scikit-learn estimator or a `{variable: model}` mapping fix the choice.
Mechanisms are cross-fitted (`n_folds=5`): each unit's noise and
counterfactual come from the model fitted without it, so a flexible model
cannot absorb the unit's own noise. `n_folds=None` fits on all rows, as
DoWhy's `gcm` does.

**Diagnostics.**

- `mechanism_fit`: out-of-fold skill of each mechanism on the path from the
  intervention to the outcome, and how much variance the alternative model
  (boosting for linear, linear for boosting) explains beyond it. A gain above
  `misspecification_tol` (0.01) warns: the mechanism looks misspecified and
  counterfactuals through it are biased.
- `noise_independence`: whether the size of each continuous variable's
  residual is predictable from its parents (out-of-fold R squared). Additive
  noise needs it not to be; a spread that grows with a parent, or a mean the
  model gets wrong, shows here.
- `identification`: points, probabilities under the noise model, or bounds.
- `uncertainty` is `not_run`: the error of a unit counterfactual comes from
  the learned mechanisms and is not turned into an interval here. Use
  `ConformalITE` for intervals with coverage.

**Assumptions** (listed on every result): the graph is right and has no
hidden common cause (a graph with bidirected edges or nodes missing from the
data raises `NotIdentified`); mechanisms and noise are the same for every
unit and noise terms are independent; additive noise for continuous
variables; the noise model for discrete ones, if asserted. Count variables
are treated as additive noise, which is an approximation. Time-to-event
variables are not modelled (use the survival estimators).

**Checks against the truth** (tests/test_fitted_scm.py):

| Check | Result |
|---|---|
| linear world, cross-fitted and not | unit counterfactuals within 0.15 of the stored truth |
| `do(X = observed X)` | every unit's observed outcome, exactly |
| intervention on a non-ancestor | outcome unchanged, exactly |
| non-linear mechanism, `"auto"` | mean error under 0.4 (noise sd 0.5); `"linear"` warns (`mechanism_fit` gain 0.18) and its error is more than twice as large |
| noise whose spread grows with the parent | `noise_independence` warns |
| binary outcome, threshold world, `"noise-model"` | posterior probabilities within RMSE 0.03 of the true ones |
| binary outcome, bounds | contain the true probability for every unit, also in a world whose noise is not a threshold (where the noise model's answer is wrong, as the bounds warn) |
| categorical outcome and mediator, Gumbel world | level shares and downstream means match the truth |
| DoWhy `gcm.counterfactual_samples` | identical (1e-9) with linear and with boosted mechanisms fitted on all rows |

## PNSBounds: probabilities of causation

For a binary treatment `x` against `x'` and a binary outcome `y`:

- **PNS** `P(Y(x) = y, Y(x') = y')`: the share of units the treatment
  switches on.
- **PN** `P(Y(x') = y' | X = x, Y = y)`: among treated units with the
  outcome, the share who would not have had it untreated ("was it the
  treatment?").
- **PS** `P(Y(x) = y | X = x', Y = y')`: among untreated units without the
  outcome, the share who would have had it if treated.

None is identified even by a randomised experiment. Tian and Pearl (2000)
bound them with the interventional `P(y_x)`, `P(y_x')` and the observational
joint `P(X, Y)` (formulas in the module docstring). `P(y_x)` comes from
cross-fitted AIPW given the adjustment set (or arm means without covariates);
the rest are sample shares.

```python
import causal_finder as cf

two = ds.data.subset(f["offer"].isin(["none", "fee_waiver"]).to_numpy())
q = cf.ProbabilityOfCausation("offer", "churned_6m", ("fee_waiver", "none"), measure="pns", outcome_value=0)
print(cf.counterfactual.PNSBounds(random_state=0).fit(two).estimate(q))                 # [0.040, 0.147]
print(cf.counterfactual.PNSBounds(monotone=True, random_state=0).fit(two).estimate(q))  # 0.040, CI 0.028 to 0.052
```

The fee waiver keeps about 4% of customers who would otherwise churn within
six months (truth 0.042). Without assumptions the data allow up to 15%.

- `result.bounds` is the estimated identified set; `result.ci(level)` is a
  confidence interval for the whole set, so it covers the true value with at
  least that probability. Each bound is a maximum (or minimum) of smooth
  terms; the interval takes the maximum of the terms' one-sided limits at a
  Bonferroni-corrected level.
- `monotone=True` asserts that the treatment never prevents the outcome
  (`Y(x) >= Y(x')` for every unit). The bounds collapse to the point
  `PNS = P(y_x) - P(y_x')`, `PN = (P(y) - P(y_x')) / P(x, y)`,
  `PS = (P(y_x) - P(y)) / P(x', y')`. Monotonicity is untestable, but it
  implies `P(y_x') <= P(y) <= P(y_x)`, which is checked
  (`monotonicity_implications`).
- `experimental_observational_consistency` checks that `P(x, y) <= P(y_x)` and
  three similar inequalities hold, as they must in any causal model; a
  violation points to a wrong adjustment set or hidden confounding.

Coverage of the 90% interval for the population value, 150 draws of 3,000
units (tests/test_pns_bounds.py, slow):

| World | PNS | PN | PS |
|---|---|---|---|
| monotone, `monotone=True` (point) | 92.7% | 90.7% | 91.3% |
| monotone, bounds | 100% | 99.3% | 95.3% |
| non-monotone (some units harmed), bounds | 100% | 100% | 100% |

In the non-monotone world the monotone point is wrong (below the truth),
while the bounds contain it. When the reference arm can never produce the
outcome, the bounds collapse on their own. Intervals target the population
value; a sample's own PN shares its denominator with the estimate and is
covered less often, so `ProbabilityOfCausation(..., scope="superpopulation")`
is what the coverage tests use.

Not implemented: bounds that condition on covariates (Dawid et al., 2017;
Li and Pearl, 2022), which are tighter; treatments with more than two arms.

## ConformalITE: intervals for individual effects

A unit's effect involves an outcome nobody saw, so its interval must cover
that outcome's noise, not only the error of an estimated CATE. Weighted split
conformal prediction (Lei and Candès, 2021) does this with a finite-sample
guarantee, on average over units:

1. Split the data (half by default, per arm). On the training half, fit an
   outcome model per arm and a propensity model.
2. On the calibration half, score each unit by `|y - mu_k(x)|` (or that over a
   model of its size, `score="normalized"`, for wider intervals where
   outcomes are noisier).
3. The interval for `Y(k)` is `mu_k(x) +- q`, with `q` a weighted quantile of
   the arm-`k` scores. Weights `1 / e_k(x)` (or `e_j(x) / e_k(x)` for units
   seen in arm `j`) correct for the difference between the units seen in arm
   `k` and the units the interval is for (Tibshirani et al., 2019).

```python
import causal_finder as cf
from causal_finder.simulate.mechanisms import Custom, Gaussian, Linear, Threshold

def outcome(pa, u):  # effect 1 + z, noise spread growing with |z|
    return pa["z"] + pa["t"] * (1 + pa["z"]) + (0.5 + abs(pa["z"])) * u

scm = cf.simulate.SCM({"z": Linear(), "t": Threshold({"z": 0.8}), "y": Custom(outcome, ["z", "t"], noise=Gaussian())})
ds = cf.simulate.simulate(scm, 6_000, random_state=0, treatment="t", outcome="y", covariates=["z"])
train, test = ds.split(test_size=0.25, random_state=0)
m = cf.counterfactual.ConformalITE(score="normalized", random_state=0).fit(train.data)
print(m.predict_interval(test.data, cf.ITE("t", "y"), level=0.9))  # new units: ite, lower, upper
res = m.estimate(cf.ITE("t", "y"))                           # calibration units, observed outcome plugged in
print(res.ci(0.9))
```

- **New units** (`predict_interval`): both outcomes are unseen; the effect
  interval combines the two outcome intervals at `1 - alpha/2` each, which
  covers with probability at least `1 - alpha` but is conservative.
- **Units in the data** (`estimate`): one outcome is seen, so only the other
  needs an interval, at level `1 - alpha`; coverage is close to nominal.
- `propensity_model=None` declares a randomised experiment (constant
  weights); the guarantee is then exact. With estimated propensities it is
  approximate.
- Rows used in `fit` are refused by `predict_interval` (`LeakageError`).

Coverage of 90% intervals against the true individual effects
(tests/test_conformal_ite.py):

| World | Units in the data | New units |
|---|---|---|
| confounded, independent noise per arm, linear models, 40 draws | 90.1% | 99.4% |
| confounded, noise spread growing with a covariate, `score="normalized"`, boosting, 20 draws | 90.9% | 100% |

The new-unit intervals over-cover because the two outcome intervals are
combined by a union bound. Lei and Candès's nested method is tighter and is
a candidate for later. Coverage is marginal (on average over units), not
conditional on the covariates. Binary outcomes are not supported (see
`PNSBounds`).

## References

- Pearl, J. (2009). *Causality*, 2nd ed., Chapter 7 and Section 9.2.
- Tian, J. and Pearl, J. (2000). Probabilities of causation: bounds and identification. *Annals of Mathematics and Artificial Intelligence*.
- Oberst, M. and Sontag, D. (2019). Counterfactual off-policy evaluation with Gumbel-max structural causal models. *ICML*.
- Lei, L. and Candès, E. (2021). Conformal inference of counterfactuals and individual treatment effects. *JRSS B*.
- Tibshirani, R. J., Foygel Barber, R., Candès, E. and Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
- Dawid, A. P., Musio, M. and Murtas, R. (2017). The probability of causation. *Law, Probability and Risk*.
- Li, A. and Pearl, J. (2022). Bounds on causal effects and application to high dimensional data. *AAAI*.
