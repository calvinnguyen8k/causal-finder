# Effect estimation in causal-finder

This page covers the average-effect estimators: what each assumes, how its
interval is built, what its diagnostics mean, how it fails, and how it
compares with the reference libraries. The design is in
[design.md](design.md), Sections 3.6, 4.2, 8 and 11 (Phase 3).

The examples use the synthetic `churn` world: churn is a customer leaving the
bank, the treatment `offer` is a retention offer (`none`, `fee_waiver` or
`rate_bump`) targeted on customer traits, and `churned_6m` is 1 if the
customer left within 6 months. See
[the banking examples](introduction/example-worlds.md#the-banking-examples-churn-next-best-offer-campaign-tests).

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
q = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))
res = cf.estimation.AIPW(random_state=0).fit(ds.data, graph=ds.graph).estimate(q)
print(res.estimate)  # -0.036
print(res.ci())  # (-0.048, -0.024); the true effect in this sample is -0.042
print(res.diagnostics)  # nuisance fit, overlap, clipping, effective sample size, balance
print(res.assumptions)  # what the estimate rests on, and what was checked
print(res.summary())
```

The same fitted estimator answers any contrast between arms and any of the
three populations, without refitting:

```python
import causal_finder as cf

est = cf.estimation.AIPW(random_state=0).fit(ds.data)
print(est.estimate(cf.ATE("offer", "churned_6m", ("rate_bump", "none"))))
print(est.estimate(cf.ATT("offer", "churned_6m", ("fee_waiver", "none"))))  # effect on those who got it
print(est.estimate(cf.ATE("offer", "churned_6m", ("rate_bump", "fee_waiver"))))
```

## Estimators

| Estimator | Identifies the effect when | Nuisance models | Interval | Answers |
|---|---|---|---|---|
| `DifferenceInMeans` | treatment is randomised | none | Neyman (unequal variances) | ATE; ATT and ATC equal it under randomisation |
| `RegressionAdjustment` | the outcome is linear in the covariates within each arm, or treatment is randomised (Lin, 2013) | least squares per arm | influence function (robust) | ATE, ATT, ATC |
| `IPW` | the propensity model is right | propensity | influence function; for the ATE and the two-arm ATO with the logistic default it accounts for estimating the propensity | ATE, ATT, ATC, ATO |
| `AIPW` | either the outcome or the propensity model is right; valid intervals need both learned well | outcome per arm and propensity, cross-fitted | influence function | ATE, ATT, ATC, ATO |
| `DML(model="irm")` | as AIPW (same score) | as AIPW | as AIPW | ATE, ATT, ATC |
| `DML(model="plr")` | the effect is the same for every unit | `E[Y | X]` and `E[D | X]`, cross-fitted | influence function | effect per unit of a binary, multi-arm or continuous treatment |

Every estimator except `DifferenceInMeans` also needs **no unmeasured
confounding given the adjustment set**, which no data can confirm. Every
result lists it under `res.assumptions` as untestable. A sensitivity
analysis (how strong a hidden confounder would have to be to change the
conclusion) comes with the validation part of Phase 3.

All estimators handle any number of arms. The arms are the treatment's
levels, in the order the data declares them.

**Choosing.** For observational data, use `AIPW` (or `DML(model="irm")`,
which is the same estimator): it is consistent if either model is right,
and its interval is valid when both are learned reasonably well. Use
`DML(model="plr")` for a continuous treatment (a dose, a price, a rate). Use
`DifferenceInMeans` or `RegressionAdjustment` for randomised experiments;
regression adjustment usually gives a narrower interval (a third narrower
in the tests' randomised world). `IPW` alone is mainly a diagnostic
companion to AIPW.

**Limited overlap.** When many units were almost sure to get one arm, the
ATE leans on a few heavily weighted units. `cf.ATE(..., population="overlap")`
asks for the overlap-weighted effect (ATO; Li, Morgan and Zaslavsky, 2018):
the effect averaged with weights `h = e_a e_b / (e_a + e_b)` (`e (1 - e)` for
two arms), which count most the units who could have gone either way.
`AIPW` uses a score that is orthogonal to the propensity's role in `h` as
well as to the outcome models, and `IPW` uses the weights `h / e`; neither
clips. It is a different question from the ATE, so use it when the decision
is about the units on the margin, not about everyone. The
`overlap_population` check shows who the number is about. Design and
evidence: [design.md, Section 4.2.1](design.md).

## The adjustment set

`fit(data, graph=G)` chooses the adjustment set with
`cf.identify(G, treatment, outcome)`: the optimal set (Henckel, Perković and
Maathuis, 2022) where it exists, else the canonical set. Graph nodes that are
not columns of the data are treated as hidden. Then:

- if the effect is identified only by the front-door criterion, `fit` raises
  `NotIdentified`, because covariate adjustment would be biased (front-door
  estimation is not implemented yet);
- if no adjustment set exists (for example, a hidden common cause of
  treatment and outcome), `fit` raises `NotIdentified` and names the open path;
- if the graph has no directed path from treatment to outcome, the estimate
  is still computed and a `graph_implies_no_effect` check says the true effect
  is zero;
- if you also pass `covariates=`, they must be a valid adjustment set in the
  graph, or `fit` raises `NotIdentified`. This catches adjusting for a
  mediator or a collider.

Without a graph, the adjustment set is `covariates=` if given, else the
data's declared covariates.

Covariates are encoded as numbers (binary as 0/1, categorical and ordinal as
indicators with the first level dropped). Missing values in covariates,
treatment or outcome are refused, not dropped: dropping rows with a missing
outcome (for example churn not yet observed) would bias the estimate.

## Nuisance models and cross-fitting

A nuisance model is any scikit-learn estimator, or a shortcut:

| Shortcut | Numeric target | Binary or categorical target |
|---|---|---|
| `"boosting"` (outcome default) | `HistGradientBoostingRegressor` | `HistGradientBoostingClassifier` |
| `"linear"` (propensity default) | `LinearRegression` | unpenalised (multinomial) logistic regression on standardised inputs |

The boosting shortcut uses smaller trees, a lower learning rate, larger
leaves and early stopping (`causal_finder.estimation.nuisance.BOOSTING`).
scikit-learn's defaults overfit low-signal outcomes such as churn: their
out-of-fold predictions were worse than a constant on the churn world.

Every prediction a nuisance model makes for a unit comes from a copy fitted
on other folds (`n_folds`, default 5; folds are stratified by treatment and
grouped by `unit` in panels). Outcome models are fitted separately in each
arm. `n_rep > 1` repeats cross-fitting with new folds and reports the
median estimate, with the spread over repetitions added to the standard
error (Chernozhukov et al., 2018).

Propensities are clipped to `[clip, 1 - clip]` (default 0.01) in IPW and
AIPW for the ATE, and the share clipped is reported. For the effect on the
treated (`population="treated"`) only the comparison arm's propensity is
clipped, from below: controls are weighted by `e / (1 - e)`, so only a
treated-like control can get an extreme weight. Raising the small
propensities as well would give weight to controls unlike any treated unit,
which biases the estimate when there are many of them (survey controls
against a small programme, as in LaLonde's data). The effect on the controls
is the mirror image.

**Speed.** Histogram gradient boosting uses all cores by default. On small
data, or when several fits run in parallel, that can be many times slower
than one thread (15 times in our test containers). Set
`OMP_NUM_THREADS=1`, or use `threadpoolctl.threadpool_limits(1)`, when
running many estimates in parallel.

## Intervals

Standard errors come from each estimator's influence function, so they
target the population the units were drawn from (`scope="superpopulation"`).
For the effect on the units at hand (`scope="sample"`, the default of the
query) they are conservative.

Two documented exceptions:

- `IPW` for the ATT and ATC treats the propensities as known. That is
  conservative: in the coverage study its 95% interval covered 99.8% of the
  time.
- `DML(model="plr")` with a learned (boosting) nuisance had a small
  finite-sample bias at n = 2,000 (+0.002, about a sixth of a standard
  error), from boosting's step-function fit of linear relations; coverage
  stayed inside its band (92.3%).

## Diagnostics

| Check | Warns when | Meaning |
|---|---|---|
| `nuisance_fit` | an outcome model's out-of-fold R² (Brier skill for binary outcomes) or the propensity model's log-loss skill is below -0.02; or `n_folds=1` | the model predicts worse than a constant; choose another |
| `overlap` | more than 5% of the target units have a propensity below 0.05 for an arm they are compared with | the estimate leans on extrapolation |
| `propensity_clipping` | more than 1% of propensities were clipped | the estimate targets a slightly different population |
| `effective_sample_size` | an arm's Kish effective sample size under the weights is below 25% of its size | a few units carry the estimate |
| `weighted_balance` | an absolute standardised mean difference above 0.1 after weighting | the propensity model does not balance the covariates |
| `randomization_balance` | (difference in means) an absolute SMD above 0.1 between arms | the treatment does not look randomised |
| `raw_balance` | never (informational) | imbalance before adjustment |
| `treatment_variation` | (PLR, continuous treatment) less than 5% of the treatment's variance is left after removing what the covariates predict | the estimate rests on little variation |
| `interference` | the data has a network | units may affect each other; these estimators assume they do not |
| `graph_implies_no_effect` | never | the graph says the true effect is zero |

A `warn` check also raises an `AssumptionWarning`.

## Failure modes (each has a test)

1. **Hidden confounding.** With a hidden common cause, every adjustment
   estimator is biased, and no diagnostic in this part can detect it. With a
   graph that shows the hidden cause, `fit` raises `NotIdentified` instead.
2. **Adjusting for the wrong variables.** Adjusting for a collider (a common
   effect of treatment and outcome) biases the estimate; with a graph, `fit`
   refuses the set.
3. **Poor overlap.** The interval widens (1.5 times or more in the test) and
   `overlap`, `propensity_clipping` and `effective_sample_size` warn. The
   overlap-weighted effect avoids this, but answers a different question.
4. **Both models wrong.** AIPW is biased when neither the outcome nor the
   propensity model is right; with either one right it is not (both cases
   tested).
5. **IPW with a wrong propensity model** is biased, and `weighted_balance`
   warns.
6. **Difference in means on observational data** is biased, and
   `randomization_balance` warns.
7. **PLR with heterogeneous effects** estimates
   `E[Var(D|X) tau(X)] / E[Var(D|X)]`, not the ATE. In the test world that
   is 2.45 against an ATE of 1.8. Use `DML(model="irm")` or `AIPW` for the
   ATE of a discrete treatment.

## Coverage

`cf.validate.coverage_study(make_data, make_method, query, n_reps)` simulates
fresh data `n_reps` times, fits, and checks how often the interval covers
the truth. `tests/test_estimation_coverage.py` (marker `slow`) requires the
95% interval's coverage to fall within the central 99% range of
Binomial(R, 0.95) / R, which is 92.4% to 97.4% for R = 500.

All 19 setups are inside their band; the full table (coverage, bias with its
Monte Carlo error, RMSE, and the ratio of the reported standard error to the
spread of the estimates) is in
[benchmarks/results/estimation_coverage.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/estimation_coverage.md),
generated by `benchmarks/estimation_coverage.py`. The setups:

- a linear confounded world (n = 2,000): AIPW for the ATE, ATT and ATC; IPW
  and regression adjustment for the ATE (all models correctly specified);
- a non-linear confounded world: DML(IRM) with boosting;
- the churn world (n = 4,000, binary outcome with an 11% base rate, three
  arms): AIPW with a linear outcome model (wrong: churn follows a Weibull
  hazard, but the propensity model is right) and with boosting;
- the NBA world (n = 4,000, four arms): AIPW and IPW;
- a continuous treatment with a constant effect: DML(PLR), linear and
  boosting;
- a randomised experiment (n = 500): difference in means and regression
  adjustment;
- the overlap-weighted effect (R = 300): AIPW and IPW on a world with weak
  overlap (n = 4,000, 11% of propensities below 1% or above 99%, non-linear
  outcome) and on the NBA world (pairwise weights between two of four arms).

Coverage ranged from 92.3% (PLR with boosting, whose small finite-sample bias
is noted above) to 97.0%, and the standard error matched the spread of the
estimates to within 7% in every setup.

## Reference comparisons

`tests/test_reference_estimation.py` (marker `reference`):

| causal-finder | Reference | Result |
|---|---|---|
| `AIPW`, `DML(model="irm")` | DoubleML `DoubleMLIRM` (ATE and ATTE) | same estimate and standard error (to 1e-10) given the same folds and models, with linear and with boosting outcome models |
| `DML(model="plr")` | DoubleML `DoubleMLPLR` | same estimate and standard error, binary and continuous treatment |
| `DML(model="plr")` | EconML `LinearDML` | same estimate; standard error within 1% (EconML applies a small-sample factor) |
| `IPW` | DoWhy propensity score weighting (normalised weights) | same estimate for ATE, ATT and ATC, with propensities fitted on all rows |
| `RegressionAdjustment` | statsmodels OLS of `y ~ t * (x - mean(x))` with HC0 errors | same estimate; the least-squares part of our standard error equals HC0 |
| `AIPW` | EconML `LinearDRLearner` | within one standard error (EconML fits one outcome model on covariates and treatment, not one per arm) |

DoubleML (BSD-3-Clause) is a reference only, like the others, and is never
imported by library code.
