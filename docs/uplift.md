# Heterogeneous effects and uplift in causal-finder

This page covers the CATE learners, the uplift metrics and the calibration
check: what each assumes, how to evaluate a model honestly, how each fails,
and how they compare with CausalML and EconML. Average effects are in
[estimation.md](estimation.md); the design is in [design.md](design.md),
Sections 4.3, 9 and 11 (Phase 3).

The examples use the synthetic `nba_nbo` world for **next best offer** (NBO,
the product-offer case of next best action, NBA): choosing, for each
customer, the offer that raises their chance of taking up a product the
most, or no offer. The treatment `offer` is `none`, `credit_card`,
`personal_loan` or `savings_plus`, and `converted` is 1 if the customer took
up a product. See
[the banking examples](introduction/example-worlds.md#the-banking-examples-churn-next-best-offer-campaign-tests).

```python
import causal_finder as cf
from causal_finder.estimation import DRLearner, cate_calibration
from causal_finder.evaluate import uplift_report

# offers given at random, as in a test: Qini, AUUC and uplift in the top 10% need that
ds = cf.simulate.worlds.nba_nbo(n=16_000, randomized=True, random_state=5)
train, test = ds.split(0.5, random_state=0)
q = cf.Uplift("offer", "converted", arms=("credit_card", "personal_loan", "savings_plus"), control="none")
res = DRLearner(final_model="boosting", random_state=0).fit(train.data).estimate(q)

scores = res.predict(test.data)  # one column per offer: predicted uplift against no offer
best = scores.idxmax(axis=1).where(scores.max(axis=1) > 0, "none")  # next best offer per customer
print(uplift_report(res, test.data))  # Qini, AUUC, uplift in the top 10%, per offer (held-out rows only)
print(cate_calibration(res, test.data, arm="credit_card").summary())  # warns: real differences are 1.5 times those predicted
```

On this world's held-out customers, offering each customer the offer with the
largest predicted uplift gives a true conversion rate of 19.7%, against 17.7%
for the best single offer (credit card for everyone) and 7.3% for no offer
(`tests/test_cate.py`).

If your customers were chosen by a targeting rule, leave out `uplift_report` and
use `cate_calibration`, which adjusts for the traits in the data. See
[below](#evaluating-uplift-honestly).

## Learners

Each learner estimates `tau_k(v) = E[Y(k) - Y(control) | V = v]` for every arm
`k` against one control arm (`control=`, default the first arm). `V` are the
effect modifiers (`effect_modifiers=`, default the adjustment set). The
adjustment set is chosen as for the average-effect estimators (from `graph=`,
`covariates=` or the data's covariates).

| Learner | How | Effect modifiers | Pointwise intervals | Main ways to fail |
|---|---|---|---|---|
| `SLearner` | one outcome model with the arm as a feature | must include the adjustment set | no | a model without arm interactions (linear) gives one effect for everyone; regularisation shrinks effects |
| `TLearner` | one outcome model per arm | must include the adjustment set | no | the difference of two separately fitted models is noisy, worst with unequal arm sizes |
| `XLearner` | imputed effects from cross-fitted outcome models, regressed on `V` in each arm, combined by the arm probability given `V` | any subset | no | inherits the outcome models' errors |
| `RLearner` | residual-on-residual loss with cross-fitted `E[Y|X]` and propensity | any subset | no | final model must accept `sample_weight`; unstable when propensities are near 0 or 1 |
| `DRLearner` | regression of doubly robust pseudo-outcomes on `V` | any subset | yes, with `final_model="linear"` (the default) | high-variance pseudo-outcomes under poor overlap |

All need the assumptions of the average-effect estimators (no unmeasured
confounding given the adjustment set, positivity, no interference), plus
effect modifiers that the treatment does not affect: with `graph=`, `fit`
refuses a modifier that is a descendant of the treatment.

**Queries.** `Uplift(treatment, outcome, arms, control)` returns a frame with
one column per arm; `CATE(treatment, outcome, (a, b), by=V)` returns one
contrast, including between two non-control arms. `by` must be the effect
modifiers the learner was fitted with. `DRLearner` also answers `ATE` (the
mean of its pseudo-outcomes, which is the AIPW estimate).

**Intervals.** With a linear final stage the DR learner's CATE is linear in
`V`, with heteroskedasticity-robust standard errors:
`DRLearner.coefficients(arm)` gives the coefficients and
`DRLearner.predict_interval(data, arm)` gives pointwise intervals for new
units. In the coverage test those intervals covered the true `tau(v)` at the
nominal rate at three fixed points over 400 replicates. The other learners
report no pointwise intervals (`pointwise_intervals` check, `not_run`); judge
them with the calibration check on held-out data.

**Predictions.** `result.estimate` holds predictions for the rows the learner
was fitted on and is labelled as such. `result.predict(data)` predicts for new
units (a `CausalData` or a `DataFrame` with the effect-modifier columns).

## Evaluating uplift honestly

`cf.evaluate.uplift_report(result, test_data)` reports, for each arm, on the
units in that arm or the control:

- `qini`: area between the Qini curve and random targeting, per treated unit
  (Radcliffe, 2007). About 0 for random scores; `u / 8` for a perfect ranking
  where half the units have uplift `u`.
- `auuc` and `auuc_random`: area under the uplift-gain curve, and its value
  for random targeting (half the observed difference in means).
- `uplift_top_k`: treated minus control mean in the top `k` share, with a
  standard error.

It raises `LeakageError` when `test_data` shares rows with the rows the result
was fitted on, unless `allow_in_sample=True` (then the report says
`in_sample`). For an outcome where lower is better, such as churn, pass
`higher_is_better=False`, so the ranking puts the largest predicted reduction
first.

These curves compare treated and control units within each segment, so they
are causal only when treatment was randomised in the evaluation data. On
observational data use the calibration check, which adjusts for confounding.

Lower-level functions: `uplift_curves` (counts, lift, CausalML's cumulative
gain and Qini curve), `qini_coefficient`, `auuc`, `uplift_at_k`; and, for
simulations with known truth, `pehe`, `rank_correlation` and `policy_value`.

## Calibration

`cf.estimation.cate_calibration(result, test_data)` cross-fits doubly robust
pseudo-outcomes `phi` on the held-out units (so it works on observational
data) and regresses them on the result's scores `S`:

- `phi ~ b1 + b2 (S - mean S)`: `b1` is the ATE. `b2` is 1 when score
  differences match effect differences in size, between 0 and 1 when the
  scores are too spread out, and 0 when they track no real heterogeneity
  (best linear predictor; Semenova and Chernozhukov, 2021).
- Group effects (GATES): the mean of `phi` in each quantile group of `S`;
  a useful model gives increasing group effects.

The checks `heterogeneity_detected` (is `b2 > 0` at the 5% level?) and
`calibration` (does `b2`'s 95% interval contain 1?) summarise them. Tested:
true scores give `b2` near 1 and increasing group effects; noise gives no
detected heterogeneity; scores twice as spread out as the effects give
`b2` near 0.5. The function lives in `estimation` because it needs the
cross-fitted nuisance models.

## Failure modes (each has a test)

1. **An S-learner with a linear model** gives the same effect for every unit;
   its PEHE equals the spread of the true effects.
2. **Scoring on training rows** flatters a model; the metrics refuse.
3. **Ranking churn reductions with `higher_is_better=True`** inverts the
   Qini curve; the test shows the sign flip.
4. **Effect modifiers affected by the treatment** do not give causal effects;
   with a graph, `fit` refuses them.
5. **Weak heterogeneity** is hard to rank: in the NBA world the credit-card
   uplift (which varies with age and digital use) ranks well (rank
   correlation with the true CATE above 0.7), while the personal-loan and
   savings uplifts, which vary less, rank weakly (above 0.2).

## Reference comparisons

`tests/test_reference_cate.py` (marker `reference`):

| causal-finder | Reference | Result |
|---|---|---|
| `TLearner`, `SLearner` (least squares) | CausalML `BaseTRegressor`, `BaseSRegressor` | identical predictions |
| `XLearner`, `RLearner` (least squares) | CausalML `BaseXRegressor`, `BaseRRegressor` | correlation above 0.999 |
| `DRLearner` | CausalML `BaseDRRegressor`, given the same propensities | correlation above 0.99 |
| `DRLearner` | EconML `LinearDRLearner`, same folds | correlation above 0.99; slope within one standard error |
| `uplift_curves` | CausalML `get_qini`, `get_cumgain` | identical curves |

**Where CausalML disagrees.** With its default propensity model (elastic net,
clipped at 0.001), CausalML's `BaseDRRegressor` was far from the truth in the
linear confounded world: PEHE of 2.7 to 7.3 over three seeds against the true
effect's spread of 1, while ours was 0.10. Given the true propensities,
CausalML's PEHE was 0.08 and its predictions matched ours (correlation
0.9999). The 0.001 clip lets a few units with near-zero propensity dominate
the pseudo-outcomes. causal-finder clips at 0.01 and reports the share
clipped.

CausalML (Apache-2.0) is a reference only. In CI it is installed without its
dependencies (`pip install --no-deps causalml forestci xgboost`, plus
`pathos`), because its full dependency set pulls in GPU libraries the
comparisons do not need.
