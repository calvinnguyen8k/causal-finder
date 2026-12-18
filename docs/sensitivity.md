# Sensitivity analysis and refutation tests in causal-finder

Every backdoor estimate rests on "no unmeasured confounding given the
adjustment set", and no test on the data can check it. This page covers the
two kinds of tool that help anyway: **sensitivity analysis** says how strong a
hidden confounder would have to be to change the conclusion; **refuters**
change the data in ways whose effect is known and check that the estimator
follows. Estimators are in [estimation.md](estimation.md); the design is in
[design.md](design.md), Sections 7 and 11 (Phase 3).

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
est = AIPW(random_state=0).fit(ds.data, graph=ds.graph)
q = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))

s = est.sensitivity(q, cf_y=0.03, cf_d=0.03, benchmarks=["engagement"], data=ds.data)
print(s.summary())
print(s.scenarios)  # bounds for each hypothetical confounder

base = ds.data.frame.query("offer == 'none'")["churned_6m"].mean()
print(cf.validate.e_value(est.estimate(q), kind="risk_difference", baseline=base))

print(cf.validate.refute(AIPW(random_state=0), ds.data, q, graph=ds.graph))  # four refuters
```

In this world the fee waiver lowers six-month churn by 3.6 points (the truth is
4.2). The robustness value is 0.040: a hidden confounder would have to explain
4% of the residual variation of both the outcome and the treatment to explain
the effect away. One as strong as `engagement` (the strongest observed
covariate) would move the estimate to somewhere between -5.7 and -1.5 points,
still below zero (the `benchmarked_confounding` check passes). On the risk
ratio scale (0.73), the E-value is 2.1 for the estimate and 1.75 for the
interval limit.

## Which tool when

| Question | Tool | Works with |
|---|---|---|
| How strong must a confounder be, for this regression coefficient? | `cf.validate.linear_sensitivity` | OLS of outcome on treatment and covariates |
| The same, for a doubly robust or DML estimate with any models | `AIPW.sensitivity`, `DML.sensitivity` | ATE, ATT, ATC; any number of arms; partially linear model with discrete or continuous treatment |
| How strong, on the risk-ratio scale, without a model of the confounder? | `cf.validate.e_value` | any estimate with an interval |
| Does the estimator find effects where there are none, depend on irrelevant inputs, or hinge on a few rows? | `cf.validate.refute` and the four refuters | any estimator with `fit`/`estimate` that returns an average effect |

## Linear sensitivity (Cinelli and Hazlett, 2020)

`linear_sensitivity(data, ...)` fits `outcome ~ treatment + covariates` by
OLS (for a discrete treatment, on the units in the two arms of `contrast`)
and reports:

- `stats["partial_r2_yd_x"]`: the share of the outcome's residual variance the
  treatment explains. A confounder explaining all the rest could explain the
  estimate away only if it also explained this much of the treatment.
- `robustness_value`: the partial R-squared a confounder needs with both
  treatment and outcome to reduce the estimate by `100 q` percent;
  `robustness_value_alpha`: to make it insignificant at `alpha`.
- `scenarios`: for each benchmark covariate and multiplier `kd` (`ky`), the
  bound on a confounder `kd` times as strong as the benchmark in explaining
  the treatment and `ky` times in explaining the outcome, and the adjusted
  estimate, standard error, t-statistic and interval. Scenarios can also be
  given directly with `r2dz_x=` and `r2yz_dx=`.

The bias formula is an identity for OLS: with the omitted variable's own
partial R-squared values, the adjusted estimate equals the coefficient from
the regression that includes it (tested to 1e-10). It describes the linear
regression's coefficient; when the effect varies across units or the outcome
model is non-linear, use the general bounds below.

## General bounds for AIPW and DML (Chernozhukov et al., 2022)

For an estimate built from an outcome regression `g` and a Riesz representer
`alpha` (for the ATE, `alpha = 1{T=a}/e_a - 1{T=b}/e_b`), a hidden confounder
`A` changes the estimate by at most

`|rho| * sqrt(cf_y * cf_d / (1 - cf_d)) * sqrt(sigma^2 * nu^2)`

where `sigma^2 = E[(Y - g)^2]`, `nu^2 = E[alpha^2]`, `cf_y` is the share of the
outcome's residual variance that `A` explains, `cf_d` measures how much `A`
changes the Riesz representer (for a binary treatment, roughly the share of
residual variation in treatment odds), and `rho` is the correlation between the
two gaps (`rho = 1` is the worst case). The bound needs no model of the
outcome or treatment beyond the ones the estimator already fitted.

`est.sensitivity(query, cf_y, cf_d, rho, level, null, benchmarks, data)`:

- `scenarios`: bounds on the estimate (`estimate_lower`, `estimate_upper`),
  their standard errors, and one-sided confidence bounds at `level` for each
  end (`ci_lower`, `ci_upper`; together they cover the identified set with
  probability at least `2 level - 1`, so `level=0.95` gives a 90% statement,
  as in DoubleML).
- `robustness_value` and `robustness_value_alpha`: the common strength
  `cf_y = cf_d` at which the bound, or its confidence bound, reaches `null`
  (at the first scenario's `rho`).
- `benchmarks=[...]` with `data=`: refits the estimator without each
  benchmark covariate (or group) and reads off the `cf_y`, `cf_d` and `rho`
  that omitting it implies, as DoubleML's `sensitivity_benchmark` does; a
  scenario "as strong as x" is added, and the `benchmarked_confounding` check
  warns if any such confounder would make the estimate compatible with `null`.

The `robustness_value` check is informational (it always passes); the verdict
comes from comparing it with the benchmarks, which is a judgement about the
domain: is a confounder as strong as the strongest measured covariate
plausible?

**Known truth.** In a world with a hidden confounder `u`, the estimator that
ignores `u` is biased (its interval excludes the truth). With `u`'s own
strength and correlation, one bound equals the estimate that adjusts for `u`;
with `rho = 1`, the confidence bounds contain the true effect
(`tests/test_sensitivity.py`). Over 400 replicates of 5,000 rows, each
one-sided 95% limit covered its population bound in 93.5% of replicates, the
same as the plain AIPW interval in that design
(`tests/test_estimation_coverage.py`).

**DoubleML.** Given the same folds and nuisance models, the bounds on the
estimate, the robustness value and the benchmark strengths equal DoubleML's
(ATE, ATT and the partially linear model). The two bounds' standard errors are
the same two numbers, exchanged: DoubleML 0.11 combines the bias term's
influence function with the estimate's score divided by its Jacobian, which is
negative, so it effectively computes the variance of `theta + bias` for the
lower bound. We use the influence function of `theta - bias` for the lower
bound. In a Monte Carlo built so that the two differ, the empirical variances
were closer to ours (the order of the two variances matched ours, not
DoubleML's), but the difference is small and the evidence was not decisive;
the robustness value at a confidence bound (`rv_alpha`) differs from
DoubleML's for the same reason.

## E-values (VanderWeele and Ding, 2017)

`e_value(estimate, ci=None, kind="rr", ...)` gives the minimum risk ratio a
hidden confounder would need with both treatment and outcome to explain the
estimate away (`e_value`), or to move the interval limit closest to the null
to it (`e_value_ci`, 1 when the interval already includes the null). Pass a
result to use its estimate and interval. `kind` converts other scales to risk
ratios: odds and hazard ratios (`rare=` says whether the outcome is under
about 15%), standardised mean differences (`RR = exp(0.91 d)`), mean
differences (`sd=`), and risk differences (`baseline=`, the control arm's
risk). All but `"rr"` are approximations. The values equal DoWhy's
`EValueSensitivityAnalyzer`.

## Refuters

| Refuter | What it changes | What should happen | Catches |
|---|---|---|---|
| `placebo_treatment` | permutes the treatment | estimates centre on zero | effects found where none exist (leakage, bugs, overfitting) |
| `placebo_outcome` | permutes the outcome | estimates centre on zero | the same, from the outcome side |
| `random_common_cause` | adds an independent normal covariate to the adjustment set | the estimate moves by less than half a standard error | dependence on irrelevant inputs |
| `data_subset` | refits on random subsets (80% by default) | estimates centre on the full-data estimate | results that hinge on a few rows, or drift with sample size |

Each refits a clone of the estimator with the same settings, so the original
is untouched. A refuter warns when its expectation fails. The placebo
refuters also report a permutation p-value of the original estimate against
the placebo estimates. A correct estimator passes all four on known worlds;
stub estimators with a constant bias, a bias per covariate, or a bias that
grows with the sample size fail the refuter meant to catch them
(`tests/test_refute.py`). Conclusions agree with DoWhy's placebo, random
common cause and subset refuters.

**What refuters cannot do.** None of them detects an unmeasured confounder:
permuting the treatment removes the confounding along with the effect. Use the
sensitivity analysis for that.

## Failure modes

- Sensitivity analysis is only as good as the judgement of what confounding
  is plausible. The benchmarks compare with observed covariates, which helps
  only if the hidden confounder is no stronger than the strongest of them.
- The general bounds assume the nuisance models are learned well (as for AIPW
  and DML); with poor overlap, `nu^2` is large and the bounds are wide.
- Linear sensitivity is about the OLS coefficient. Under effect heterogeneity
  that coefficient is a variance-weighted average of effects, not the ATE.
- E-value conversions from odds ratios, hazard ratios and mean differences are
  approximations, and the risk-difference conversion ignores the uncertainty
  in the baseline risk.
- Refuters use 10 to 20 refits by default; the thresholds account for that
  number, but a borderline result deserves more refits.

## References

- Cinelli, C. and Hazlett, C. (2020). Making sense of sensitivity: extending
  omitted variable bias. *JRSS B*, 82(1).
- Chernozhukov, V., Cinelli, C., Newey, W., Sharma, A. and Syrgkanis, V.
  (2022). Long story short: omitted variable bias in causal machine learning.
  NBER working paper 30302.
- VanderWeele, T. and Ding, P. (2017). Sensitivity analysis in observational
  research: introducing the E-value. *Annals of Internal Medicine*, 167(4).
- Reference implementations used in tests: PySensemakr (MIT), DoubleML
  (BSD-3-Clause), DoWhy (MIT).
