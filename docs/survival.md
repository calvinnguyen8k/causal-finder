# Time to churn: survival effects with censoring in causal-finder

Churn is a customer leaving the bank: closing their accounts or moving their
money elsewhere. In the synthetic `churn` world used here, the treatment
`offer` is a retention offer meant to prevent it (see
[the banking examples](introduction/example-worlds.md#the-banking-examples-churn-next-best-offer-campaign-tests)).
Churn can be studied as yes/no ("churned within six months") or as a time to
an event. The second view keeps customers whose follow-up ended early: they
are **censored**, not non-churners. This page covers the estimators for
`SurvivalEffect` queries (design.md, Phase 3b). Backdoor estimators for the
yes/no view are in [estimation.md](estimation.md).

```python
import causal_finder as cf
from causal_finder.estimation import KaplanMeierEffect, SurvivalAIPW

# offers are targeted (confounded), and customers drop out of the data, less engaged ones more often
ds = cf.simulate.worlds.churn(n=20_000, dropout=0.04, dropout_by=1.0, random_state=0)

q = cf.SurvivalEffect("offer", "churn", contrast=("fee_waiver", "none"), horizon=6.0, measure="risk")
est = SurvivalAIPW(horizon=6.0, random_state=0).fit(ds.data)
print(est.estimate(q))                                   # change in the probability of churning by month 6
print(est.estimate(cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0, measure="rmst")))
print(ds.truth.answer(q))                                # the true effect, from every customer's latent churn time
```

The time-to-event variable is declared on the data
(`VariableSpec("churn", "time_to_event", duration="months_observed", event="churned")`);
the estimators find it, or take `outcome=`.

In this world, a fifth of the customers without the offer, and a third of
those with the fee waiver, are censored before month 6. Results (truth in
brackets):

| Estimator | Risk difference at 6 months | Restricted mean, months gained by 6 |
|---|---|---|
| `SurvivalAIPW` | −4.7 points, 95% CI −6.1 to −3.4 [−4.5] | 0.15, 95% CI 0.11 to 0.19 [0.12] |
| `KaplanMeierEffect` (ignores confounding) | −3.2 points | 0.10 |
| AIPW on "churn seen by month 6" (censored counted as non-churners) | −3.8 points | — |

## Measures

`SurvivalEffect(treatment, outcome, contrast, horizon, measure)`:

| `measure` | Quantity |
|---|---|
| `"survival"` | `P(T(arm) > h) − P(T(reference) > h)` |
| `"risk"` | `P(T(arm) ≤ h) − P(T(reference) ≤ h)`, minus the survival difference |
| `"rmst"` | `E[min(T(arm), h)] − E[min(T(reference), h)]`, the restricted mean survival time difference (time gained before the horizon) |

The restricted mean summarises the whole curve up to the horizon and does
not rest on proportional hazards (Royston and Parmar, 2013).

## Which estimator when

| Estimator | Valid when | Uncertainty |
|---|---|---|
| `KaplanMeierEffect` | treatment randomised; censoring independent of the event within each arm | Greenwood, and the Klein-Moeschberger variance for the restricted mean |
| `SurvivalIPW` | the propensity and censoring models are right | influence function treating the weights as known: conservative (see below) |
| `SurvivalAIPW` (recommended) | the event model is right, **or** the propensity and censoring models are | influence function; valid when all are learned well enough |

All three need non-informative censoring: given the covariates and the arm,
being censored says nothing about when the customer would churn. The
weighting estimators also need positivity of follow-up (everyone could stay
uncensored to the horizon); `censoring_weights` warns when the probability of
staying uncensored gets small and reports how many weights were capped at
`1 / censoring_clip`.

**How the weighting estimators model time.** Follow-up up to the horizon is
cut into `n_intervals` equal intervals (default 12). In each arm, a Poisson
regression of the event count on the covariates and the interval, with the
time at risk in the interval as exposure, gives each customer a constant rate
per interval (a piecewise exponential model); the censoring rate is modelled
the same way (`censoring_model=None` assumes it does not depend on the
covariates). Survival, censoring and the integral in the doubly robust
correction are then exact in continuous time, so a customer censored part-way
through an interval is used correctly. The design document planned
discrete-time classifiers on person-period rows; they treat a customer
censored inside an interval as surviving it, and in the Monte Carlo checks
that left a bias of about a quarter of a standard error under dependent
censoring that shrank only slowly with more intervals. The Poisson version
removed it (see Validation). `event_model` and `censoring_model` are
`"linear"` (Poisson GLM), `"boosting"` (gradient boosting with Poisson loss)
or a scikit-learn regressor that accepts `sample_weight`.

Nuisance models are cross-fitted. Hazard models are fitted for each horizon
the first time it is asked for (or at `fit` with `horizon=`) and cached.

## Failure modes

- **Treating censored customers as non-churners.** The yes/no outcome
  "churn seen by the horizon" is the effect on *observed* churn, which mixes
  the offer's effect with who drops out. In the test world the limit is
  known from the latent times, and AIPW on that outcome converges to it, not
  to the effect on churn.
- **Censoring that depends on covariates, ignored.** `SurvivalIPW` with
  `censoring_model=None` is badly biased when less engaged customers both
  churn more and drop out more; with the censoring model it is not.
  `SurvivalAIPW` is protected as long as the event model is right.
- **Kaplan-Meier with confounding**: biased like any unadjusted comparison;
  its `balance` check warns.
- **Horizon beyond follow-up**: `follow_up` fails when no one in an arm is
  followed beyond the horizon, and warns below 20.
- **Informative censoring given the covariates** (customers who are about to
  churn leave the data first) cannot be detected or corrected.

## Validation

Known truth comes from every customer's latent churn time in the churn world
(tests/test_survival.py):

| Check | Result |
|---|---|
| Kaplan-Meier, hand-worked example | exact survival, Greenwood variance and restricted mean |
| Kaplan-Meier without censoring | equals the empirical survival, its binomial variance, and the mean and variance of `min(T, h)` |
| yes/no and time to churn agree | without censoring before the horizon, Kaplan-Meier at 6 months is exactly one minus the share churned by month 6 in each arm; the doubly robust risk difference is within half a standard error of AIPW on the yes/no outcome |
| `SurvivalAIPW`, confounding with and without dependent censoring | survival, risk and restricted-mean differences within the interval, for two contrasts |
| ignoring censoring | converges to the biased limit predicted from the latent times, not the truth |
| coverage, 200 replications, independent censoring | survival 97.5%, restricted mean 98.5% |
| coverage, 200 replications, censoring depending on engagement | survival 95.0%, restricted mean 92.0%; mean error −0.0014 (Monte Carlo SE 0.0015) |
| `KaplanMeierEffect` coverage, randomised, 300 replications | survival 94.3%, restricted mean 93.3% |
| `SurvivalIPW` coverage | 100%: its interval is conservative (standard error about 1.6 times the actual spread) |

Intervals target the superpopulation while the truth is the effect in the
sample at hand, so some over-coverage is expected.

Reference (tests/test_reference_survival.py): Kaplan-Meier curves equal
lifelines' `KaplanMeierFitter` exactly (with ties, censoring and weights),
the Greenwood sum reproduces its log(−log) interval, and the restricted mean
equals `lifelines.utils.restricted_mean_survival_time`.

## Not yet included

- Conditional effects (by covariates) through pseudo-observations or
  survival learners, and uplift ranking on restricted mean survival time.
- ATT and ATC populations (`population="all"` only).
- Competing risks (for example closing the account versus moving it).
