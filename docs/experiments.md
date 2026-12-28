# Campaign experiments and instrumental variables in causal-finder

This page covers two things that belong together: the **campaign experiment**
estimator for a selection-method by holdout test (the B1 to B4 design of
[design.md](design.md), Section 10), and the **instrumental-variable**
estimators it relies on when contact did not follow the plan. Backdoor
estimators are in [estimation.md](estimation.md).

A campaign test checks whether a marketing campaign (for example a call or
message promoting a product) works: a random holdout group of the selected
customers is not contacted, and outcomes such as whether the customer took
up the product are compared with the contacted group.

## A campaign test with contaminated holdouts

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

# rule arm and model arm, 20% holdouts in each; 5% of rule holdouts and 15% of
# model holdouts were contacted anyway, mostly customers likely to convert
ds = cf.simulate.worlds.campaign_2x2(
    holdout_share=0.2, contamination={"rule": 0.05, "model": 0.15}, contamination_by="baseline", random_state=0
)
print(ds.design)  # FactorialCampaign(selection="selection_arm", assigned="group", contacted="contacted", ...)

res = CampaignEstimator(ds.design, adjust="lin", naive=True).fit(ds.data).estimate()
print(res.table())          # one row per quantity: estimate, se, interval, estimand, causal, note
print(res.diagnostics)      # contamination, who was contaminated, first stage, balance, sample ratio, ...
print(ds.truth.per_arm)     # the true ITT, CACE, per-protocol limit, ... for each arm
```

With your own data, describe the test and pass the design to the estimator:

```python
# template: needs your own data frame (df) and column names
design = cf.FactorialCampaign(
    selection="selection_arm",   # how the customer was picked: "rule" or "model"
    assigned="group",            # "holdout" or "campaign" (Z)
    contacted="contacted",       # 0/1, what actually happened (D)
    reference_arm="rule",        # model effect = model minus rule
    planned_holdout_share=0.2,   # for the sample ratio check
    score="model_score",         # optional, for the "who was contaminated" check
)
data = cf.CausalData(df, treatment="contacted", outcome="converted", covariates=pre_period_columns)
res = CampaignEstimator(design, adjust="lin").fit(data).estimate()
```

Covariates must be measured before assignment. They are used for Lin
adjustment and for the balance checks, never to select comparisons.

Selected rows from the example (estimate, standard error, 95% interval; the
truth is in brackets):

| Quantity | Estimate | 95% interval | Truth |
|---|---|---|---|
| campaign effect (rule), ITT | 0.022 | 0.011 to 0.034 | 0.026 |
| campaign effect (model), ITT | 0.064 | 0.054 to 0.074 | 0.060 |
| campaign effect (model), CACE | 0.075 | 0.063 to 0.087 | 0.070 |
| per-protocol (model), naive | 0.087 | 0.077 to 0.098 | 0.082 (its biased limit) |
| **model effect (model − rule), ITT** | **0.042** | 0.027 to 0.057 | 0.034 |
| model effect (model − rule), CACE | 0.051 | 0.035 to 0.068 | 0.042 |
| selection difference (model − rule), holdouts, descriptive | −0.041 | −0.055 to −0.028 | −0.034 |
| campaign groups (model − rule), descriptive | −0.001 | −0.009 to 0.007 | −0.000 |

Reading it: the model's customers convert *less* without the campaign (the
selection difference is negative), so comparing the two campaign groups
(B4 − B2) shows nothing, yet the campaign works much better on the model's
picks: the model effect is +4.2 points per contacted-group customer. The
per-protocol number overstates the model arm's effect by about 1.2 points
because the holdouts who were dropped were the likely converters. The checks
that warn say exactly that: contamination in both arms, contaminated holdouts
unlike clean ones (largest standardised difference 0.9), a 9.5-point
contamination gap between arms, and a complier-share gap that makes the CACE
model effect compare different populations.

## What each row is

| Row | Estimand | Causal? | Valid under |
|---|---|---|---|
| `campaign effect (arm), ITT` | effect of being assigned to the campaign, as executed (B2 − B1, B4 − B3) | yes | A1 |
| `relative lift (arm), ITT` | ITT / holdout rate (binary outcomes; delta-method error) | yes | A1 |
| `incremental total (arm), ITT` | ITT × customers in the campaign group | yes | A1 |
| `campaign effect (arm), CACE` | effect of contact on compliers | yes | A1, exclusion, monotonicity |
| `campaign effect (arm), rollout` | the campaign as delivered against contacting nobody; interval over `leaked_response` | yes | A1, exclusion, monotonicity, response of contacted holdouts in the stated range |
| `model effect (arm − ref), rollout` | difference in rollout effects: what rolling out the model's picks adds over the rule's | yes | the same, and A2 |
| `model effect (arm − ref), ITT` | difference in campaign effects: the targeting policies as executed | yes | A1, A2 |
| `model effect (arm − ref), CACE` | difference in complier effects | yes, but compares different complier groups when compliance differs | A1, A2, exclusion, monotonicity |
| `selection difference (arm − ref), holdouts` | B3 − B1: who each method picked | **no** | — |
| `campaign groups (arm − ref)` | B4 − B2: mixes baseline and uplift differences | **no** | — |
| `per-protocol (arm)`, `as-treated (arm)` | only with `naive=True` | **no**: biased unless contamination and non-delivery are random | — |

A1: holdout assigned at random within each arm. A2: arms drawn from the same
base over the same period. A3: same outcome definition everywhere. The
result lists these and the IV assumptions in `res.assumptions`.

**How it is estimated.** All arms are fitted together: the ITT by one least
squares regression with, per arm, a constant, the assignment and (with
`adjust="lin"`) centred covariates and their interactions with assignment
(Lin, 2013). This is the saturated `Y ~ S × Z` regression, so each arm's ITT
is exactly its difference in means (or its Lin-adjusted version), and the
HC2 error of each arm is exactly the Neyman variance. The CACE uses two-stage
least squares with, per arm, contact instrumented by assignment. Because the
arms share one robust covariance, the model effect's error is right also when
clusters (`cluster=`, for example a customer in several waves) span arms; with
independent arms it equals the two arms' errors combined.

**Small groups.** Intervals use the t distribution with the customers of the
smallest group a row compares, minus its fitted coefficients, as degrees of
freedom, or its clusters minus 1. From about 200 per group this is the normal
interval. In 300 simulated tests each with 2, 5 or 10 holdouts, or 5, 10 or 25
clusters, per group, 95% intervals of the ITT, CACE and model effect held the
truth in 94% to 100%. A holdout group too small for an error of its own (one
customer, or with `adjust="lin"` no more customers than fitted coefficients)
gets the campaign group's spread: that is an assumption, not something its data
show. If whole clusters were assigned, a covariate that varies only between them,
such as a branch's size, takes a degree of freedom, and one that varies partly
between them takes that part of one.

A cluster far larger than the others decides the result almost alone. With shares
`p` of a group's customers, its clusters are worth `1 / sum(p²)` equal ones, and
that number sets the degrees of freedom. The `clusters` check warns if it is below
20 in a group. With 19 branches of 20 customers and one of 400 in each group,
intervals held the truth in 97% or more of 150 simulated tests; counting 20
branches, in 76%. `ABTest` and `TwoStageLS` use the same rule.

## When holdouts were contacted: which number decides

A contacted holdout is an accident of the test. A rollout has no holdouts, so
its effect is the campaign against contacting nobody. With contact rates `p1`
(campaign) and `p0` (holdouts) in an arm,

`rollout = ITT × (1 + r × p0 / (p1 − p0))`,

where `r` is how strongly contacted holdouts responded relative to compliers.
At `r = 0` this is the ITT, at `r = 1` the CACE times the delivery rate. `r` is
not identified, so the interval covers `leaked_response` (0 to 2 by default),
each arm on its own. If the arms leaked at different rates, the ITT model
effect can be positive for a model that adds nothing, and more customers make
that error more certain, not less.

`res.verdict()` turns the rows into fixed answers, including "cannot say" and
"do not use". Usage, incomplete contact records and failure modes are in the
[experiments README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#when-holdouts-were-contacted-the-rollout-effect-and-the-verdict);
the reasoning is in [design.md](design.md), Section 10.12.

**A real leak: Job Corps.** The US Job Corps trial offered training to
randomly chosen young people. In the first year 51% of those **not** offered it
trained anyway, somewhere, and 15% of those offered it did not. Reading
"trained in year one" as contact and weekly earnings in year four as the outcome
(9,240 people):

| Question | Answer, dollars a week |
|---|---|
| what did being offered training add, in this trial? (ITT) | +16 (8 to 24) |
| what did training add for people whose training followed the offer? (CACE) | +47 (24 to 71) |
| what does training as delivered add, against **no** training? (rollout) | +40 (8 to 96) |

With half the holdouts trained, the ITT is far too small for the third question,
and the third interval is wide because nobody knows how much the trained
holdouts gained. This shows the method on a real leak. It is not evidence that
the answer is right: the truth is unknown, and training found elsewhere may
differ from Job Corps training. Data: `JC` in the R package
[causalweight](https://github.com/cran/causalweight) (MIT licence), from
Schochet, Burghardt and Glazerman (2001).

## Checks

| Check | Warns when |
|---|---|
| `contamination[arm]` | more than `contamination_threshold` (2%) of holdouts were contacted; gives the count and a Wilson interval |
| `non_delivery[arm]` | more than `non_delivery_threshold` (30%) of campaign customers were not contacted |
| `who_contaminated[arm]` | contaminated and clean holdouts differ on covariates or the model score (standardised differences above 0.1); not run below 20 of either |
| `first_stage[arm]` | the robust first-stage F is below `weak_f` (10); the CACE interval is then the Anderson-Rubin set |
| `holdout_balance[arm]` | pre-period covariates differ between holdout and campaign (A1) |
| `sample_ratio[arm]` | the holdout share differs from the plan (exact binomial test, p below 0.001) |
| `contamination_gap[arm − ref]` | contamination differs between arms (p below 0.05 and more than 0.5 points) |
| `cace_interaction[arm − ref]` | complier shares differ by more than 2 points |
| `arm_overlap` | some customers were picked by more than one method (`selected_by_both`) |
| `contact_records[arm]` | some customers have no contact record; the CACE and rollout intervals then cover both extremes |
| `timing` | contacts dated before assignment or after the outcome window |

## Failure modes

- **Exclusion fails** (the holdout flag also suppresses other messages): the
  CACE converges to `ITT_Y / ITT_D`, not the compliers' effect
  (`truth.per_arm["wald_limit"]` shows where). The ITT is unaffected. No check
  can detect this; it is listed as untestable.
- **Defiers** (contacted *because* they were held out): the first stage
  counts compliers minus defiers and the ratio is not a complier effect in
  general.
- **Weak first stage** (contamination and non-delivery so large that
  assignment barely changes contact): Wald intervals under-cover; the table
  switches to the Anderson-Rubin set, which can be unbounded.
- **Not identified at all:** the effect of contact on always-takers (the
  contaminated holdouts), and so the effect of contact on everyone.
- **A rule arm that is not random** only evaluates the model on the rule's
  population; Qini on the arm (Section [uplift.md](uplift.md)) is a clean
  test of the model's ranking only if that arm was selected at random.

## Instrumental variables

`TwoStageLS(instrument, covariates=None, cov_type="HC1", cluster=None,
weak_f=10, interval="auto")` estimates the effect of one endogenous treatment
with one or more instruments (categorical instruments are one-hot encoded).
`Wald(instrument)` is the ratio `ITT_Y / ITT_D` for one binary instrument,
with `.components` giving both parts. Both answer `cf.ATE(treatment, outcome,
(1, 0))` queries; the result carries a `first_stage` check (robust F) and an
`anderson_rubin` check (shape of the 95% set). With `interval="auto"` the
interval is the Anderson-Rubin set when the instrument is weak; `.anderson_rubin(level)`
returns it as an `ARSet` (`bounded`, `union` of two rays, `unbounded`, `empty`, or
`disjoint` pieces with several instruments). For one instrument the set is
solved exactly; for several, the whole line is scanned (mapped to a finite
interval around the estimate) and each boundary refined by root finding.
With `cluster`, the Wald interval uses the t distribution and the
Anderson-Rubin set Hotelling's. What counts is not how many clusters there are but
how many decide the estimate: 3 holdout branches next to 60 others are about 3,
not 63. In 300 to 400 simulated datasets each, with 1 or 3 instruments that vary
mostly between clusters, 95% sets held the truth in 93% to 97% with 10 to 100
clusters, and Wald intervals in 93% to 99%, also with 2, 3 or 5 clusters on one
side. The `clusters` check warns below 20 that decide. With so few, one instrument
with more than two values gets the Anderson-Rubin set by default: with one very
large cluster its Wald interval held the truth in 83% to 87%.

Assumptions: the instrument is as good as random given the covariates;
exclusion; monotonicity (for the complier reading); relevance (the only one
the data can check). With a binary instrument and heterogeneous effects the
estimate is the compliers' average effect, not the average effect.

## Planning a test: power, MDE and sample size

Before a campaign runs, `cf.experiments.power` says whether the test can
detect each campaign effect and, above all, the model effect
`(B4 - B3) - (B2 - B1)` ([design.md](design.md), Section 10.9).

```python
from causal_finder.experiments import CampaignPlan, power

plan = CampaignPlan(
    arms={"rule": 20_000, "model": 20_000},
    holdout_share=0.2,
    baseline=0.05,
    effect={"rule": 0.010, "model": 0.015},
    reference_arm="rule",
)
print(power(plan).summary())
```

| Quantity | Assumed effect | SE | Power | MDE (80%) | Customers needed |
|---|---|---|---|---|---|
| campaign effect, rule | 1.0 pt | 0.39 pt | 72% | 1.10 pt | 48,350 |
| campaign effect, model | 1.5 pt | 0.40 pt | 97% | 1.10 pt | 21,870 |
| campaign effect, pooled | 1.25 pt | 0.28 pt | 99% | 0.77 pt | 15,610 |
| **model effect** | 0.5 pt | 0.56 pt | **15%** | 1.58 pt | 390,226 |

The model effect adds the variances of two arms, so its standard error is
about 1.4 times one arm's and twice the pooled campaign effect's: at the
same effect size it needs about four times the customers of the pooled
effect, and it is usually smaller. The levers are size, holdout share
(variance grows with `1/h + 1/(1-h)`: 4 at 50%, 6.25 at 20%, 11.1 at 10%),
pre-period covariates (`r2`, analysed with `adjust="lin"`) and less
contamination (the ITT shrinks with the complier share).

The formula is the test `CampaignEstimator` runs: a Wald test with unpooled
(HC2) variances, `Var = deff (1 - R2) (v0 / (n h) + v1 / (n (1 - h)))` per
arm, `v = mu (1 - mu)` for rates. MDE and size are solved exactly (for rates
the variance depends on the effect). `method="simulate"` instead runs the
estimator on simulated tests. For a mean or a ratio it takes one standard
deviation for both groups: an effect that multiplies amounts, such as +4% on
every fee, also raises the spread, and the true power is a little lower (77%
instead of 79% in one benchmark plan).

**With contacted holdouts**, `power(plan, estimand="rollout")` plans for the
rollout effect. Its interval spans a range of responses, so its power is that
of the least favourable end of the range, and `mde_floor` gives the smallest
effect that a test of any size could confirm. In a test of 50,000 customers per
arm that finds a 1-point model effect 79% of the time without a leak, contacting
10% of the holdouts cuts that to 24%. Example in the
[experiments README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#when-you-expect-some-holdouts-to-be-contacted).

Not offered: "observed power" after a test, which is a function of the
p-value. `CampaignResult.mde()` gives the achieved sensitivity instead.

## Variance reduction: CUPED and CUPAC

Pre-period data shrink the variance of the ITT without moving it, because
assignment was random ([design.md](design.md), Section 10.10). Three ways in
`cf.experiments`:

| | What it adjusts for | When |
|---|---|---|
| `CampaignEstimator(adjust="lin")` | the covariates, one slope per group (Lin, 2013); with the pre-period outcome this is CUPED, and never less efficient asymptotically | a few covariates with linear signal |
| `CampaignEstimator(adjust="cupac")` | one covariate: a cross-fitted prediction of the outcome from the covariates (CUPAC; MLRATE) | non-linear signal, many covariates |
| `cuped(data, outcome, covariates, groups=...)` | the textbook transform: an adjusted outcome column and `theta` | dashboards, matching another A/B tool |

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

ds = cf.simulate.worlds.campaign_2x2(
    n_base=60_000, volume=6_000, holdout_share=0.5, outcome="continuous", pre_period=0.8, random_state=0
)
data = cf.CausalData(ds.data.frame, treatment="contacted", outcome="spend", covariates=["pre_period"])
res = CampaignEstimator(ds.design, adjust="lin").fit(data).estimate()
print(res.diagnostics["variance_reduction[model]"].message)
```

`variance_reduction[arm]` compares the adjusted and unadjusted standard
errors; its `variance_reduction` value is the `r2` to plan the next test
with. With `missing="indicator"`, customers without a pre-period stay in,
with a missing flag.

The covariates must be measured before assignment: a balance measured after
the first contact absorbs part of the effect and biases it, and
`holdout_balance[arm]` warns. With many covariates and few customers the
adjustment can widen the interval; the check warns then too.

## One readout per test

`cf.experiments.report(result, plan=None, better="higher", uplift=None)`
formats a finished test as Markdown (`to_markdown()`) or a standalone HTML
page (`to_html()`), in seven sections: design, answer, sensitivity, checks,
assumptions, descriptive rows and model ranking. Its sentences follow the
intervals only: a direction is stated when the 95% interval excludes zero,
and otherwise the report says the test cannot tell the effect from zero.
`better="lower"` (churn) flips which direction is good, and which arm's
targeting a model effect favours. The answer starts with `res.verdict()`, and
with the rollout effect if holdouts were contacted. With the `plan` the test was designed
with, it compares the planned and achieved standard errors, which shows
whether the test was as precise as intended. It adds no estimate or test of
its own, repeats every warning first, and keeps the descriptive rows in
their own section. See the [package README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#report-one-readout-per-test)
for an example.

## A/B tests with several variants and metrics

When customers were simply put at random into a control group and one or more
variants, use `ABTest`. You name one primary metric (what the variant should
improve), guardrails (what it must not harm, with the largest harm you would
accept), and secondary metrics (what helps to understand the result).

```python
import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio, report

# offer_a really converts better; offer_b really doubles complaints
ds = cf.simulate.worlds.ab_test(
    n=60_000, shares={"control": 0.5, "offer_a": 0.25, "offer_b": 0.25},
    lifts={"offer_a": {"converted": 0.2}, "offer_b": {"converted": 0.2, "complained": 1.0}}, random_state=0,
)
test = ABTest(
    group="variant", control="control",
    primary=[Metric("converted")],
    guardrails=[Metric("complained", better="lower", margin=0.005)],
    secondary=[Ratio("fees", "transactions")],
    planned_shares=ds.planned_shares, adjust="lin",
)
res = test.fit(ds.data).estimate()
print(res.verdict())     # offer_a: go. offer_b: no go, although it converts better
print(report(res))
```

Three habits that make such tests go wrong, and what `ABTest` does instead:

| Habit | What happens | Instead |
|---|---|---|
| Look at 10 metrics and report the ones with p < 0.05 | With no effect at all, 40% of tests have a "winner" | The verdict rests on the primary metrics only, with Holm's correction; secondary metrics get Benjamini-Hochberg |
| "Complaints did not rise significantly, so it is safe" | A small test finds nothing, so it passes harmful variants | A guardrail needs a margin, and the variant has to show that any harm is smaller |
| Compare fees per transaction, treating each transaction as independent | Customers were randomised, not transactions: false alarms far above 5% | `Ratio` uses each customer's contribution (the delta method) |

**On a real test.** Hillstrom's e-mail test put 64,000 customers of a clothing
shop at random into three groups: no e-mail, a men's e-mail or a women's e-mail.
Primary metric: visits. Guardrail: spend per customer may fall by at most 10%.

| Variant | Visits | Spend per customer | Verdict |
|---|---|---|---|
| men's e-mail | +7.7 points (7.0 to 8.3) | +$0.77 per customer (0.48 to 1.05) | go |
| women's e-mail | +4.5 points (3.9 to 5.2) | +$0.42 (0.17 to 0.68) | go |

The verdict adds that spend rests on few buyers. Code:
[public.py](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/ab_tests/public.py);
result: [hillstrom.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/hillstrom.md).

Options, assumptions and failure modes, and how to plan such a test, are in the
[README of `experiments`](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#abtest-one-control-any-variants-several-metrics).
The reasoning is in [the design](design.md), Section 10.13. Ratio metrics,
guardrails and several metrics are not available in `CampaignEstimator`.

### Looking at the results every day

Looking every day and stopping at the first good result breaks an ordinary
test: with 28 looks and no effect, 27% of tests show a difference on some day.
`ABTest.monitor` allows for the looks and says per variant when to stop:

```python
import causal_finder as cf
from causal_finder.experiments import ABTest, Metric

ds = cf.simulate.worlds.ab_test(n=40_000, entry_days=56, lifts={"offer": {"converted": 0.15}}, random_state=0)
test = ABTest(group="variant", control="control", primary=[Metric("converted")], planned_shares=ds.planned_shares)
watch = test.monitor(ds.data, entered="entered", outcome_days=14,       # an outcome is final after 14 days
                     start="2027-01-04", end="2027-02-28", as_of="2027-02-20")
print(watch.decision())     # stop or continue, why, and since when
```

It needs customers who enter over time, or a campaign sent in random waves: if
everyone enters on one day, all outcomes become final together and there is nothing
to stop. It uses only customers whose outcome is final. The price of 28 daily
looks is about 5% more customers, or 1.7 times as many without a planned end. After
an early stop the estimate is on average too large. Options, assumptions and failure
modes are in the [README of `experiments`](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#abtestmonitor-look-every-day-and-stop-early),
the reasoning in [the design](design.md), Section 10.14.

## Validation

Known truth (tests/test_campaign.py, tests/test_iv.py):

| Scenario | Result |
|---|---|
| no contamination | ITT and CACE agree exactly and match the truth; model effect matches |
| random contamination | ITT diluted to the predicted value, CACE recovers the complier effect, "who was contaminated" passes |
| contamination targeted at likely converters | per-protocol and as-treated match their biased limits (several standard errors from the CACE); ITT and CACE right; the check warns |
| "sure things" model | true interaction about zero and estimated near zero while the selection difference is large; descriptive rows marked non-causal |
| contamination only in the model arm | ITT and CACE model effects match truth; gap and complier checks warn |
| exclusion violation | CACE estimates the Wald limit, not the complier effect; ITT still right |
| weak first stage (300 replications, F mostly below 10) | the table's interval is the Anderson-Rubin set whenever F is below 10; the Anderson-Rubin set covers 95% of the time, the table's interval 98% |
| sample ratio mismatch (47% against 50% planned) | detected in both arms |
| coverage (300 replications, 10% random contamination) | 95% intervals cover 94% (rule ITT), 94% (model ITT), 96% (model effect) and 94% (model CACE) |
| IV, weak instrument (500 replications, concentration about 1) | Anderson-Rubin covers 94.8%, Wald 84.2% |
| IV, compliers | `Wald` and `TwoStageLS` recover the compliers' effect, far from the average effect |
| Anderson-Rubin set | equal, point by point on a grid, to a direct robust test of each value, for strong, weak and absent instruments and for two instruments |

What the shortcuts cost: on 2,000 simulated tests per world, comparing only
the campaign groups (B4 − B2) hides a model that adds 3.3 points and shows
+7.5 points for one that adds nothing; dropping the contacted holdouts
overstates the first by 0.8 points
([campaign_shortcuts.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/campaign_shortcuts.md)).

With contacted holdouts (`benchmarks/leaky_holdouts`), against pass marks fixed
before the runs, 2,000 tests per world:

| Question | Simulated, 461 worlds | Hillstrom's customers, 120 worlds | Criteo's users, 30 worlds, run once with the code frozen |
|---|---|---|---|
| Rollout interval covers the truth, worst world | 93.2% (mark 93.5%: **missed**, by chance as far as 40,000 more tests can tell) | 94.0% (passed) | 94.8% (passed) |
| Useless model declared a winner, worst world | 2.8% (mark 3.5%: passed); ITT 13% | 2.9% (passed); ITT 81% | 3.1% (passed); ITT 86% |
| Good model found, 5% and 15% leaks, 20,000 per arm | 95.6% (mark 80%: passed) | | |
| Refused when 5% of holdouts were moved to the campaign group, 100,000 per arm | 100% (mark 95%: passed); clean tests 0.2% | | |
| Share of "adds" against `power(plan, estimand="rollout")`, 24 plans | within 2.3 standard errors (mark 3: passed) | the same 24 plans | |

For Hillstrom and Criteo, the customers, outcomes and random assignment are
real; the rule and model arms, the holdouts and the leaks were built by us.
Worlds count only if the contacted holdouts' true response was in the stated
range of 0 to 2. When it was not, coverage fell to 64% in the worst world.
Full results: [simulation](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/simulation.md),
[recheck of the miss](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/simulation-recheck.md),
[Hillstrom](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/hillstrom.md), [Criteo](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/criteo.md),
[planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/planner.md).

`ABTest` (`benchmarks/ab_tests`), against pass marks fixed before the runs, with
10,000 tests in each of 27 simulated worlds that count for the marks:

| Question | Result | Mark |
|---|---|---|
| Do the 95% intervals cover the truth? | in 94.2% to 95.7% of tests, over 766 intervals | 93.5% to 96.5%: passed |
| Any false primary finding; false share of secondary findings and segments | at most 4.9%; at most 5.1% | 5.7%: passed |
| Does a guardrail hold for a variant exactly at the margin? | in at most 2.6%; "no significant harm" passes the same variants in up to 61% | 3.0%: passed |
| Any wrong "go" | in at most 2.5%; by habit (any metric with p < 0.05 and nothing significantly worse) in up to 90% | 5%: passed |
| Does `power()` agree with the simulated rate, 12 plans? | up to 4.5 Monte Carlo errors off | 3: **missed** |
| Same numbers as statsmodels and tea-tasting | to 8e-12 | 1e-8: passed |
| False differences between random halves of Hillstrom's customers without an e-mail | 4.7% (visits), 5.4% (spend), 5.3% (spend per visit) | 4% to 6%: passed |

The missed mark: for ratio metrics with an effect of 4%, `power()` promised up to
1.8 points too much (78.9% against 77.1%). It plans with the same spread in both
groups, but an effect that multiplies every amount also raises the spread. Add a
few percent to the sample size if you expect that. Mark 1 leaves out metrics whose
`relative_error` check warned in most tests (56 of 439), such as very rare events:
at a rate of 0.1%, intervals for the lift covered in only 89%. Treating
transactions as independent gave false alarms in 31.5% to 33.1% of tests, and
stopping at the first "go" of ten looks a wrong "go" in 11%: `ABTest` is for one
analysis at the planned end, and `ABTest.monitor` for more looks. Full results:
[simulation](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/simulation.md), [planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/planner.md),
[arithmetic](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/arithmetic.md), [Hillstrom](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/hillstrom.md).

`ABTest.monitor` (`benchmarks/running_tests`), looking every day, against pass marks
fixed before the runs, with 10,000 tests in each of 15 simulated worlds, and of 4 plans with and without their effect:

| Question | Result | Mark |
|---|---|---|
| Any false primary finding, at any look | in at most 5.6% of tests; looking every day at p < 0.05 gives 18% to 41% | 5.7%: passed |
| Does a guardrail ever hold for a variant exactly at the margin? | in at most 2.6% | 3.0%: passed |
| Any wrong "go" | in at most 2.3% | 5%: passed |
| Is a variant exactly as good as the `smallest_effect` ever "too small"? | in at most 2.4% | 3.0%: passed |
| Do the intervals cover the truth when the test stops? | in at least 94.4% | 94.3%: passed |
| Does `power(looks=)` agree with the simulation, 16 numbers? | up to 5.9 Monte Carlo errors off | 3: **missed** |
| Do the limits equal published Lan-DeMets tables? | 9 of 10 to every printed digit; the other is 2.350036, published 2.350030 | all: **missed** |
| False findings between random halves of Hillstrom's customers without an e-mail, 28 looks | 5.1% (visits), 3.9% (spend), 3.9% (spend per visit) | 5.7%: passed |

The missed marks: `power(looks=)` promised up to 2.3 points too much power (78.1%
against 75.8%, transactions per customer with an effect of 5%), for the same
reason as above: an effect that multiplies amounts also raises their spread. The average
lengths were at most 1.2 points off. For the published limit, a slow calculation that
shares no code with the library also gives 2.350036. The 5.6% was with 100 branches per
group; the worlds with single customers were at 5.4% or less. The entry dates in the
Hillstrom test are made up, because the data have none. Two mistakes were tried
without a mark: a split that changes from 5% to 50% gave a false finding in 79% of tests, and
`monitor` said "do not use" in all of them; outcomes counted before they were final gave 7.0%,
which no check can see. The runs used the code of 0.6.0 before its version number was
raised, so the result files say 0.5.0. Full results: [simulation](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/simulation.md),
[planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/planner.md),
[arithmetic](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/arithmetic.md),
[Hillstrom](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/hillstrom.md).

Power (tests/test_power.py):

| Check | Result |
|---|---|
| rejection rate of `CampaignEstimator` on 400 tests drawn from each plan | binary: 82% (predicted 82%) rule arm, 52% (52%) model effect; continuous with `r2=0.5`, contamination and non-delivery: 27% (26%), 93% (94%), 31% (34%) |
| no effect | rejection rates 4% to 5% (alpha 5%) |
| `campaign_2x2` world, heterogeneous customers (300 tests) | rule arm 83% (predicted 79%), model effect 89% (91%) |
| round trips | power at the MDE and at the required size equals the target (1e-6) |
| `from_history` | cross-fitted `r2` within 0.03 of the true 0.36; about 0 with 50 useless covariates; predicts the next test's standard errors within 10% |

Variance reduction (tests/test_cuped.py):

| Check | Result |
|---|---|
| `campaign_2x2(pre_period=0.8)`, 200 tests, continuous outcome | bias within Monte Carlo error for unadjusted, `lin` and `cupac`; 95% intervals cover 95.5%, 95.0% and 96.5%; standard error 0.52 unadjusted, 0.32 with `lin` or `cupac` |
| the same, binary outcome (conversion) | bias within Monte Carlo error; coverage 97.5%, 95.0% and 92.0% (200 tests, Monte Carlo error about 1.5 points); standard error 0.0126 unadjusted, 0.0084 `lin`, 0.0060 `cupac` |
| one large test | `lin` and `cupac` standard errors within 0.05 of `sqrt(1 - 0.8^2)` = 0.6 times the unadjusted |
| outcome depends on `abs(x)` | `lin` gains nothing, `cupac` cuts the standard error by more than 75% |
| 20% missing pre-period, `missing="indicator"` | unbiased; interval between the full-data and unadjusted ones |
| balance measured after contact | estimate biased by more than 4 standard errors; `holdout_balance` warns |
| 60 noise covariates, 400 customers | `variance_reduction` warns |
| `cupac` predictions | identical when assignment is shuffled (the learner never sees it) |

`cuped()` equals ANCOVA by least squares (and statsmodels' OLS) to 1e-9.

Report (tests/test_report.py): on worlds with and without effects, every
sentence states a direction exactly when its interval excludes zero;
`better="lower"` flips which arm a model effect favours; warnings come
first; every check and assumption appears; descriptive rows never appear
among the effects; planned standard errors agree with the achieved ones
within 15% when the plan matches the test; HTML escapes names from the data.

Power references: one arm with a continuous outcome equals statsmodels'
`NormalIndPower` (power and sample size) to 1e-12; with a rate, statsmodels'
`normal_power_het` with the unpooled SD to 1e-12 (`power_proportions_2indep`
pools the SD under the null and differs by up to a few points).

References (tests/test_reference_iv.py): two-stage least squares estimates
and HC0, HC1 and cluster-robust (CR1) errors equal linearmodels' `IV2SLS`
to 1e-8; the robust first-stage F equals linearmodels' partial F; `Wald`
equals DoWhy's instrumental-variable estimate.

## Not yet included

- Balke-Pearl bounds for the effect of contact on everyone (binary outcomes).
- A bootstrap option for the relative lift.
- More than one campaign arm (several offers) in `CampaignEstimator`: the
  design names one campaign value; several selection arms already work.
  [`ABTest`](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#abtest-one-control-any-variants-several-metrics)
  compares several offers when customers were not split by selection method.
- Daily looks (`ABTest.monitor`) for `CampaignEstimator`.
- Ratio metrics (per-transaction values) in `CampaignEstimator`; `ABTest` has
  them.
