# `causal_finder.experiments`: campaign tests with holdouts

A campaign test checks whether a marketing campaign (for example a call or
message promoting a product) works, by leaving a random holdout group of the
selected customers uncontacted and comparing outcomes, such as whether the
customer took up the product. This folder handles the standard 2 x 2
campaign test, where customers are picked either by a rule (or at random) or
by a model, and each group is split into a holdout and a campaign group:

|  | Holdout (not contacted) | Campaign (contacted) |
|---|---|---|
| **Picked by rule / random** | B1 | B2 |
| **Picked by model** | B3 | B4 |

It answers:

- **Campaign effect** in each arm: B2 vs B1 (rule), B4 vs B3 (model).
- **Model effect**: how much more the campaign gains when the model picks the
  customers, `(B4 - B3) - (B2 - B1)`.
- Both as **ITT** (effect of being assigned to the campaign, always valid under
  randomisation) and **CACE** (effect of actually being contacted, on those
  whose contact followed their assignment), which corrects for **holdouts that
  were contacted anyway** and campaign customers who were never reached.

| Name | What it is |
|---|---|
| [`FactorialCampaign`](#factorialcampaign) | describes which columns hold selection, assignment and contact |
| [`CampaignEstimator`](#campaignestimator) | estimates the effects and runs the design checks |
| [`CampaignResult`](#campaignresult) | the table of effects, with diagnostics |
| [rollout effect, `verdict()`](#when-holdouts-were-contacted-the-rollout-effect-and-the-verdict) | what rolling out would add when some holdouts were contacted, and a plain answer |
| [`CampaignPlan`, `power`](#campaignplan-and-power-before-the-test) | power, minimum detectable effect (MDE) and sample size before the test runs |
| [`cuped`, `adjust="cupac"`](#variance-reduction-cuped-and-cupac) | narrower intervals from pre-period data |
| [`report`](#report-one-readout-per-test) | the whole result as one readout, in Markdown or HTML |
| [`ABTest`, `Metric`, `Ratio`](#abtest-one-control-any-variants-several-metrics) | a plain A/B test: a control, one or more variants, several metrics |
| [`ABTest.monitor`](#abtestmonitor-look-every-day-and-stop-early) | look at a running A/B test every day, and stop early when the answer is clear |

The longer guide is [docs/experiments.md](../../docs/experiments.md).

All the examples below run as written (CI runs them).

## FactorialCampaign

Says which column is which. Also importable as `cf.FactorialCampaign`.

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, FactorialCampaign

design = FactorialCampaign(
    selection="selection_arm",    # how the customer was picked: "rule" or "model"
    assigned="group",             # "holdout" or "campaign" (Z, randomised)
    contacted="contacted",        # 0/1, what actually happened (D)
    reference_arm="rule",         # model effect = model minus rule
    planned_holdout_share=0.2,    # for the sample ratio check
)
```

Optional columns switch on more checks: `score` (model score, for "who was
contaminated"), `selected_by_both` (customers both methods picked),
`assigned_at`, `contacted_at` and `window_end` (timing checks). `holdout=` and
`campaign=` name the values of the assignment column if yours differ.

## CampaignEstimator

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

# a simulated test: 20% holdouts; 5% of rule holdouts and 15% of model holdouts
# were contacted anyway, mostly customers likely to convert
ds = cf.simulate.worlds.campaign_2x2(
    n_base=50_000, volume=8_000, holdout_share=0.2,
    contamination={"rule": 0.05, "model": 0.15}, contamination_by="baseline", random_state=0,
)
est = CampaignEstimator(ds.design, adjust="lin", naive=True)
res = est.fit(ds.data).estimate()
print(res.table())               # one row per quantity: estimate, se, interval, estimand, causal, note
print(ds.truth.per_arm)          # the true ITT, CACE, ... for each arm (simulation only)
```

With your own data:

```python
# template: needs your own data frame (df) and column names
data = cf.CausalData(df, treatment="contacted", outcome="converted", covariates=pre_period_columns)
res = CampaignEstimator(design, adjust="lin").fit(data).estimate()
```

- **Options:** `estimands` (`"itt"`, and optionally `"cace"` and
  `"rollout"`), `leaked_response` and `contact_errors` (see below), `adjust`
  (`"lin"`: regression adjustment on pre-period covariates, usually narrower
  intervals; `"cupac"`: on a cross-fitted prediction from them, see below),
  `missing="indicator"` (pre-period gaps), `naive` (also report per-protocol and as-treated comparisons,
  labelled as biased), `cov_type`, `cluster`, thresholds for the checks,
  `level`.
- **Covariates** must be measured **before assignment**. They are used for
  adjustment and balance checks only.
- **Assumes:** assignment (holdout vs campaign) was randomised within each
  arm; for the CACE, the holdout flag affects the outcome only through contact
  (exclusion) and no one was contacted *because* they were held out (no
  defiers).
- **Fails when:**
  - exclusion fails (the holdout flag also suppresses other messages): the
    CACE is biased, the ITT is not. No check can detect this.
  - the first stage is weak (assignment barely changes contact): the CACE
    interval switches to the Anderson-Rubin set, which can be unbounded.
  - the rule arm was not random: the model effect is then only about the
    rule's population.
  - outcomes are rare and a group is small. With fewer than 30 conversions among
    the holdouts, by luck too few can convert, and their own spread is then far
    too small. The errors of the effects then use at least the spread of both
    groups together, and `few_events[arm]` says how much wider that makes the
    intervals. If nobody converted, they are NaN.

**Checks** in `res.diagnostics` (each warns when the problem is present):
`contamination[arm]` (holdouts contacted), `non_delivery[arm]`,
`who_contaminated[arm]` (contaminated holdouts differ from clean ones),
`first_stage[arm]`, `few_events[arm]`, `holdout_balance[arm]`, `sample_ratio[arm]` (holdout
share differs from plan), `contamination_gap`, `cace_interaction`,
`arm_overlap`, `timing`, `clusters` (with `cluster=`: fewer than 20 in a group, or fewer than 20 equal ones would tell as much).

```python
print(res.diagnostics.warnings())        # the checks that warned
```

## CampaignResult

The result of `CampaignEstimator.estimate()`.

```python
print(res.table())                                      # the whole table
print(res.row("model effect (model - rule), ITT"))      # one quantity by name
print(res.table().index.tolist())                      # the names available
```

For each arm the table has the campaign effect (ITT and CACE), the relative
lift and the incremental total (extra conversions across the arm); then the
model effect (ITT and CACE). Columns: `estimate`, `se`, `ci_low`, `ci_high`,
`estimand`, `causal`, `note`. Rows marked `causal=False` (per-protocol,
as-treated, selection differences) are descriptive or biased and say so in
their `note`.

`res.mde()` gives the smallest effect each causal row could have detected,
from the test's own standard errors (see below). `res.arms` has one row per
arm: customers in holdout and campaign, achieved and planned holdout share,
holdout mean, contamination, non-delivery and first-stage F.

## When holdouts were contacted: the rollout effect and the verdict

If some holdouts were contacted anyway, three questions have three answers:

| Row | Question |
|---|---|
| `..., ITT` | what did the campaign group gain over this test's holdouts, leaks included? |
| `..., CACE` | what did contact do for customers whose contact followed their assignment? |
| `..., rollout` | what does the campaign add, as delivered, **against contacting nobody**? |

Use the rollout row to decide whether to roll out, and whether the model's
picks gain more than the rule's. The ITT is too small for that, by more in the
arm that leaked more, so a model that adds nothing can look like a winner.

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

# the model picks the same kind of customer as the rule, so it adds nothing;
# 30% of the rule's holdouts and 5% of the model's were contacted anyway
ds = cf.simulate.worlds.campaign_2x2(
    model="rule_like", n_base=300_000, volume=100_000, holdout_share=0.5,
    contamination={"rule": 0.30, "model": 0.05}, random_state=2,
)
res = CampaignEstimator(ds.design).fit(ds.data).estimate()
rows = [f"model effect (model - rule), {e}" for e in ("ITT", "rollout")]
print(res.table().loc[rows, ["estimate", "ci_low", "ci_high"]])
print(ds.truth.interaction["rollout"])                # the truth: about 0
print(res.verdict()[["verdict", "reason"]])           # better="lower" for churn
print(res.rollout.T)                                  # details, see below
```

- **`leaked_response=(0.0, 2.0)`**: nobody saw the contacted holdouts without
  contact, so the data cannot say how strongly they responded. The interval
  covers every response in this range, relative to the other customers (0: not
  at all, 1: the same), separately in each arm; the estimate is at 1. If you
  know more, narrow it, also per arm: `{"rule": (0, 2), "model": (0.5, 1.5)}`.
- **`contact_errors`**: contact records may be missing (leave them empty: the
  interval covers "all contacted" and "none contacted") or known to be wrong:
  `{"holdout": {"missed": (0.0, 0.3)}}` says up to 30% of real contacts to
  holdouts were not written down. `"false"` is the share of recorded contacts
  that did not happen, and `"rate"` states the contact rate itself when it was
  never recorded. The CACE's interval covers these too.
- **`res.verdict()`** answers "adds", "reduces", "cannot say: too few
  customers", "cannot say: depends on the contacted holdouts" or "do not use"
  (the holdout share is off plan, the groups differed before the campaign, ...).
- **`res.rollout`** has the interval at response 1, the `break_even` response at
  which a model effect changes sign, and, for a yes/no outcome, bounds that
  assume nothing about the response (usually too wide to help).
- **Assumes** what the CACE assumes, that contacted holdouts got the same
  contact as the campaign group, and that their response is in the range.
- **Fails when** the holdout flag did more than block this contact, holdouts
  were contacted later or differently, or contacted holdouts were moved into
  the campaign group in the file. The last one breaks the ITT too; the sample
  ratio check sees it only if enough were moved. Keep the original assignment
  list.
- **More customers do not shrink the range**, only fewer contacted holdouts do.
  Plan for it: [when you expect some holdouts to be contacted](#when-you-expect-some-holdouts-to-be-contacted).

## CampaignPlan and power: before the test

Can the test detect the effects you care about, above all the model effect?
A plan states sizes and assumptions; it needs no data.

```python
from causal_finder.experiments import CampaignPlan, power

plan = CampaignPlan(
    arms={"rule": 20_000, "model": 20_000},   # customers per selection arm (one arm: a plain A/B test)
    holdout_share=0.2,
    baseline=0.05,                            # holdout conversion rate (or {arm: rate})
    effect={"rule": 0.010, "model": 0.015},   # assumed campaign effect (ITT), absolute: 0.01 = 1 point
    reference_arm="rule",
)
pw = power(plan)                    # a PowerResult; alpha=0.05 two-sided, target_power=0.8
print(pw.table()[["effect", "se", "power", "mde", "n_required"]])
print(pw.diagnostics.warnings())    # quantities below the target power
```

Here the campaign effects are well powered but the model effect (0.5 points)
has about 15% power; detecting it at 80% needs about 390,000 customers. Its
standard error is the two arms' combined (about 1.4 times one arm's, twice
the pooled campaign effect's).

What-ifs and inputs from data:

```python
import dataclasses

from causal_finder.experiments import CampaignPlan, power, power_curve

plan = CampaignPlan(arms={"rule": 20_000, "model": 20_000}, holdout_share=0.2, baseline=0.05,
                    effect={"rule": 0.010, "model": 0.015}, reference_arm="rule")
curve = power_curve(plan, "holdout_share", [0.1, 0.2, 0.3, 0.5])
print(curve[curve["quantity"].str.startswith("model")][["holdout_share", "power", "mde"]])

# the effect of actual contact on compliers, with contamination and non-delivery
contact = dataclasses.replace(plan, effect_scale="contact", contamination={"rule": 0.05, "model": 0.15},
                              non_delivery=0.1)
print(power(contact).table()[["effect", "power", "mde", "mde_contact"]])

# a pre-period covariate explaining 30% of the variance (analyse with adjust="lin")
print(power(dataclasses.replace(plan, r2=0.3)).row("model effect (model - rule), ITT")["power"])
```

```python
# template: needs your own earlier data (history) with pre-period covariates
plan = CampaignPlan.from_history(history, arms={"rule": 20_000, "model": 20_000}, design=design,
                                 holdout_share=0.2, effect={"rule": 0.010, "model": 0.015})
```

- **Options:** `outcome` (`"binary"` or `"continuous"` with `sd=`), `effect`
  or `lift=` (relative to `baseline`), `effect_scale` (`"itt"` or
  `"contact"`), `contamination`, `non_delivery`, `r2`, `design_effect`
  (clustered customers); in `power`: `alpha`, `target_power`, `alternative`
  (`"smaller"` for churn), `method="simulate"` (runs `CampaignEstimator` on
  `n_sims` simulated tests; for rare outcomes and small cells).
- **Table columns:** `effect` (assumed ITT), `se`, `power`, `mde`,
  `mde_contact` (MDE / complier share), `n_required` (customers over all
  arms for the target power, arms scaled together), `size_factor`.
- **`simulate_plan(plan, random_state=0)`** draws one test from the plan, as `(data, design)`, to
  rehearse the analysis before the real data arrive.
- **`from_history`** takes baseline, SD and `r2` from earlier data; `r2` is
  cross-fitted (in-sample R-squared overstates the gain).
- **Assumes:** randomised holdout in each arm, independent customers (or a
  `design_effect`), independent arms, one analysis at the end; for
  `effect_scale="contact"`, exclusion and monotonicity.
- **Fails when:** the assumed effect, base rate or `r2` are wrong (the
  largest source of error: use `from_history` and `power_curve`); cells with
  fewer than 30 expected events, or groups below 50 customers with a continuous
  outcome (`small_cells` warns; use `method="simulate"`); the data are looked at repeatedly before the end
  (peeking); contamination ends up higher than planned.

### When you expect some holdouts to be contacted

`estimand="rollout"` plans for the [rollout effect](#when-holdouts-were-contacted-the-rollout-effect-and-the-verdict)
instead of the ITT, at the leak rates in `contamination`.

```python
from causal_finder.experiments import CampaignPlan, power, power_curve

plan = CampaignPlan(
    arms={"rule": 50_000, "model": 50_000}, holdout_share=0.2, baseline=0.05,
    effect={"rule": 0.02, "model": 0.03}, effect_scale="contact",   # what contact does to conversion
)
curve = power_curve(plan, "contamination", [0.0, 0.02, 0.05, 0.10], estimand="rollout")
model = curve[curve["quantity"].str.startswith("model")]
print(model[["contamination", "power", "mde", "mde_floor", "n_required"]])
```

With no leak this test finds the model's 1-point advantage 79% of the time.
If 10% of holdouts in both arms are contacted, that falls to 24%, and five
times the customers are needed.

- **`mde_floor`** is the smallest effect a test of **any** size could confirm
  at these leak rates. Below it `n_required` is infinite: prevent the leak, or
  narrow `leaked_response` with evidence.
- **`effect`, `mde`** are on the rollout scale. `leaked_response` must be the
  range you will use in `CampaignEstimator`.
- **Assumes** contact is recorded correctly; there is no planning for
  `contact_errors`.

### Planning an A/B test: several variants, guardrails and ratios

One plan per variant: its customers plus the control's, with `holdout_share` as
the control's share. A test with several primary metrics or variants needs a
stricter level, and every guardrail has to hold at the same time:

```python
from causal_finder.experiments import CampaignPlan, power

variants, primary_metrics, guardrails = 2, 1, 3
converted = CampaignPlan(arms={"offer_a": 60_000}, holdout_share=0.5, baseline=0.10, effect=0.01)
print(power(converted, alpha=0.05 / (variants * primary_metrics)).table()[["power", "mde", "n_required"]])

# a guardrail: complaints at 2%, no real harm expected, at most 0.5 points accepted
complained = CampaignPlan(arms={"offer_a": 60_000}, holdout_share=0.5, baseline=0.02)
each = 1 - 0.2 / guardrails       # so that all three hold in at least 80% of tests of a harmless variant
res = power(complained, margin=0.005, better="lower", alpha=0.05 / variants, target_power=each)
print(res.table()[["power", "margin_needed", "n_required"]])
```

- **`margin`** plans for a guardrail: `power` is the chance that it holds, and
  `margin_needed` the smallest margin this test could show to hold. The plan's
  `effect` is what you expect the variant to do to that metric. For a
  `relative_margin`, multiply it by the baseline (close for small margins).
- **Ratios:** `CampaignPlan.from_history(history, arms, ratio=("fees", "transactions"))`
  takes the ratio, its standard deviation per customer and `r2` from earlier data.
- `alpha=0.05 / comparisons` is slightly careful: the analysis uses Holm. With very
  uneven groups the plan is a little optimistic for a variant that lowers a rate,
  because a finding also has to pass a test with equal spread.

```python
import causal_finder as cf
from causal_finder.experiments import CampaignPlan, power

history = cf.simulate.worlds.ab_test(n=20_000, random_state=0).data   # here: simulated customers
plan = CampaignPlan.from_history(history, arms={"offer": 40_000}, holdout_share=0.5,
                                 ratio=("fees", "transactions"), lift=0.03)
print(power(plan).table()[["effect", "power", "mde"]])
```

### Planning daily looks

`looks=` adds what [`ABTest.monitor`](#abtestmonitor-look-every-day-and-stop-early)
does to the test, with that many equally spaced looks until the planned end:

```python
from causal_finder.experiments import CampaignPlan, power

plan = CampaignPlan(arms={"offer": 60_000}, holdout_share=0.5, baseline=0.05, effect=0.005)
res = power(plan, looks=28)
print(res.table()[["power", "power_looks", "n_required", "n_required_looks"]])
print(res.table()[["length_if_effect", "length_if_none", "length_if_none_declared"]])
```

- **`power_looks`** is the chance to find the assumed effect at any of the looks:
  about 2 points less than with a single look at the end. `n_required_looks` is
  the size that makes up for it: about 5% more customers. If the effect multiplies
  amounts or counts, their spread grows too: with 5% more transactions per customer, the
  promised power was 2.3 points too high. Add a few percent to the size.
- **`length_if_effect`** is the average share of the planned customers whose
  outcomes are used until the test stops, if the assumed effect is true, and
  `length_if_none` if the variant does nothing. `length_if_none_declared` is the
  latter if the metric has `smallest_effect=` set to the assumed effect.
- Calculated for one variant and one primary metric, with an effect that counts as
  an improvement. With more, divide `alpha` as above for the power and the
  customers needed. The average lengths are then too short, because a test is
  `"too small"` only if every primary metric is. `looks=` does not go with `margin`,
  `estimand="rollout"` or `method="simulate"`. A test without a planned end needs
  about 1.7 times the customers.

### After the test

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

ds = cf.simulate.worlds.campaign_2x2(n_base=50_000, volume=8_000, holdout_share=0.2, random_state=0)
res = CampaignEstimator(ds.design).fit(ds.data).estimate()
print(res.mde(power=0.8))   # the effect each row could have detected; no "observed power"
```

## Variance reduction: CUPED and CUPAC

Adjusting for pre-period data (the same metric before the test, balances,
transactions) narrows the intervals without moving the estimate, because
assignment was random. `adjust="lin"` is CUPED with one slope per group;
`adjust="cupac"` adjusts for a cross-fitted machine-learning prediction of
the outcome from the covariates instead (for non-linear signal or many
covariates). Each arm's `variance_reduction[arm]` check says what the
adjustment bought, and that number is the `r2` for the next `CampaignPlan`.

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

# spend, with last quarter's spend (correlation 0.8 with spend without contact)
ds = cf.simulate.worlds.campaign_2x2(
    n_base=60_000, volume=6_000, holdout_share=0.5, outcome="continuous", pre_period=0.8, random_state=0
)
data = cf.CausalData(ds.data.frame, treatment="contacted", outcome="spend", covariates=["pre_period"])
for adjust in (None, "lin", "cupac"):
    res = CampaignEstimator(ds.design, estimands=("itt",), adjust=adjust, random_state=0).fit(data).estimate()
    print(adjust, res.row("campaign effect (rule), ITT")[["estimate", "se"]].round(3).to_dict())
print(res.diagnostics["variance_reduction[rule]"].message)
```

The textbook transform, for adjusted metric columns or to match other A/B
tools:

```python
import causal_finder as cf
from causal_finder.experiments import cuped

ds = cf.simulate.worlds.campaign_2x2(
    n_base=60_000, volume=6_000, holdout_share=0.5, outcome="continuous", pre_period=0.8, random_state=0
)
f = ds.data.frame
rule = f[f["selection_arm"] == "rule"]
c = cuped(rule, outcome="spend", covariates=["pre_period"], groups="group")
print(c.theta, c.variance_reduction, c.effect)   # effect: campaign minus holdout, adjusted
rule = rule.assign(spend_cuped=c.adjusted)
```

- **Options:** `adjust_learner` (any scikit-learn regressor; default
  `HistGradientBoostingRegressor`), `n_folds` (5), `random_state`,
  `missing="indicator"` (fill a missing pre-period with the mean and add a
  missing flag). `cuped(groups=...)` takes the slope within groups. It returns a
  `CupedResult`.
- **Assumes:** the covariates were measured **before assignment**. For
  `cupac`, the learner never sees assignment or contact, and each
  customer's prediction comes from a model fitted without them.
- **Fails when:**
  - a covariate was affected by the campaign (a balance measured after the
    first contact): the estimate is biased. `holdout_balance[arm]` warns.
  - many covariates for few customers: the adjustment can widen the
    interval (`variance_reduction[arm]` warns); use fewer, or `cupac`.
  - the outcome is a rare conversion: pre-period data usually explain
    little of it, so expect small gains. Balances and transaction counts
    gain the most.
  - winsorising heavy-tailed balances is your choice and changes the
    estimand to the winsorised outcome; nothing here does it silently.

## report: one readout per test

`report(result)` turns a finished test into one readout (a `CampaignReport`, whose
`sections` are `ReportSection` objects): design (arms,
holdout shares, contamination), a verdict per question and the answer in a
sentence per effect (starting with the rollout effect if holdouts were contacted),
sensitivity (minimum detectable effects, and planned against achieved
standard errors when you pass the plan), every check (warnings first), the
assumptions, the descriptive rows (labelled as not causal) and, if you pass
one, the model's uplift ranking. It adds no estimate and no test.

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, CampaignPlan, report

ds = cf.simulate.worlds.campaign_2x2(
    n_base=60_000, volume=6_000, holdout_share=0.3, contamination={"rule": 0.05, "model": 0.15}, random_state=0
)
res = CampaignEstimator(ds.design).fit(ds.data).estimate()
plan = CampaignPlan(
    arms={"rule": 6_000, "model": 6_000}, holdout_share=0.3, outcome="binary",
    baseline={"rule": 0.08, "model": 0.10}, effect={"rule": 0.01, "model": 0.03}, reference_arm="rule",
)
rep = report(res, plan=plan, title="Cross-sell, wave 1")
print(rep.to_markdown())                        # or rep.to_html() for a standalone page
print(rep.sections["answer"].to_markdown())     # one section
```

An `ABTest` result works too: `report(res)` starts with the verdict per variant,
then the primary metrics, guardrails, all metrics, group sizes, what the test
could have detected, segments and checks. It takes `title` and `target_power`
only, because each metric already says which direction is good.

So does the result of `ABTest.monitor`: `report(watch)` starts with the decision per
variant and since when it stands, and warns that the estimates are too large if a test
stopped early. It takes `title` only.

- **Options:** `better="higher"` (conversion) or `"lower"` (churn) sets which
  direction is good; `plan=` the `CampaignPlan` the test was designed with;
  `uplift=` the output of `cf.evaluate.uplift_report` on held-out customers
  (ideally the random arm); `target_power` and `alpha` for the minimum
  detectable effects; `title`.
- **Wording:** a sentence states a direction only when the 95% interval
  excludes zero ("raised the converted rate by between 0.8 and 5.2 points");
  otherwise it gives the interval and says the test cannot tell the effect
  from zero. It never says "significant".
- **Fails when:** the design is bad. The report cannot fix that: it repeats
  every warning, first, and never presents a descriptive row as an effect.
  HTML output escapes every value, so names from your data cannot inject
  markup.

## ABTest: one control, any variants, several metrics

For an everyday test: customers were put at random into a control group and one
or more variants, and you follow several metrics. With rule and model arms, or
when some customers got the wrong treatment, use
[`CampaignEstimator`](#campaignestimator) instead: `ABTest` measures the effect
of being **assigned** to a variant.

```python
import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio, report

# simulated: offer_a raises conversion and the number of transactions, offer_b the fee per transaction
ds = cf.simulate.worlds.ab_test(
    n=60_000, shares={"control": 0.5, "offer_a": 0.25, "offer_b": 0.25},
    lifts={"offer_a": {"converted": 0.2, "transactions": 0.1}, "offer_b": {"fee": 0.05}}, random_state=0,
)
test = ABTest(
    group="variant", control="control",
    primary=[Metric("converted")],                  # a mean or a rate, per customer
    secondary=[Ratio("fees", "transactions")],      # total fees / total transactions
    guardrails=[Metric("complained", better="lower", margin=0.005)],   # at most 0.5 points more complaints
    segments=["region"],                            # known before the test; for exploration
    planned_shares=ds.planned_shares,
    adjust="lin",                                   # uses the data's covariates: here transactions before the test
)
res = test.fit(ds.data).estimate()
print(res.verdict())                                   # one answer per variant, with the reason
print(res.table()[["role", "estimate", "ci_low", "ci_high", "lift", "finding"]].round(3))
print(res.guardrails.round(4))                         # distance to the margin; positive is safe
print(res.segments[["estimate", "ci_low", "ci_high", "finding"]].round(3))
print(ds.truth.table[["estimate", "lift"]].round(3))   # the true effects (simulation only)
print(res.row("converted", "offer_a"))                 # one metric, one variant
print(res.groups)                                      # group sizes against the plan
print(res.diagnostics.warnings())                      # offer_a changed the number of transactions
print(report(res))                                     # all of it as one readout, in Markdown
```

With your own data, pass the covariates measured **before** the test:
`cf.CausalData(df, covariates=[...])`.

`estimate()` returns an `ABResult`.

- **Table:** one row per metric and variant, with `control_value`,
  `variant_value`, the difference (`estimate`, `se`, `ci_low`, `ci_high`,
  `p_value`) and the relative change (`lift`, `lift_ci_low`, `lift_ci_high`).
  These are per row. `finding` allows for the number of rows, see below. With
  groups of very different sizes, `p_value` can be larger than the interval
  suggests: for metrics that rest on few customers, the interval alone would
  give false findings.
- **Ratios:** customers were randomised, not transactions. Treating each
  transaction as independent gives errors that are too small; here each
  customer's contribution is used. The numerator and denominator are reported
  too (`role` is `component`), because a variant can move the ratio only by
  changing the denominator.
- **Findings:** with 10 metrics and no effect anywhere, 40% of tests show at
  least one "winner" at 5%. So `finding` uses `p_adjusted`: Holm over all
  primary metrics and variants (at most 5% chance of any false finding), and
  Benjamini-Hochberg over the secondary ones (at most 5% of the findings
  reported are false, on average). `ci_adjusted_low` and `ci_adjusted_high` are
  the primary metrics' joint intervals. Name **one** primary metric if you can:
  an effect found 80% of the time alone is found 66% of the time among three.
- **Guardrails:** what must not get worse. State the largest harm you would
  accept as `margin` (a difference) or `relative_margin` (0.05 is 5% of the
  control value); there is no default, because "no significant harm" passes a
  harmful variant whenever the test is small. `holds` means the variant showed
  that any harm is smaller than the margin, `breached` that it is larger,
  `unclear` neither. A harmful variant passes in at most 2.5% of tests, for all
  variants together. This holds for rare yes/no events too. Pass
  those as a True/False column: if nobody has the event, zeros could also be an
  amount, and the guardrail is then `unclear` at any size. For amounts,
  ratios and clusters it needs enough customers or clusters with activity:
  otherwise it can be 5 to 9%, `relative_error[metric]` warns, and the verdict's
  reason says so.
- **Segments:** the primary metrics' effects within each value of a column, and
  a check, `segment_difference[...]`, whether they differ. Exploratory: use them
  to plan the next test, not to pick a winner in this one. The `segments` check
  names segments that could not be estimated or are too small to trust.
- **Verdict:** `"do not use"` (the group sizes do not match the plan, or the
  groups clearly differed before the test), `"no go"` (a guardrail is breached
  or a primary metric got worse), `"go"` (a primary metric improved, none got
  worse, every guardrail holds) or `"cannot say"`. Checked in that order.
  Secondary metrics and segments never decide.
- **Options:** `better="lower"` on a metric where less is good, `adjust` (`"lin"` or `"cupac"`), `missing="indicator"`
  (pre-period gaps), `cluster` (branches or households were randomised, or the
  data have one row per transaction: then name the customer column; a `unit`
  that repeats in the `CausalData` is used by default), `planned_shares`,
  `level`.
- **Assumes:** random assignment; one customer's variant does not affect
  another's outcome; everyone assigned is in the data; one analysis, at the
  planned end (for more looks, see [`monitor`](#abtestmonitor-look-every-day-and-stop-early)).
- **Fails when:**
  - customers without activity were left out: those who transacted are a
    selected group. Give them zeros. Missing metric values raise an error.
  - you look at the results every day and stop when they look good. With 28 daily
    looks and no effect at all, 27% of tests then show a difference. Use
    [`monitor`](#abtestmonitor-look-every-day-and-stop-early).
  - a group has few clusters, or one far larger than the others: intervals are
    very wide or somewhat too narrow (`clusters` warns below 20 equal ones in a
    group).
  - you read an adjusted interval as one for all future customers although the
    effect differs a lot between customers: it is for the customers in the test.
  - the metric is very rare: lifts and ratios are unreliable
    (`relative_error[metric]` warns).
  - you choose the primary metric or the margin after seeing the results.

**Checks:** `group_sizes`, `balance[variant]`, `clusters`, `adjustment`
(covariates that had to be left out), `relative_error[metric]`, `denominator[ratio, variant]` and
`variance_reduction[metric]`.

## ABTest.monitor: look every day and stop early

The same `ABTest`, looked at while it runs, as often as you like. It keeps the
promised error rate and says per variant whether to stop and why. The result is a
`MonitorResult`.

```python
import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, report

# simulated: customers enter over 8 weeks; the offer raises conversion from 10% to 11.5%
ds = cf.simulate.worlds.ab_test(n=40_000, entry_days=56, start="2027-01-04",
                                lifts={"offer": {"converted": 0.15}}, random_state=0)
test = ABTest(
    group="variant", control="control",
    primary=[Metric("converted", smallest_effect=0.01)],   # optional: less than 1 point is not worth having
    guardrails=[Metric("complained", better="lower", margin=0.01)],
    planned_shares=ds.planned_shares,                      # needed here
)
watch = test.monitor(
    ds.data,
    entered="entered",       # the day each customer was assigned
    outcome_days=14,         # here: "converted within 14 days"
    start="2027-01-04",      # first and last day on which customers enter, fixed before the test
    end="2027-02-28",
    as_of="2027-02-20",      # today, or the last day that the data cover completely
)
print(watch.decision())      # per variant: stop or continue, the verdict, why, and since when
print(watch.path()[["customers", "estimate", "ci_low", "ci_high", "p_value", "level_improved", "finding"]].tail())
print(watch.not_final)       # customers who entered, but whose outcome is not final yet
print(report(watch))         # the decision and the latest analysis as one readout
```

**Only final outcomes count.** A customer who entered on 1 February with
`outcome_days=14` counts from 15 February on, not before. The metric has to count
those 14 days and no more. Outcomes that still change break the promise: with
limits meant for 5%, 7% of 2,000 simulated tests had a false finding, and up to 13%
in an earlier trial run.

**When it helps.** Customers have to enter over time, and their outcomes have to become
final while others are still entering. **A campaign sent to everyone on one day cannot be stopped
early:** all outcomes become final on the same day. Sending it in random waves,
each with its own control group, makes every finished wave a look (`looks=` takes the days).

- **Decision:** the first `"stop"` is the decision; only `"do not use"` can replace
  it later. The verdicts are those of `ABTest`, plus `"too small"`: the effect on every
  primary metric is shown to be below its `smallest_effect`. A variant that is as
  good as the `smallest_effect` is given up in at most 2.5% of tests. Without a
  clear answer on the last day it is `"cannot say"`.
- **How:** the 5% is a budget that is spent bit by bit until the planned end.
  Each day has its own level (`level_improved`, `level_worse`), which the p-value of that day's
  `ABTest` has to reach. Good news needs strong evidence early on, bad
  news less, so harm is found sooner. The price of 28 looks is about 5% more
  customers; see [planning](#planning-daily-looks).
- **Several metrics and variants:** the budget is divided by the number of primary
  metrics times variants. Secondary metrics get intervals but no findings.
- **No planned end:** `end=None` allows any number of looks for ever, but
  needs about 1.7 times the customers for the same power. It never stops in the
  first week, whose pace sets how strict the later days are. If customers then
  enter much faster or slower, effects are found later. If you can name an end, do.
- **Every past day is analysed again** from the data you pass, so nothing has to be
  stored and nobody has to look every day. With `adjust="cupac"`, set
  `random_state` and keep the rows in the same order, so that past days come out
  the same. Dates are date columns, or text such as `2027-01-31`.
- **Assumes:** what `ABTest` assumes, except the single analysis. Outcomes no
  longer change once they are final. The start, end, metrics and margins were fixed
  before the test. The groups' shares stay the same during the test (checked).
- **Fails when:**
  - the outcome column counts more than `outcome_days` of activity, or is
    corrected later. No check can see this.
  - you move the end because the result is nearly there. Start a new test.
  - the split changes during the test, such as 5% at first and 50% later. If
    outcomes also drift, a useless variant looks good or bad. The check
    `split_over_time` then says `"do not use"`.
  - you take the estimate of a test that stopped early at face value. Tests stop when
    chance helps: in four simulated plans, winners showed 1.3 times their true effect on
    average, and about twice if they stopped in the first half. For a business case,
    use the end of the interval closer to zero (or zero, if it includes zero by
    now), or the estimate once everyone who has entered is final.
  - the effect changes over time, such as novelty. An early stop measures
    the customers so far. Run at least one full week or pay cycle.
  - a cluster (branch, household) enters over several days: this is an error.

`CampaignEstimator` (rule and model arms, contacted holdouts) has no daily looks: it is for one
analysis at the end.
