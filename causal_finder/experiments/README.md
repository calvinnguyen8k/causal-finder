# `causal_finder.experiments`: campaign tests with holdouts

For the standard 2 x 2 campaign test, where customers are picked either by a
rule (or at random) or by a model, and each group is split into a holdout and
a campaign group:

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

- **Options:** `estimands` (`("itt",)` or `("itt", "cace")`), `adjust`
  (`"lin"`: regression adjustment on pre-period covariates, usually narrower
  intervals), `naive` (also report per-protocol and as-treated comparisons,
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

**Checks** in `res.diagnostics` (each warns when the problem is present):
`contamination[arm]` (holdouts contacted), `non_delivery[arm]`,
`who_contaminated[arm]` (contaminated holdouts differ from clean ones),
`first_stage[arm]`, `holdout_balance[arm]`, `sample_ratio[arm]` (holdout
share differs from plan), `contamination_gap`, `cace_interaction`,
`arm_overlap`, `timing`.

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
