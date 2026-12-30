# 2. Did the model really help?

A bank runs a campaign. Half the customers are picked by a business rule, the
other half by a new model. In each half, a random 20% are held out and should not
be contacted. Two questions:

1. Did the campaign work?
2. Does the model pick better customers than the rule?

|  | Holdout | Campaign |
|---|---|---|
| **Picked by the rule** | B1 | B2 |
| **Picked by the model** | B3 | B4 |

And one complication that happens in practice: some holdouts were contacted by
mistake.

## 1. Look at the data

```python
import causal_finder as cf

ds = cf.simulate.worlds.campaign_2x2(
    holdout_share=0.2,
    contamination={"rule": 0.05, "model": 0.15},
    contamination_by="baseline",
    random_state=0,
)
f = ds.data.frame
print(
    f.groupby(["selection_arm", "group"])[["converted", "contacted"]]
    .mean()
    .round(3)
)
```

The model's campaign group (B4) converted at 15.4<!-- = 100 * f.groupby(["selection_arm", "group"])["converted"].mean()["model", "campaign"] -->%, the rule's (B2) at 15.5<!-- = 100 * f.groupby(["selection_arm", "group"])["converted"].mean()["rule", "campaign"] -->%. It
looks as if the model added nothing.

Now look at the holdouts. The model's customers convert much less when left alone:
9.0<!-- = 100 * f.groupby(["selection_arm", "group"])["converted"].mean()["model", "holdout"] -->% against 13.1<!-- = 100 * f.groupby(["selection_arm", "group"])["converted"].mean()["rule", "holdout"] -->%. The model found people who do *not* buy by themselves, but do
when contacted. The rule found many who would have bought anyway.

The `contacted` column shows the leak: 5<!-- = 100 * f.groupby(["selection_arm", "group"])["contacted"].mean()["rule", "holdout"] -->% of the rule's holdouts and 14<!-- = 100 * f.groupby(["selection_arm", "group"])["contacted"].mean()["model", "holdout"] -->% of the
model's were contacted.

## 2. Estimate

`ds.design` says which column is which. For your own data, you write it
yourself; see [the template](../experiments.md#a-campaign-test-with-contaminated-holdouts).

```python
from causal_finder.experiments import CampaignEstimator

res = CampaignEstimator(ds.design, adjust="lin").fit(ds.data).estimate()
print(res.verdict()[["verdict", "estimate", "ci_low", "ci_high"]].round(3))
```

One line per question. The campaign adds conversions for both kinds of customers, and
the model adds more than the rule.

<!-- check: (res.verdict()["verdict"] == "adds").all() -->

## 3. Which number is which?

```python
rows = [
    "campaign groups (model - rule)",
    "model effect (model - rule), ITT",
    "model effect (model - rule), rollout",
]
print(res.table().loc[rows, ["estimate", "ci_low", "ci_high", "causal"]].round(3))
```

<!-- figure: intervals([(name, *res.table().loc[row, ["estimate", "ci_low", "ci_high"]], truth) for name, row, truth in [("Campaign groups only (B4 − B2)", rows[0], None), ("Effect of being assigned (ITT)", rows[1], ds.truth.interaction["itt"]), ("Rollout: decide on this one", rows[2], ds.truth.interaction["rollout"])]], "How much more the campaign gains on the model's customers than on the rule's") -->

- **Campaign groups (B4 − B2)** only says whose customers converted more. It is
  marked `causal = False`: it mixes who was picked with what the campaign did.
- **ITT** compares each campaign group with its own holdout, as the test was run:
  (B4 − B3) − (B2 − B1). Contacted holdouts make it too small.
- **Rollout** is the campaign against contacting *nobody*. This is what you get
  if you roll it out, so decide on this one. Nobody can know how strongly the
  contacted holdouts responded, so its interval covers a range of
  possibilities and is wider.

## 4. Read the warnings

```python
for check in res.diagnostics.warnings():
    print("-", check.message)
```

The library noticed the contacted holdouts, that they are not a random sample (likely
buyers were contacted more often), and what this does to each number. This is
why simply dropping the contacted customers is not a fix: the ones who
remain are not comparable any more.

## What to remember

1. Never compare campaign groups of different customers directly.
2. Keep a random holdout in **each** arm, and record who was really contacted.
3. Decide on the rollout row.
4. Plan the size before the test:
   [power and sample size](../experiments.md#planning-a-test-power-mde-and-sample-size).

**Go deeper:** [Experiments guide](../experiments.md) ·
[all options of `CampaignEstimator`](../components/experiments.md#campaignestimator) ·
[the evidence](../resources/evidence.md)
