# 1. Does an offer reduce churn?

A bank gave some customers a fee waiver to stop them from leaving. Did it work?
This tutorial goes from the raw data to an answer you can defend.

You will learn why the obvious comparison is wrong, how a causal graph fixes it,
and how to test the result.

## 1. Look at the data

```python
import causal_finder as cf

# a simulated bank: the true effect is known
ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
customers = ds.data.frame
print(customers.head())
```

- `tenure`, `segment`, `engagement` and `log_balance` describe the customer
  before the offer.
- `offer` is what the bank did: `none`, `fee_waiver` or `rate_bump`.
- `churned_6m` is 1 if the customer left within six months.

## 2. The obvious comparison, and why it is wrong

```python
print(
    customers.groupby("offer")[["churned_6m", "engagement", "log_balance"]]
    .mean()
    .round(3)
)
```

Customers with a fee waiver left a little less often: 11.9<!-- = 100 * customers.groupby("offer")["churned_6m"].mean()["fee_waiver"] -->% against 13.2<!-- = 100 * customers.groupby("offer")["churned_6m"].mean()["none"] -->%, a
difference of 1.4<!-- = -100 * customers.groupby("offer")["churned_6m"].mean()[["none", "fee_waiver"]].diff().iloc[1] --> points before rounding. But look at `engagement`: the customers with a waiver were
much less active to begin with. The bank gave waivers to people it was worried
about. Less active customers leave more often, so the waiver group started at a
disadvantage, and the comparison hides part of the effect.

## 3. Draw what you know

A causal graph writes this down. An arrow means "affects". In a real project you
draw it with people who know the business. Here we take the part of the
simulated world that matters for the question:

```python
import causal_finder as cf

graph = cf.DAG.from_parents({
    "log_balance": ["tenure", "segment"],
    "engagement": ["tenure"],
    "offer": ["engagement", "log_balance"],
    "churned_6m": ["tenure", "segment", "log_balance", "engagement", "offer"],
})
```

<!-- figure: dag(graph, highlight=["offer", "churned_6m"]) -->

There are two kinds of paths between `offer` and `churned_6m`: the direct arrow,
which is the effect we want, and detours such as `offer ← engagement → churned_6m`,
which are the bias we just saw. To block the detours, we compare customers who are
alike in the variables on them.

```python
import causal_finder as cf

print(cf.identify(graph, "offer", "churned_6m"))
```

`identify` finds what to adjust for. `engagement` and `log_balance` would be enough
to remove the bias. `tenure` and `segment` are included because they also predict churn, and
that makes the estimate more precise.

## 4. Estimate the effect

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

question = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))
method = AIPW(random_state=0).fit(ds.data, graph=graph)
res = method.estimate(question)
print(res.summary())
```

The waiver lowers churn by **3.6<!-- = -100 * res.estimate --> points**, between 2.4<!-- = -100 * res.ci()[1] --> and 4.8<!-- = -100 * res.ci()[0] -->, not by 1.4<!-- = -100 * customers.groupby("offer")["churned_6m"].mean()[["none", "fee_waiver"]].diff().iloc[1] -->.

`AIPW` learns two things from the data: how churn depends on the customer, and
how the bank chose whom to give a waiver. It uses both to compare like with
like. [How it works](../introduction/how-it-works.md#what-happens-inside-an-estimate)
has the steps.

## 5. Read the checks

<!-- check: not res.diagnostics.warnings() -->

Each `[pass]` line above is a way in which the analysis could have failed:

| Check | The question behind it |
|---|---|
| `nuisance_fit` | did the two models learn anything useful? |
| `overlap` | are there similar customers with and without a waiver? |
| `propensity_clipping`, `effective_sample_size` | does the answer rest on a handful of customers? |
| `weighted_balance` | are the groups alike after the adjustment? |

If one says `warn`, read its message before you use the number.

## 6. Try to break the answer

**What if something important is missing from the data?** Perhaps the bank's staff
noticed customers under financial stress, and nobody recorded it. No check can
detect that, but we can ask how strong such a hidden cause would have to be:

```python
print(method.sensitivity(question).summary())
```

A hidden cause that explains 4<!-- = 100 * method.sensitivity(question).robustness_value -->% of what is left unexplained in both the offer
and churn would be enough to explain the whole effect away. Is that plausible? That is a
question for people who know the bank. A useful yardstick is how much your
strongest known variable explains; see the
[sensitivity guide](../sensitivity.md).

**Does the method behave when we change the data?** Shuffle the offers among
customers, and the effect should vanish. Add a column of random numbers, and nothing should
change:

```python
from causal_finder.estimation import AIPW
from causal_finder.validate import refute

tests = refute(
    AIPW(random_state=0), ds.data, question, graph=graph, n_sims=5, random_state=0
)
for test in tests:
    print(test.summary())
```

All four tests pass.

<!-- check: [test.check.status for test in tests] == ["pass"] * 4 -->

## 7. Compare with the truth

Because the bank is simulated, we can look up the answer:

```python
truth = ds.truth.answer(question)
print(truth)
```

<!-- figure: intervals([("Plain comparison", customers.loc[customers.offer == "fee_waiver", "churned_6m"].mean() - customers.loc[customers.offer == "none", "churned_6m"].mean(), None, None, truth), ("AIPW, adjusted", res.estimate, *res.ci(), truth)], "Effect of a fee waiver on the churn rate") -->

The plain comparison found a third of the true effect. The adjusted estimate is close
to it, and its interval contains it.

<!-- check: 0.28 < -100 * customers.groupby("offer")["churned_6m"].mean()[["none", "fee_waiver"]].diff().iloc[1] / (-100 * truth) < 0.39 and res.ci()[0] < truth < res.ci()[1] -->

## What to remember

1. Ask who got the action and why, before you compare.
2. Draw the graph, and let it choose what to adjust for.
3. Report the interval, the checks and the assumptions with the number.
4. Say how strong a hidden cause would have to be to change the conclusion.

**Go deeper:** [Estimation guide](../estimation.md) ·
[Survival guide](../survival.md) for *when* customers leave ·
[Sensitivity guide](../sensitivity.md)
