# Use your own data

Put your table in a `CausalData` and tell it what the columns mean. Everything
else is as in the tutorials.

```python
import numpy as np
import pandas as pd

import causal_finder as cf

# stand-in for your own table, for example pd.read_csv("customers.csv")
rng = np.random.default_rng(0)
df = pd.DataFrame({
    "age": rng.integers(18, 80, 2_000),
    "region": rng.choice(["north", "south"], 2_000),
    "got_offer": rng.integers(0, 2, 2_000),
})
df["bought"] = (rng.random(2_000) < 0.10 + 0.05 * df["got_offer"]).astype(int)

data = cf.CausalData(
    df,
    treatment="got_offer",           # what was done
    outcome="bought",                # what happened after
    covariates=["age", "region"],    # what was known before
)
question = cf.ATE("got_offer", "bought", contrast=(1, 0))
res = cf.estimation.AIPW(random_state=0).fit(data).estimate(question)
print(res.estimate, res.ci())
```

## Prepare the table

- **One row per customer**, with unique row labels. For histories, use one row per
  customer and period, and pass `unit=` and `time=`.
- **Covariates come from before the action.** Never include something that the
  offer could have changed, such as app visits after the offer. This is the most
  common way to get a wrong answer.
- **Include what drove the choice.** If a team picked customers by balance and
  activity, those two columns must be there.
- **Fill in missing values, or drop those columns.** Missing values raise an
  error, because dropping rows silently could bias the answer. If the
  *outcome* is missing because the customer has not been observed long enough,
  use the [survival methods](../survival.md).
- **Several offers are fine.** The action can have any number of values:
  `contrast=("offer_b", "none")`.

## Which method fits your data?

| How were customers chosen? | Use |
|---|---|
| At random, into variants of a test | [`ABTest`](../tutorials/ab-test.md) |
| By a rule and a model, each with a random holdout | [`CampaignEstimator`](../tutorials/campaign-test.md) |
| By people or a rule, and you have the columns they used | [`AIPW`](../tutorials/first-tutorial.md) |
| By people or a rule, and you do not have the columns | no adjustment is valid. Look for an [instrument](../experiments.md#instrumental-variables), or run a test |

## Your own causal graph

If you know what drives what, say so. The adjustment set is then chosen for you,
and a wrong choice is refused:

```python
import causal_finder as cf

graph = cf.DAG.from_parents({
    "got_offer": ["age", "region"],
    "bought": ["age", "region", "got_offer"],
})
print(cf.identify(graph, "got_offer", "bought"))
res = cf.estimation.AIPW(random_state=0).fit(data, graph=graph).estimate(question)
```

Columns that you know exist but do not have can be in the graph too: they are treated
as hidden, and if they make the effect unmeasurable you get a `NotIdentified`
error that names the problem.
