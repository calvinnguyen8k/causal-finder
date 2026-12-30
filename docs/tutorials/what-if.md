# 6. One customer: what if?

An average effect says what an offer does to customers on the whole. Sometimes the question
is about particular customers: *these people left. Would they have stayed if we had
given them a fee waiver?*

That is a **counterfactual**: a question about something that did not happen, to
someone for whom we know what did.

## 1. The customers who left

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
f = ds.data.frame
left = f.index[(f["offer"] == "none") & (f["churned_6m"] == 1)].tolist()
print(len(left), "customers got no offer and left")

question = cf.Counterfactual(
    do={"offer": "fee_waiver"}, outcome="churned_6m", units=left
)
```

## 2. How it is answered

It takes three steps, and a graph (the same as in the [first tutorial](first-tutorial.md)):

1. **Look back.** Given what this customer did, what can we say about their own circumstances,
   the part that the model does not see?
2. **Change one thing.** Set `offer` to `fee_waiver`.
3. **Replay**, with the same circumstances.

The first step is what makes it a counterfactual and not just a prediction. We *know* that these customers
left, which tells us something about them.

```python
import causal_finder as cf
from causal_finder.counterfactual import FittedSCM

graph = cf.DAG.from_parents(
    {
        "log_balance": ["tenure", "segment"],
        "engagement": ["tenure"],
        "offer": ["engagement", "log_balance"],
        "churned_6m": ["tenure", "segment", "log_balance", "engagement", "offer"],
    }
)
res = FittedSCM(graph, random_state=0).fit(ds.data).estimate(question)
low, high = (b["churned_6m"] for b in res.bounds)
print(
    f"chance that they would still have left: between {low.mean():.2f} and {high.mean():.2f} on average"
)
```

## 3. Why the answer is a range

<!-- check: high.mean() - low.mean() > 0.5 -->

The range is wide, and that is the honest answer. The data shows how many customers leave with a waiver and
without one. It never shows the *same* customer in both situations, so it cannot say
how the two go together. Any number in the range fits the data equally well.

To narrow it down you have to assume more. A common assumption is that each customer has a tipping point: whoever would
leave despite a waiver would certainly leave without one.

```python
from causal_finder.counterfactual import FittedSCM

res = (
    FittedSCM(graph, discrete="noise-model", random_state=0)
    .fit(ds.data)
    .estimate(question)
)
chance = res.estimate["churned_6m"]
print(f"chance that they would still have left: {chance.mean():.2f} on average")
print("most likely to have been kept by a waiver:")
print(
    f.loc[
        chance.nsmallest(5).index,
        ["tenure", "segment", "log_balance", "engagement"],
    ].round(2)
)
```

This assumption picks the upper end of the range: a waiver would have kept about 3<!-- = 10 * (1 - chance.mean()) --> in 10 of the customers
who left.

<!-- check: abs(chance.mean() - high.mean()) < 0.01 -->

## 4. Compare with the truth

```python
truth = ds.truth.counterfactual(question)
print(f"in truth, {truth['churned_6m'].mean():.2f} of them would still have left")
```

The answer is close, because this simulated world really works with tipping points. In
real life you cannot check this, so say which assumption you made, or report the range.

<!-- check: abs(chance.mean() - truth["churned_6m"].mean()) < 0.05 -->

## What to remember

1. "Would this customer have stayed?" is a harder question than "does the offer work on average?".
2. For yes/no outcomes, expect a range. A single number needs an extra assumption.
3. To decide whom to contact *next*, use [uplift](next-best-offer.md) instead. Counterfactuals look back.

**Go deeper:** [Counterfactuals guide](../counterfactuals.md), also for
how likely it is that an offer *caused* an outcome, and for intervals around each customer's own effect.
