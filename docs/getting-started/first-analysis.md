# Your first analysis

Five minutes, one question: **does a fee waiver keep customers from leaving?**

## 1. Get some data

We use a simulated bank, so that we can check the answer at the end.

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
print(ds.data.frame.head())
```

Each row is a customer. `offer` is what the bank did, and `churned_6m` is 1 if the
customer left within six months. The bank chose who got an offer, so customers
with and without one are different people.

## 2. Ask the question

```python
import causal_finder as cf

question = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))
print(question)
```

`ATE` is the average treatment effect: how would the churn rate change if
everyone got a fee waiver, compared with nobody getting anything?

## 3. Estimate

```python
from causal_finder.estimation import AIPW

res = AIPW(random_state=0).fit(ds.data, graph=ds.graph).estimate(question)
print(res.summary())
```

How to read this:

- **estimate**: about -0.036<!-- = res.estimate -->. A waiver lowers the churn rate by 3.6<!-- = -100 * res.estimate --> percentage
  points.
- **95% interval**: the drop is between 2.4<!-- = -100 * res.ci()[1] --> and 4.8<!-- = -100 * res.ci()[0] --> points, if the assumptions
  hold. Zero is not in it, so chance alone is an unlikely explanation.
- **[pass]** lines: checks that found no problem.
- **assumes** lines: what the answer rests on. The first one, no unmeasured
  confounding, is the one to think about. No data can prove it.

## 4. Compare with the truth

In a simulated world, and only there, we can look up the right answer:

```python
print(ds.truth.answer(question))
```

The true effect, -0.042<!-- = ds.truth.answer(question) -->, is inside the interval.

<!-- check: res.ci()[0] < ds.truth.answer(question) < res.ci()[1] < 0 -->

## What next?

- [A first tutorial](../tutorials/first-tutorial.md) goes through the same example slowly:
  why a plain comparison is wrong, what the graph is for, and how to test the
  answer.
- [Use your own data](your-own-data.md).
- [All tutorials](../tutorials/index.md).
