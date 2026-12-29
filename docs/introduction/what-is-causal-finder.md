# What is causal-finder?

causal-finder is a Python library for causal inference: finding out what
**causes** an outcome and how much, rather than what merely goes together with
it.

A prediction model tells you *who will leave*. It does not tell you *whom an
offer would keep*. Those are different questions, and acting on the first as if
it answered the second wastes money: many people who are likely to leave will
leave whatever you do, and many who get an offer would have stayed without it.

## Main features

- **One workflow for every question.** State the question, fit a method, get an
  answer with its interval, its checks and its assumptions. See
  [How it works](how-it-works.md).
- **Practice worlds with known answers.** Simulated churn, offer, campaign and
  A/B test data, where the true effect is stored with the data. You can see
  whether a method works before you trust it. See
  [The example worlds](example-worlds.md).
- **Checks that speak up.** Results warn when groups barely overlap, holdouts
  were contacted by mistake, or a model fits badly.
- **From cause to decision.** Learn the graph, measure the effect, find who
  responds, choose who gets which offer within a budget, and simulate what
  follows.
- **Few dependencies.** NumPy, SciPy, pandas and scikit-learn.

## What it can answer

| Area | What you get |
|---|---|
| Campaign and A/B tests | effects of campaigns, variants and targeting models; one clear verdict; daily looks at a running test |
| Average effects | the effect of an action on everyone, or on those who got it, from tests or from past data |
| Uplift | how much each offer changes each customer's outcome |
| Time to churn | how long an offer delays leaving, with customers who are still active |
| Policy | who gets which offer, within a budget |
| Discovery | a causal graph learned from data |
| Counterfactuals | what one customer would have done under another action |
| Futures | what happens over the next months under a plan |
| Networks | the effect on the customers you contact, and on the people around them |
| Validation | sensitivity to hidden causes, refutation tests, coverage studies |

## What it assumes

Causal answers always rest on assumptions, and data alone cannot confirm all of
them. causal-finder lists them with each result. The main ones are:

1. **Nothing important is hidden.** For data without randomisation, everything
   that drove both the action and the outcome is in your data. A
   [sensitivity analysis](../sensitivity.md) shows how wrong the answer could be
   if this fails.
2. **Overlap.** Similar customers exist with and without the action.
3. **No spillover.** One customer's action does not change another's outcome,
   unless you use the [network methods](../agents.md).

In a randomised test the first two hold by design.

## When to use something else

- **You need one mature, widely used estimator.** EconML, DoWhy, CausalML and
  DoubleML have been around longer. causal-finder is alpha.
- **You need a method it does not have:** causal forests (EconML, CausalML),
  neural models (CausalML), difference in differences or regression
  discontinuity (DoubleML), or root-cause analysis (DoWhy).

The [README](https://github.com/calvinnguyen8k/causal-finder#why-causal-finder)
compares the libraries feature by feature, with sources.

**Next:** [Causal inference in plain words](causal-inference.md).
