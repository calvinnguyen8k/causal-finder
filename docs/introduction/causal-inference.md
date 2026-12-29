# Causal inference in plain words

This page explains the few ideas you need to read the rest of the site. There
are no formulas. The [glossary](../resources/glossary.md) has short definitions
of every term.

## An effect compares two versions of the same person

A customer gets a fee waiver and stays. Did the waiver keep them? To know, you
would have to see the same customer twice: once with the waiver and once without.
The **effect** is the difference between those two outcomes.

You only ever see one of them. The other is called the **counterfactual**, and
all of causal inference is about estimating it well.

| | With the waiver | Without it | Effect |
|---|---|---|---|
| Ann | stays | *would have left* | the waiver kept Ann |
| Ben | stays | *would have stayed* | none: the money was wasted |
| Chi | *would have left* | leaves | the waiver would have kept Chi |

*The cells in italics can never be seen in data.*

## Why a plain comparison misleads

Suppose the bank gives waivers mostly to customers who have become less active.
Less active customers also leave more often. If you compare customers with and
without a waiver, you mix two things: the effect of the waiver, and the fact
that different people got it.

```mermaid
graph LR
  E(["engagement"]) --> O(["fee waiver"])
  E --> C(["leaves the bank"])
  O --> C
  classDef focus stroke:#f47230,stroke-width:3px
  class O,C focus
```

Engagement is a **confounder**: it affects both the action and the outcome. In
the [first tutorial](../tutorials/first-tutorial.md) this makes a waiver that
cuts churn by 4<!-- = -100 * cf.simulate.worlds.churn(n=20_000, random_state=0).truth.answer(cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))) --> points look as if it cuts it by only 1<!-- = -100 * cf.simulate.worlds.churn(n=20_000, random_state=0).data.frame.groupby("offer")["churned_6m"].mean()[["none", "fee_waiver"]].diff().iloc[1] -->.

## Two ways to get it right

**Randomise.** Let chance decide who gets the waiver. Then the groups are alike
in everything else, seen or unseen, and a plain comparison is right. This is what
an A/B test or a campaign with a random holdout does.

**Adjust.** With past data, compare customers who are alike in the confounders:
active with active, inactive with inactive. This works only if the confounders
are in your data. It is the job of the [estimators](../estimation.md).

## The graph says what to adjust for

A picture like the one above is a **causal graph**: an arrow means "affects". It
is where you write down what you know about the business, and it decides which
columns to adjust for. More is not always better:

```mermaid
graph LR
  O(["offer"]) --> V(["visits to the app"]) --> B(["buys"])
  O --> B
  classDef focus stroke:#f47230,stroke-width:3px
  class O,B focus
```

If the offer works partly by bringing people to the app, adjusting for app visits
removes part of the effect you want to measure. Given a graph,
`cf.identify` picks a valid set of columns, or tells you that none exists.

If you do not know the graph, [discovery methods](../tutorials/find-the-graph.md)
can suggest one from data. Treat it as a draft to discuss, not as proof.

## Different questions about the same offer

| Question | Name | In causal-finder |
|---|---|---|
| What if everyone got it, against nobody? | average effect (ATE) | `cf.ATE` |
| What did it do for those who got it? | effect on the treated (ATT) | `cf.ATT` |
| For whom does it work best? | uplift, conditional effect (CATE) | `cf.Uplift`, `cf.CATE` |
| Who should get it, with this budget? | policy | `cf.Policy` |
| Would *this* customer have stayed? | counterfactual | `cf.Counterfactual` |
| What happens over the next year if we roll it out? | scenario | `cf.Scenario` |

## Four kinds of customers

For an offer, customers fall into four groups:

- **Persuadables** buy only if you contact them. They are the only ones worth
  the money.
- **Sure things** buy anyway.
- **Lost causes** never buy.
- **Sleeping dogs** buy unless you contact them.

A model that predicts *who will buy* mostly finds sure things. An
[uplift model](../tutorials/next-best-offer.md) looks for persuadables. This is
why a campaign group with a high conversion rate can hide a campaign that added
nothing.

**Next:** [How causal-finder works](how-it-works.md).
