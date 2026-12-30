# 4. Who should get which offer?

A bank has three offers and a limited budget. Which customer should get which
offer, or none? This is the **next best offer** problem.

Predicting who will buy is not enough: some buy anyway, and an offer to them
earns nothing. We need to know how much each offer *changes* what each customer
does. That is called **uplift**.

## 1. Look at the data

The best data for this is a test in which offers were given at random:

```python
import causal_finder as cf

ds = cf.simulate.worlds.nba_nbo(n=20_000, randomized=True, random_state=1)
print(ds.data.frame.groupby("offer")[["converted", "margin"]].mean().round(3))
# learn on one half, judge on the other
train, test = ds.data.split(0.5, random_state=0)
```

`converted` is 1 if the customer took up a product. `margin` is the value of
that product minus the cost of the offer. The credit card offer converts best on average,
but the average hides that different customers respond to different offers.

<!-- check: ds.data.frame.groupby("offer")["converted"].mean().idxmax() == "credit_card" -->

## 2. Learn the uplift of each offer

```python
import causal_finder as cf
from causal_finder.estimation import DRLearner

question = cf.Uplift(
    "offer",
    "converted",
    arms=("credit_card", "personal_loan", "savings_plus"),
    control="none",
)
uplift = (
    DRLearner(final_model="boosting", random_state=0).fit(train).estimate(question)
)

predicted = uplift.predict(test)
print(predicted.head().round(3))
print(
    test.frame.loc[
        predicted.index[:5], ["age", "log_income", "digital", "products_held"]
    ].round(2)
)
```

Each row is a customer. A value of 0.10 means that this offer raises the customer's chance of
buying by 10 points compared with no offer.

## 3. Check it on customers it has not seen

```python
from causal_finder.evaluate import uplift_report

print(uplift_report(uplift, test).round(3))
```

`uplift_top_0.1` is the real uplift among the 10% of customers whom the model ranks highest. For the
credit card it is about 24<!-- = 100 * uplift_report(uplift, test).loc["credit_card", "uplift_top_0.1"] --> points, against 10<!-- = 100 * (ds.data.frame.groupby("offer")["converted"].mean()["credit_card"] - ds.data.frame.groupby("offer")["converted"].mean()["none"]) --> points for customers on average: the model finds the right people.
`qini` sums this up over all cut-offs, where 0 is as good as a random order. For the personal loan
it is about 0, so the model cannot tell who responds to that offer. These scores are
only valid when offers were given at random.

<!-- check: abs(uplift_report(uplift, test).loc["personal_loan", "qini"]) < 0.003 -->

```python
from causal_finder.estimation import cate_calibration

print(cate_calibration(uplift, test, arm="credit_card").summary())
```

Calibration asks a different question: if the model says 10 points, is it 10 points? Here the
order is right, but the differences between customers are smaller than predicted. The library
warns about it. Use the ranking, and do not promise the exact numbers.

<!-- check: cate_calibration(uplift, test, arm="credit_card").blp.loc["heterogeneity", "ci_high"] < 1 -->

## 4. Choose within the budget

Now we switch from conversions to money. At most 6 per customer may be spent on average, and
at most 10% of customers may get a loan offer:

```python
import causal_finder as cf

question = cf.Policy(
    "offer",
    "margin",
    cost={"credit_card": 15, "personal_loan": 25, "savings_plus": 5},
    budget_per_unit=6.0,
    max_share={"personal_loan": 0.10},
)
policy = (
    cf.futures.DRPolicyLearner(random_state=0)
    .fit(train.with_roles(outcome="margin"))
    .estimate(question)
)

chosen = policy.assign(test, exact=True)
print(chosen.value_counts())
print(chosen.head())
```

## 5. What is the policy worth?

We compare it, on customers it has not seen, with simple alternatives:

```python
import causal_finder as cf

ev = cf.futures.evaluate_policies(
    test.with_roles(outcome="margin"),
    {
        "learned policy": policy,
        "savings offer for all": "savings_plus",
        "no offers": "none",
    },
    cost=question.cost,
    random_state=0,
)
print(ev.estimate[["value", "se", "mean_cost"]].round(2))
print(ev.difference("learned policy", "savings offer for all"))
```

<!-- figure: intervals([(name, ev.estimate.loc[name, "value"], *ev.interval(name, 0.95), None) for name in ("learned policy", "savings offer for all", "no offers")], "Margin per customer, on customers the policy has not seen", scale=1, unit="margin") -->

`value` is the margin per customer, already net of the cost of the offers. The learned
policy costs about as much as a savings offer for everyone, and earns far more. The row `observed` is what
the random test itself earned.

<!-- check: abs(ev.estimate["mean_cost"]["learned policy"] - ev.estimate["mean_cost"]["savings offer for all"]) < 1 and ev.estimate["value"]["learned policy"] > 1.5 * ev.estimate["value"]["savings offer for all"] -->

## What to remember

1. Rank by uplift, not by the chance of buying.
2. Judge a model on customers it has not seen, from a randomised test.
3. Let the budget and the limits into the decision, and compare policies that cost about the same.

**No randomised data?** The learner and the policy also work on past, targeted data if
everything that drove the targeting is in the covariates. The Qini scores do not.

**Go deeper:** [Uplift guide](../uplift.md) · [Policy guide](../policy.md) ·
[all learners](../components/estimation.md#heterogeneous-effects-uplift-and-cate)
