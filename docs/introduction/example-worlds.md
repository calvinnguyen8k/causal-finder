# The example worlds

The examples on this site use synthetic banking data, because these are the
problems the library was built for. The worlds are invented: no real customer
data, schemas or business details.

A **world** is a set of equations that generates customers and what they do.
Because we wrote the equations, we know what each customer would have done under
every offer. So the true effect is known, and you can check any answer against it.
Real data never gives you that.

## The banking examples: churn, next best offer, campaign tests

- **Churn** is a customer leaving: closing their accounts or moving their
  money elsewhere. Banks try to prevent it with retention offers, such as a
  waived fee. Churn can be measured as yes/no ("left within 6 months") or as
  the time until the customer leaves.
- **Next best action (NBA)** and **next best offer (NBO)** mean choosing, for
  each customer, the one action (NBA) or product offer (NBO) that does the
  most good compared with doing nothing, or choosing nothing. Causally, it is
  an uplift question (how much does each offer change this customer's
  outcome?) followed by a policy (who gets which offer, within a budget). The
  `nba_nbo` world simulates the offer case.
- A **campaign test** checks whether a marketing campaign works: from the
  customers picked for it, a random holdout group is not contacted, and the
  two groups are compared.

| World | What it represents | Treatment | Outcome | The true effect |
|---|---|---|---|---|
| `churn` | customers who may leave; some get a retention offer, targeted on engagement and balance | `offer`: `none`, `fee_waiver`, `rate_bump` | `churned_6m` (1 if the customer left within 6 months); also time to churn (`churn`: `months_observed`, `churned`) | how the churn rate would change if every customer got the offer instead of none: a fee waiver lowers 6-month churn from about 14<!-- = 100 * cf.simulate.worlds.churn(n=20_000, random_state=0).truth.potential_outcomes("offer", "churned_6m", ["none"]).mean().iloc[0] -->% to 10<!-- = 100 * cf.simulate.worlds.churn(n=20_000, random_state=0).truth.potential_outcomes("offer", "churned_6m", ["fee_waiver"]).mean().iloc[0] -->% |
| `nba_nbo` | customers given one of three product offers, or none, by a legacy targeting rule | `offer`: `none`, `credit_card`, `personal_loan`, `savings_plus` | `converted` (1 if the customer took up a new product); `margin` (its value minus the offer's cost) | each offer's uplift against no offer, for each customer and on average (a credit card offer raises conversion from about 7<!-- = 100 * cf.simulate.worlds.nba_nbo(n=20_000, random_state=0).truth.potential_outcomes("offer", "converted", ["none"]).mean().iloc[0] -->% to 17<!-- = 100 * cf.simulate.worlds.nba_nbo(n=20_000, random_state=0).truth.potential_outcomes("offer", "converted", ["credit_card"]).mean().iloc[0] -->%), and the value of any rule that picks offers |
| `campaign_2x2` | a campaign where a business rule and a model each pick customers, each with a holdout; some holdouts are contacted anyway | assignment to the campaign (`group`) and actual contact (`contacted`) | `converted` | the campaign effect within each arm, and the model effect: how much more the campaign gains on the model's picks than on the rule's |

Offers in `churn` and `nba_nbo` are targeted, so a naive comparison is
confounded; `randomized=True` gives a randomised test and
`hidden_confounding=` adds an unobserved driver. The true effects come from
each simulated customer's own outcome under every offer, so they are exact
for the sample drawn. The variables of each world are in the
[simulate page](../components/simulate.md#ready-made-worlds)
and the [API reference](../api/simulate.md).

## Look inside a world

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=2_000, random_state=0)
print(ds.data.frame.head())  # what you would have in real life

own_effect = ds.truth.answer(cf.ITE("offer", "churned_6m", ("fee_waiver", "none")))
# what only a simulation can know: each customer's own effect
print(own_effect.value_counts())
```

In the second table, -1 counts the customers whom the waiver would keep, 0 those
for whom it changes nothing, and 1, if there are any, those it would drive away.
Most customers would do the same with or without it. This is why it matters
whom you give it to.

To build a world of your own, see [`simulate`](../components/simulate.md).
