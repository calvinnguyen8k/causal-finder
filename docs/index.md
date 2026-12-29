# causal-finder

**Find causes, measure effects, simulate what's next.**

causal-finder is a Python library for questions of the form *"what happens
because we do this?"*. Did the campaign create sales, or did it reach people who
would have bought anyway? Which offer keeps a customer from leaving? What would
happen next year if we contacted more people?

It covers the whole path from data to answer, and it lets you practise on
simulated data where the right answer is known.

[Start with your first analysis](getting-started/first-analysis.md){ .md-button .md-button--primary }
[See how it works](introduction/how-it-works.md){ .md-button }

```bash
pip install causal-finder
```

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

# simulated bank customers, so the true effect is known
ds = cf.simulate.worlds.churn(n=20_000, random_state=0)

# does a fee waiver reduce churn?
question = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))

res = AIPW(random_state=0).fit(ds.data, graph=ds.graph).estimate(question)
print(res.summary())  # the answer, its interval, checks and assumptions
print(ds.truth.answer(question))  # the true effect in this simulated world
```

The estimate is 3.6<!-- = -100 * res.estimate --> percentage points less churn, with a 95% interval from 2.4<!-- = -100 * res.ci()[1] -->
to 4.8<!-- = -100 * res.ci()[0] -->. The true answer in this world is 4.2<!-- = -100 * ds.truth.answer(question) --> points, inside the interval.

<!-- check: res.ci()[0] < ds.truth.answer(question) < res.ci()[1] -->

## What do you want to know?

| Your question | Learn it step by step | Look up the details |
|---|---|---|
| Does this offer work? | [A first tutorial](tutorials/first-tutorial.md) | [Estimation](estimation.md) |
| Did the campaign work, and did the model pick better customers than the rule? | [Campaign test](tutorials/campaign-test.md) | [Experiments](experiments.md) |
| Which variant should go live, and can I stop the test today? | [A/B test](tutorials/ab-test.md) | [Experiments](experiments.md#ab-tests-with-several-variants-and-metrics) |
| Who should get which offer, within a budget? | [Next best offer](tutorials/next-best-offer.md) | [Uplift](uplift.md), [Policy](policy.md) |
| What causes what? | [Find the causal graph](tutorials/find-the-graph.md) | [Discovery](discovery.md) |
| Would this customer have stayed if we had acted? | [One customer: what if?](tutorials/what-if.md) | [Counterfactuals](counterfactuals.md) |
| What happens over the next year if we do this? | [Simulate the future](tutorials/futures.md) | [Futures](futures.md) |
| Do customers influence each other? | [Spillover between customers](tutorials/spillover.md) | [Agents and networks](agents.md) |
| When do customers leave? | | [Survival](survival.md) |
| How wrong could this answer be? | [A first tutorial](tutorials/first-tutorial.md#6-try-to-break-the-answer) | [Sensitivity](sensitivity.md) |

## How this site is organised

- **[Introduction](introduction/what-is-causal-finder.md)**: what the library
  does, the ideas behind it in plain words, and how its parts fit together.
- **[Getting started](getting-started/installation.md)**: install it, run a first
  analysis, and use your own data.
- **[Tutorials](tutorials/index.md)**: one complete example per question, with
  the output shown.
- **[User guide](estimation.md)**: each topic in depth: which method to choose,
  what it assumes, when it fails, and how it was tested.
- **[Components](components/index.md)**: each part of the package, with a short
  example for every method in it.
- **[API reference](api/core.md)**: every class, function and option.
- **[Resources](resources/faq.md)**: questions and answers, a
  [glossary](resources/glossary.md), and the
  [evidence](resources/evidence.md) from benchmarks.

!!! note "Status: alpha"

    Every method is tested against known answers, but the API may still change
    between minor versions. See the [changelog](resources/changelog.md).
