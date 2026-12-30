# 8. Spillover between customers

Customers talk. If you give an offer to one person, their friends may react too. Then the usual
comparison of contacted and not contacted customers goes wrong, because the "not contacted" were affected as
well.

This tutorial separates the effect on the people you contact from the effect on the people around them.

## 1. A network of customers

60 communities of 40 customers. Most links are inside a community. In this world an offer adds
1 to a customer's own spending, and up to 2 more if all of their contacts have the offer.

```python
from causal_finder import agents
from causal_finder.simulate import (
    Bernoulli,
    Gaussian,
    Linear,
    NeighbourMean,
    NetworkSCM,
    simulate,
)

links, community = agents.stochastic_block(
    [40] * 60, p_in=0.2, p_out=0.002, random_state=0
)
world = NetworkSCM(
    {
        "offer": Bernoulli(0.5),
        "share_of_contacts": NeighbourMean("offer", links),
        "spending": Linear(
            {"offer": 1.0, "share_of_contacts": 2.0}, noise=Gaussian(1.0)
        ),
    },
    links,
)
ds = simulate(
    world, links.shape[0], random_state=0, treatment="offer", outcome="spending"
)
```

## 2. Why the plain comparison misses it

```python
from causal_finder.estimation import DifferenceInMeans

print(DifferenceInMeans().fit_estimate(ds.data).estimate)
```

The offers were given at random, so this looks like a clean test. It finds an effect of about 1<!-- = DifferenceInMeans().fit_estimate(ds.data).estimate -->. But giving half of the
customers an offer raises the average by 1.5<!-- = ds.truth.answer(cf.NetworkEffects("offer", "spending", saturation=0.5, baseline=0.0))["overall"] --> compared with doing nothing, because everyone also gains from their contacts. The plain
comparison cannot see that: both groups have contacts with offers.

## 3. Design the test for it

To see the spillover, some communities must get **no** offers at all. A two-stage test does this: first choose communities at random, then
customers inside the chosen ones.

```python
import numpy as np

from causal_finder import agents

# 0% or 50% of a community
design = agents.TwoStageSaturation(clusters=community, saturations=(0.0, 0.5))
assignment = design.draw(random_state=1)
# what happens under this test
data = ds.with_assignment("offer", np.asarray(assignment.treatment)).data
```

With real customers, use the design to choose who gets the offer, wait, and put the outcomes into
`cf.CausalData(frame, treatment=..., outcome=..., network=links)`.

## 4. Estimate all four effects

```python
import causal_finder as cf
from causal_finder import agents

question = cf.NetworkEffects("offer", "spending", saturation=0.5, baseline=0.0)
res = agents.HajekExposure(design, random_state=0).fit(data).estimate(question)
print(res.table().round(2))
print(ds.truth.answer(question))
```

<!-- figure: intervals([(name, *res.table().loc[name, ["estimate", "lo", "hi"]], ds.truth.answer(question)[name]) for name in ("direct", "spillover", "total", "overall")], "Offers to half of the customers, against no offers", scale=1, unit="spending") -->

| Effect | Read it as |
|---|---|
| direct | what the offer does to the customer who gets it |
| spillover | what it does to customers without an offer, through their contacts |
| total | both together, for a customer who gets it |
| overall | the average over everyone: the number for the business case |

## What to remember

1. If customers influence each other, plan for it **before** the test: leave some groups completely out.
2. Report direct and spillover effects separately.
3. The method assumes that effects reach only direct contacts. If they travel further, spillover is underestimated.

**Go deeper:** [Agents and networks guide](../agents.md) ·
[all designs and estimators](../components/agents.md)
