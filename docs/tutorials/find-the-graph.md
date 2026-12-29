# 5. Find the causal graph

In the [first tutorial](first-tutorial.md) we drew the graph ourselves. Can it be
learned from data? Partly. This tutorial shows what an algorithm can find, what it
cannot, and how a little knowledge helps a lot.

## 1. The data and the true graph

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
columns = ["tenure", "segment", "log_balance", "engagement", "offer", "churned_6m"]
data = cf.CausalData(ds.data.frame[columns])

known = ds.truth.admg.subgraph(columns)
truth = cf.DAG(known.nodes, known.edges)   # only a simulated world can tell us this
```

<!-- figure: dag(truth) -->

## 2. Let an algorithm find it

`PC` is the default method. It starts with every pair of variables connected. It then
removes a line whenever two variables turn out to be unrelated once others are held
fixed. Finally it works out as many directions as it can.

```python
import causal_finder as cf
from causal_finder.discovery import PC

found = PC(alpha=0.01).fit(data).estimate()
print(cf.evaluate.graph_metrics(found.estimate, truth))
```

<!-- figure: dag(found.estimate) -->

A line without an arrow means that the data cannot tell the direction.

The good news: every connection is right (`adjacency_precision` and `adjacency_recall` are 1). The bad news: some
arrows point the wrong way. Here churn seems to *cause* the offer, which is
impossible, because the offer came first.

<!-- check: cf.evaluate.graph_metrics(found.estimate, truth)["adjacency_precision"] == cf.evaluate.graph_metrics(found.estimate, truth)["adjacency_recall"] == 1 and "churned_6m" in found.estimate.parents("offer") -->

## 3. Add what you know

You know the order of events. First come the customer's traits, then the offer, then churn. Say so
with `tiers`: nothing in a later tier can cause something in an earlier one.

```python
import causal_finder as cf
from causal_finder.discovery import PC

tiers = {
    "tenure": 0,
    "segment": 0,
    "log_balance": 0,
    "engagement": 0,
    "offer": 1,
    "churned_6m": 2,
}
better = PC(alpha=0.01, tiers=tiers).fit(data).estimate()
print(cf.evaluate.graph_metrics(better.estimate, truth))
```

<!-- figure: dag(better.estimate) -->

All arrows that are drawn are now right (`arrowhead_precision` is 1), and one line is left
without a direction. `shd` counts the edges that differ from the truth: it fell from 6<!-- = cf.evaluate.graph_metrics(found.estimate, truth)["shd"] --> to 1<!-- = cf.evaluate.graph_metrics(better.estimate, truth)["shd"] -->.

<!-- check: cf.evaluate.graph_metrics(better.estimate, truth)["arrowhead_precision"] == 1 and len(better.estimate.undirected_edges()) == 1 -->

## 4. How stable is it?

One run gives one graph, with no sign of how sure it is. Repeat it on resampled data and count how often
each edge appears:

```python
import pandas as pd

from causal_finder.discovery import PC, BootstrapEnsemble

# fewer customers, to see some uncertainty
sample = data.split(0.8, random_state=0)[1]
stable = (
    BootstrapEnsemble(PC(alpha=0.01, tiers=tiers), n_bootstrap=20, random_state=0)
    .fit(sample)
    .estimate()
)
frequency = pd.Series(
    {" ".join(edge): share for edge, share in stable.edge_confidence.items()}
)
print(frequency.sort_values(ascending=False))
```

With 16,000<!-- = len(sample.frame) --> customers, most edges still appear in nearly every run, but the arrow from `segment` to
`churned_6m` often goes missing. An edge that appears in nearly every run is stable. That is not the same as true: a method can
make the same mistake every time.

<!-- check: frequency["segment -> churned_6m"] < 0.5 and (frequency > 0.8).sum() == 9 -->

## What to remember

1. Treat a learned graph as a draft to discuss with people who know the business.
2. Always give the time order. It is free, and it fixes most wrong arrows.
3. These methods assume that no common cause is missing from the data. If one is, they can
   draw an arrow where there is none.

**Which method?** `PC` for most data, `DirectLiNGAM` when relations are linear and the noise is not bell-shaped,
`VARLiNGAM` or `Granger` for time series. The
[discovery guide](../discovery.md) compares them.

**Go deeper:** [Discovery guide](../discovery.md) ·
[every method, with an example](../components/discovery.md)
