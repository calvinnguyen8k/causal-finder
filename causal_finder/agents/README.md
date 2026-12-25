# `causal_finder.agents`: direct and spillover effects on networks

When customers influence each other (referrals, households, payment
networks), a campaign changes the outcomes of the people it reaches **and of
their neighbours**. One experiment can separate the two if the randomised
design is known and the analysis keeps them apart. This module gives the
designs, the estimators and an agent simulator whose treatment can never
leak.

For a campaign that reaches each customer with probability `s` (the
`saturation`), against a baseline `b` (usually 0, no campaign):

| Effect | Definition | Reads as |
|---|---|---|
| direct | `m(1, s) - m(0, s)` | being treated yourself, neighbours as under `s` |
| spillover | `m(0, s) - m(0, b)` | what your neighbours' treatment does to you when you are untreated |
| total | `m(1, s) - m(0, b)` | treated in a campaign at `s`, against no campaign |
| overall | mean outcome at `s` minus at `b` | the campaign's effect on the average customer |

`cf.NetworkEffects(treatment, outcome, saturation=s, baseline=b)` asks for all four.

| Name | Use it to |
|---|---|
| [`Bernoulli`, `CompleteRandomization`, `ClusterRandomization`, `TwoStageSaturation`](#designs) | describe (and draw) how treatment was randomised |
| [`NeighbourCount`, `FractionTreatedNeighbours`, `AnyTreatedNeighbour`](#exposure-mappings) | say how neighbours' treatments reach a customer |
| [`HajekExposure`](#hajekexposure) | design-based estimates; no outcome model |
| [`ExposureRegression`](#exposureregression) | model-based estimates; more precise if the outcome is linear in the treated share |
| [`NetworkDynamics`, `contagion_world`](#networkdynamics) | simulate agents that change over time, with exact effects |
| [`erdos_renyi`, `watts_strogatz`, `barabasi_albert`, `grid`, `stochastic_block`](#networks) | generate undirected networks |
| [`dependency_matrix`](#dependency_matrix) | which units' estimates are dependent, for variances |

The longer guide, with coverage results, is [docs/agents.md](../../docs/agents.md).
All the examples below run as written (CI runs them), in order.

```python
import numpy as np

import causal_finder as cf
from causal_finder import agents
from causal_finder.simulate import Bernoulli as Coin, Gaussian, Linear, NeighbourMean, NetworkSCM, simulate

# 20 communities of 40 customers
adj, community = agents.stochastic_block([40] * 20, p_in=0.2, p_out=0.002, random_state=0)
n = adj.shape[0]

# a world with own effect 1 and 2 x the share of treated neighbours
world = NetworkSCM(
    {"t": Coin(0.5), "share": NeighbourMean("t", adj), "y": Linear({"t": 1.0, "share": 2.0}, noise=Gaussian(1.0))},
    adj,
)
ds = simulate(world, n, random_state=0, treatment="t", outcome="y")
q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0)
print(ds.truth.answer(q))            # the true direct, spillover, total and overall effects
```

## Designs

A design draws a read-only `Assignment`: nothing can change who was treated
afterwards (causalsim's simulator let treatment drift into the control group;
here a write raises an error).

```python
from causal_finder import agents

bern = agents.Bernoulli(n=n, p=0.5)                        # each unit independently
complete = agents.CompleteRandomization(n=n, n_treated=n // 2)   # exactly n_treated units
cluster = agents.ClusterRandomization(n=n, clusters=community, p=0.5)   # whole communities
two_stage = agents.TwoStageSaturation(clusters=community, saturations=(0.0, 0.5))
# two-stage: each community gets a saturation (0% or 50%), then units within it are randomised

assignment = two_stage.draw(random_state=1)
print(assignment.treatment)                 # 0/1 per unit, read-only
print(assignment.cluster_saturation)        # the saturation each community got
print(two_stage.describe())
print(two_stage.treated_probability()[:5])  # P(treated) per unit
```

- `draw_many(n_draws)` gives many assignments at once.
- `exposure_probabilities(adjacency)` gives each unit's probability of every
  `(own treatment, number of treated neighbours)` as an `ExposureTable`:
  exact for Bernoulli and complete randomisation, Monte Carlo otherwise.
- `Design` is the base class: subclass it and implement `draw` for your own.

**Which design.** To estimate spillover against no campaign (`baseline=0`)
you need untreated customers with no treated neighbours. A two-stage design
with some 0% communities gives them; a Bernoulli design gives very few (the
`effective_sample_size` check warns). Whole-cluster randomisation never
treats a customer whose neighbours are all untreated, so direct effects at
`s < 1` are not supported (the `network_overlap` check warns).

## Exposure mappings

The estimators assume a customer's outcome depends on others' treatments only
through a summary of the neighbours' treatments:

```python
from causal_finder import agents

print(agents.NeighbourCount())                     # each number of treated neighbours is its own level (default)
print(agents.FractionTreatedNeighbours(bins=3))    # share treated, in 3 bins on [0, 1]
print(agents.AnyTreatedNeighbour())                # at least one treated neighbour, or not
```

Subclass `ExposureMapping` (implement `level(k, d)` and `n_levels`) for your
own. **Fails when:** outcomes depend on neighbours further away (contagion: my
neighbour's outcome changes mine).

## HajekExposure

Design-based: each unit is weighted by the probability of its exposure under
the target allocation over its probability under the design (Aronow and
Samii, 2017). No outcome model.

```python
import numpy as np
from causal_finder import agents

data = ds.with_assignment("t", np.asarray(assignment.treatment)).data   # outcomes under the design's draw
# with real data: cf.CausalData(frame, treatment="t", outcome="y", network=adj)

res = agents.HajekExposure(two_stage, random_state=0).fit(data).estimate(q)
print(res.table(0.9))                   # direct, spillover, total, overall: estimate, se, interval
print(res.interval("spillover", 0.9))
print(res.diagnostics)                  # network_overlap, effective_sample_size, variance
```

- **Options:** `design` (required: the one that was actually used),
  `exposure`, `n_draws` (Monte Carlo draws for exposure probabilities).
- **Standard errors** allow for dependence: units within distance 2 for
  unit-level designs; a leave-one-cluster-out jackknife for cluster designs.
  They are NaN when nearly every unit depends on every other, or one unit or
  cluster carries the estimate.
- **Assumes:** the design is right; the exposure mapping is right (no
  contagion); the design produces the exposures the target allocation needs.
- **Fails when:** there is contagion (in the test, spillover is
  underestimated and its 90% interval covers about half the time), or the
  design rarely produces the needed exposures (wide intervals; checks warn).
  The `variance` check warns with fewer than 20 clusters or more than 30% of
  edges between clusters.

## ExposureRegression

Least squares of the outcome on own treatment, the share of treated
neighbours and their interaction (plus centred covariates).

```python
from causal_finder import agents

reg = agents.ExposureRegression(two_stage).fit(data)
print(reg.estimate(q).table(0.9))
print(reg.coefficients())               # intercept, own treatment, share, interaction
```

- **Assumes:** the outcome is linear in the treated share.
- **Fails when:** spillover is non-linear in the share (its spillover is then
  biased; Hájek is not) or there is contagion. If own treatment and the share
  always move together (whole clusters without outside links), the separate
  effects are NaN and the `identification` check fails.

`NetworkEffectsResult` (both estimators): `estimate` (a Series of the four
effects), `table(level)`, `interval(effect, level)`, `means` (the estimated
`m(t, s)` values), `summary()`.

## NetworkDynamics

Agents on a network whose states change each step by a rule you write. The
treatment is frozen: a rule that tries to change it raises
`TreatmentWriteError`. `network_effects` computes the **exact** effects of the
population, even with contagion, by rerunning the dynamics under the target
allocation with the same noise.

```python
import causal_finder as cf
import numpy as np
from causal_finder import agents

def update(ctx):     # ctx is a Context: read anything, write only the states
    a = ctx.state["spend"]
    target = ctx.covariates["x"] + ctx.treatment + ctx.neighbour_mean(ctx.treatment)
    return {"spend": 0.7 * a + 0.3 * target + 0.2 * ctx.noise("spend")}

ws = agents.watts_strogatz(500, k=4, p=0.1, random_state=0)
x = np.random.default_rng(0).normal(size=500)
dyn = agents.NetworkDynamics(ws, update, init={"spend": 0.0}, steps=10, covariates={"x": x})

treated = np.asarray(agents.Bernoulli(n=500, p=0.5).draw(5).treatment)
print(dyn.run(treated)["spend"])                                     # final spend of every agent
dyn_data = dyn.data(treated, outcome="spend")                 # a CausalData with the network attached
dq = cf.NetworkEffects("treated", "spend", saturation=0.5, baseline=0.25)
print(dyn.network_effects(dq, n_draws=20))                            # exact effects for this population
print(agents.HajekExposure(agents.Bernoulli(n=500, p=0.5)).fit(dyn_data).estimate(dq).table(0.9))
```

`Context` gives `step`, `state`, `treatment`, `covariates`,
`neighbour_mean(values)` and `noise(name)` (fixed per agent, step and name,
so reruns share their noise).

`contagion_world(adjacency, direct, spillover, contagion)` is a ready-made
activity world. With `contagion > 0` an agent's activity depends on its
neighbours' activity, which breaks the exposure-mapping assumption on
purpose, to show the failure.

```python
import causal_finder as cf
from causal_finder import agents

cw = agents.contagion_world(ws, direct=1.0, spillover=1.0, contagion=0.5, random_state=1)
print(cw.network_effects(cf.NetworkEffects("treated", "activity", saturation=0.5, baseline=0.25), n_draws=10))
```

## Networks

All generators return undirected 0/1 sparse adjacency matrices with no
self-loops (also importable from `cf.simulate.networks`).

```python
from causal_finder import agents

print(agents.erdos_renyi(200, mean_degree=4, random_state=0))
print(agents.watts_strogatz(200, k=4, p=0.1, random_state=0))    # small world
print(agents.barabasi_albert(200, m=2, random_state=0))          # scale free
print(agents.grid(200))                                          # 4-neighbour lattice
adj2, blocks = agents.stochastic_block([50, 50], p_in=0.1, p_out=0.01, random_state=0)   # communities
```

## dependency_matrix

Units `i` and `j` are dependent when their closed neighbourhoods touch a
common randomisation block. The estimators use it for their variances.

```python
from causal_finder import agents

D = agents.dependency_matrix(adj, bern.blocks())
print(D.sum(axis=1).mean())          # average number of units each unit's estimate depends on
```
