# Agents and networks: direct and spillover effects

When customers influence each other (referrals, households, social or
payment networks), a campaign changes the outcomes of the people it reaches
and of their neighbours. One experiment can separate the two, if the design
is known and the analysis keeps them apart (design.md, Section 4.7 and
Phase 6).

```python
import numpy as np
import causal_finder as cf
from causal_finder import agents

adj, community = agents.stochastic_block([40] * 30, p_in=0.2, p_out=0.002, random_state=0)
design = agents.TwoStageSaturation(clusters=community, saturations=(0.0, 0.5))
assignment = design.draw(random_state=1)           # read-only: nothing can change who was treated

# a simulated world: own effect 1, plus 2 x the share of treated neighbours
from causal_finder.simulate import Bernoulli as Coin, Gaussian, Linear, NeighbourMean, NetworkSCM, simulate
world = NetworkSCM(
    {"t": Coin(0.5), "share": NeighbourMean("t", adj), "y": Linear({"t": 1.0, "share": 2.0}, noise=Gaussian(1.0))},
    adj,
)
ds = simulate(world, adj.shape[0], random_state=0, treatment="t", outcome="y")
data = ds.with_assignment("t", np.asarray(assignment.treatment)).data   # outcomes under the design's draw
# with real data: cf.CausalData(frame, treatment="t", outcome="y", network=adj)

q = cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0)
res = agents.HajekExposure(design).fit(data).estimate(q)
print(res.table(0.9))          # direct, spillover, total, overall with intervals
print(ds.truth.answer(q))      # the true values in this world
```

## The effects

For a campaign that reaches each customer with probability `s`, write
`m(t, s)` for the mean outcome when a customer's own treatment is `t` and
everyone else is treated with probability `s` (Hudgens and Halloran, 2008).
Against a baseline allocation `b` (usually 0, no campaign):

| effect | definition | reads as |
|---|---|---|
| direct | `m(1, s) - m(0, s)` | being treated yourself, with neighbours as under `s` |
| spillover | `m(0, s) - m(0, b)` | what your neighbours' treatment does to you when you are untreated |
| total | `m(1, s) - m(0, b)` | treated in a campaign at `s`, against no campaign |
| overall | `E[Y]` at `s` minus at `b` | the campaign's effect on the average customer |

`cf.NetworkEffects(t, y, saturation=s, baseline=b)` asks for all four;
`ds.truth.answer(query)` gives them exactly in a simulated network world.

## Designs

| design | assignment | good for |
|---|---|---|
| `Bernoulli(n, p)` | each customer with probability `p` | direct effects; spillover between two positive saturations |
| `CompleteRandomization(n, n_treated)` | exactly `n_treated` customers | the same, with a fixed budget |
| `ClusterRandomization(clusters, p)` | whole clusters | total effect of treating everyone in a cluster |
| `TwoStageSaturation(clusters, saturations)` | clusters get a saturation, then customers within | direct and spillover against no treatment |

A drawn `Assignment` is read-only. causalsim's agent simulator let assigned
treatments drift toward neighbours' values until almost everyone was
"treated"; here an attempt to write to an assignment raises an error.

Each design gives the probability of every exposure for every customer
(`design.exposure_probabilities(adjacency)`): exactly for Bernoulli and
complete randomisation, and by Monte Carlo over the design otherwise, with
`(count + 1)/(draws + 1)` so that no possible exposure has probability 0.

## Exposure mappings

The estimators assume a customer's outcome depends on others' treatments
only through the number of treated neighbours (`NeighbourCount`, the
default), or through a coarser summary: `FractionTreatedNeighbours(bins=3)`,
`AnyTreatedNeighbour()`. Outcomes that depend on neighbours further away
(contagion: my neighbour's outcome changes mine) break this assumption.

## Estimators

**`HajekExposure(design, exposure=None)`**: design-based. Each customer with
own treatment `t` gets the weight `P_s(exposure) / P_design(t, exposure)`,
and `m(t, s)` is the weighted mean (a Hájek ratio; Aronow and Samii, 2017).
It needs no outcome model, but it needs the design to produce the exposures
the target allocation would.

**`ExposureRegression(design=None, covariates=None)`**: model-based. Least
squares of `Y` on own treatment `T`, the share of treated neighbours `G` and
`T x G` (plus centred covariates). Under a Bernoulli allocation at `s` the
expected share is `s`, so `m(t, s) = b0 + b1 t + (b2 + b3 t) s q`, with `q`
the share of customers with neighbours. It is more precise, but biased if the
outcome is not linear in the share. An effect the data do not identify is NaN:
when whole clusters without outside links are treated, `T` and `G` always move
together, and only everyone treated against nobody treated can be compared.

**Standard errors.** Customers are dependent when their exposures share a
randomised unit:

- Unit-level designs: the variance sums `psi_i psi_j` over pairs at network
  distance 2 or less (a dependency-graph variance). That sum can come out near 0
  or negative by chance, so the variance for independent customers is used if it
  is larger. In a small or dense
  network, or when few customers carry an estimate, the residuals are clearly
  smaller than the errors, so the variance is divided by the share they would
  keep if errors were independent. Below 10% there is no standard error (NaN).
- Cluster designs: a leave-one-cluster-out jackknife. The dependency-graph
  version ran about 10% too narrow with 25 clusters; the jackknife allows for
  the small number of clusters.
- The jackknife ignores dependence through edges between clusters. The
  `variance` check warns when more than 30% of edges join clusters, or when
  there are fewer than 20 clusters.

## Checks

- `network_overlap`: the share of the target allocation's exposures that the
  design never produces. Under whole-cluster randomisation a customer is
  never treated while all its neighbours are untreated, so direct effects at
  `s < 1` are not supported: they are NaN when the design cannot produce half of
  the exposures. It also warns when less than 80% of the target's
  exposures appear in the data, and fails, with NaN, for an effect that needs
  exposures nobody has: if every customer has a treated neighbour, the data say
  nothing about a baseline where most have none.
- `effective_sample_size`: the weights' effective sample size against the
  arm size. Against `baseline=0`, a Bernoulli design leaves few untreated
  customers with no treated neighbour (1 in 16 at degree 4 and `p = 0.5`),
  and this check warns. Use a two-stage design with untreated clusters.
- `variance`: which variance was used, and its warnings. It warns when the
  residuals keep less than 70% of the errors' variance.
  With clusters, it names the effects that a single cluster carries (no error).
- `identification` (regression): effects that the data do not identify.

## What the checks show

All tests are in tests/test_agents.py. The worlds are network SCMs with
fixed customers and noise. The design is redrawn and the effects
re-estimated, and the results are compared with the exact effects of that
population.

- **Worlds:** direct only, spillover only, and both, under Bernoulli and
  two-stage designs. Each effect is recovered separately, and in the
  direct-only world the spillover interval covers zero.
- **Coverage:** over 200 redraws per world, 90% intervals covered the truth
  82–97% of the time for both estimators and all four effects. This includes
  a world with no spillover. The checks used a Watts–Strogatz network of
  1,500 customers and a 30-community block model with 23% of edges between
  communities.
- **Small and dense networks** (tests/test_audit_agents_simulate.py): in 300
  redraws each on random networks of 40 to 400 customers, a grid of 49 and
  scale-free networks of 300 and 1,000, 95% intervals covered the truth 74–96%
  of the time with the plain dependency-graph variance, and 93–98% now.
- **Nonlinear spillover:** when spillover grows with the square root of the
  share, the Hájek estimator stays on target. The regression's spillover is
  biased (a documented failure mode).
- **Networks:** all generators return undirected networks with no
  self-loops (a causalsim audit finding: "random" and "small-world" networks
  were directed). The grid takes any number of nodes. Watts–Strogatz without
  rewiring and the grid equal networkx's.
- **Dynamics (tests/test_agent_dynamics.py):** a property test runs random
  networks, batches and rules, including rules that try to return or write
  the treatment, and the treatment never changes. The exact effects match
  brute-force reruns on a 12-agent network with contagion, and match the
  closed form without contagion.
- **Coverage on dynamics:** without contagion (Watts–Strogatz, 1,000 agents,
  Bernoulli 0.5, saturation 0.5 against 0.25), both estimators' 90%
  intervals covered the exact effects 86–90% of the time in a 150-redraw
  check; the slow test requires 82–97% over 200 redraws.
- **Contagion (failure mode):** with `contagion=0.5` the direct effect is
  still recovered, but spillover is underestimated by about 0.13 against a
  true 0.59. In a 150-redraw check, 90% spillover intervals covered the
  truth 53% of the time (Hájek) and 5% (regression).

## Dynamics: agents that change over time

`NetworkDynamics` runs agents on a network for a number of steps. Each step a
rule you write, `update(ctx)`, returns new values of every state. The rule
can read the states, the covariates, the treatment, neighbour averages
(`ctx.neighbour_mean`) and per-agent noise (`ctx.noise(name)`).

```python
import numpy as np
import causal_finder as cf
from causal_finder.agents import Bernoulli, HajekExposure, NetworkDynamics, contagion_world, watts_strogatz

adj = watts_strogatz(1000, k=4, p=0.1, random_state=0)
world = contagion_world(adj, direct=1.0, spillover=1.0, contagion=0.0, random_state=1)

design = Bernoulli(n=1000, p=0.5)
treated = np.asarray(design.draw(5).treatment)
data = world.data(treated, outcome="activity")  # final-step activity, with the network

q = cf.NetworkEffects("treated", "activity", saturation=0.5, baseline=0.25)
print(world.network_effects(q, n_draws=20))  # exact effects of this population
print(HajekExposure(design).fit(data).estimate(q).table(0.9))


# your own rule: read anything, write only the states
def update(ctx):
    a = ctx.state["spend"]
    return {"spend": 0.7 * a + 0.3 * (ctx.covariates["x"] + ctx.treatment + ctx.neighbour_mean(ctx.treatment))
            + 0.2 * ctx.noise("spend")}


x = np.random.default_rng(0).normal(size=1000)
custom = NetworkDynamics(adj, update, init={"spend": 0.0}, steps=10, covariates={"x": x})
print(custom.run(treated)["spend"])  # final spend of every agent
```

- **Treatment freeze:** the treatment is assigned once, before step 0, and
  never changes. The rule sees it as a read-only array, so writing to it
  fails. Returning it as a state raises `TreatmentWriteError`. This closes
  the causalsim audit finding where treatment spread into the control
  group during a simulation.
- **Common random numbers:** an agent's noise depends only on the seed, the
  step and the state's name, so two assignments of the same population
  differ only by the treatment. `run` also takes an `n x B` matrix and runs
  `B` assignments at once with the same noise.
- **Exact effects:** `network_effects(query)` gives the population's true
  direct, spillover, total and overall effects at the final step. It draws
  allocations, flips each agent's own treatment with the others held fixed,
  and reruns the dynamics. It does not assume an exposure mapping, so it
  stays correct when effects travel further than one hop.
- **`contagion_world`:** a synthetic world in which activity moves toward a
  target raised by the agent's own treatment (`direct`), the share of
  treated neighbours (`spillover`) and, optionally, the neighbours' current
  activity (`contagion`).

## Assumptions and failure modes

- **Known design:** the treatment was assigned by the stated design. With
  observational network data these estimators do not apply.
- **Exposure mapping:** interference runs only through the chosen mapping
  (1-hop). Contagion breaks it: when outcomes spread from agent to agent,
  effects reach beyond neighbours, and spillover is underestimated with
  intervals that are too narrow (see the contagion check above). The
  direct effect is less affected.
- **Overlap:** the design produces the exposures the target allocation
  needs; see the checks.
- **Fixed network:** the network is fixed and measured without error.
