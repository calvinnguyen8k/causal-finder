# `causal_finder.simulate`: worlds with known truth

Every method in causal-finder is tested here first: you build (or pick) a
structural causal model, draw data from it, fit a method, and compare the
answer with the **exact** truth, which the simulator knows because it keeps
every unit's noise.

| Name | Use it to |
|---|---|
| [`SCM`](#scm) + [mechanisms](#mechanisms) + [noise](#noise) | write a world variable by variable |
| [`simulate`, `SimulatedDataset`, `Truth`](#simulate-simulateddataset-and-truth) | draw data and get exact answers to any query |
| [`random_dag`, `random_scm`, `linear_gaussian_scm`](#random-graphs-and-models) | random worlds for benchmarks |
| [`linear_total_effect`](#linear_total_effect) | the closed-form effect in a linear world |
| [`TemporalSCM`, `TemporalDataset`](#temporalscm-and-temporaldataset) | worlds over time, with lags and scenario truth |
| [`NetworkSCM`, `NeighbourMean`, `networks`](#networkscm-and-neighbourmean) | worlds where units affect their neighbours |
| [`worlds`](#ready-made-worlds) | ready-made banking worlds: churn, next best offer, campaign tests, A/B tests |

All worlds are invented. None uses real bank data. All the examples below run
as written (CI runs them), in order.

```python
import numpy as np

import causal_finder as cf
from causal_finder import simulate as sim
from causal_finder.simulate import SCM, Categorical, Gaussian, Linear, Threshold
```

## SCM

A dict of `{variable: mechanism}`. The graph is read from each mechanism's
parents, so it must be acyclic. Mechanisms can be listed in any order.

```python
from causal_finder.simulate import Categorical, Gaussian, Linear, SCM, Threshold

scm = SCM({
    "age": Linear(intercept=40, noise=Gaussian(10)),
    "segment": Categorical.from_probs(["mass", "affluent"], [0.7, 0.3]),
    "offer": Threshold({"age": -0.03, "segment": {"affluent": 0.8}}, intercept=1.0),   # binary, confounded
    "spend": Linear({"offer": 2.0, "age": 0.1, "segment": {"affluent": 5.0}}, noise=Gaussian(3)),
})
print(scm.graph)                          # the DAG
print(scm.sample(5, random_state=0))      # a plain DataFrame

print(scm.do(offer=1))                    # intervene: offer set to 1 for everyone (a new SCM)
print(scm.shift(age=5))                   # add 5 to age
print(scm.cut("age", "offer"))            # remove one edge (age no longer affects the offer)
print(scm.policy("offer", lambda pa, rng: (pa["age"] < 35).astype(int), parents=["age"]).sample(3, 0))   # a rule
print(scm.replace("spend", Linear({"offer": 3.0, "age": 0.1}, noise=Gaussian(3))))
```

`hidden=["u"]` marks unobserved variables (they are dropped from the data
but kept in the truth). `sample_noise`, `evaluate` and `to_frame` are the
steps `sample` runs, for when you need the noise itself.

## Mechanisms

Each mechanism says how one variable is made from its parents and its own
noise. Categorical parents take one coefficient per level:
`{"segment": {"affluent": 0.8}}`.

| Mechanism | Variable | Form |
|---|---|---|
| `Linear(coefs, intercept, noise)` | continuous | `intercept + sum(coef * parent) + noise` |
| `Additive(f, parents, noise)` | continuous | any `f(parents) + noise` |
| `Threshold(coefs, intercept, noise)` | binary | `1[eta + noise > 0]` (logistic noise by default) |
| `Bernoulli(p)` | binary root | 1 with probability `p` |
| `Categorical(levels, scores, intercepts)` | categorical | Gumbel-max: `softmax(eta)` probabilities; `.from_probs(levels, probs)` for a root |
| `Poisson(coefs, intercept)` | count | rate `exp(eta)` |
| `WeibullTime(coefs, scale, shape)` | event time | Weibull proportional hazards; `exp(coef)` is a hazard ratio |
| `Deterministic(f, parents)` | any | no noise, for derived columns |
| `Custom(fn, parents, noise)` | any | `fn(parents, noise)` |

```python
import numpy as np
from causal_finder.simulate import Additive, Bernoulli, Custom, Deterministic, Gaussian, Poisson, SCM, WeibullTime

world = SCM({
    "vip": Bernoulli(0.2),
    "x": Additive(lambda pa: np.sin(pa["vip"] * 2.0), parents=["vip"], noise=Gaussian(1.0)),
    "visits": Poisson({"x": 0.3}, intercept=1.0),
    "churn_time": WeibullTime({"x": -0.5, "vip": -0.7}, scale=0.05, shape=1.2),
    "churned_12m": Deterministic(lambda pa: (pa["churn_time"] <= 12).astype(int), parents=["churn_time"], kind="binary"),
    "score": Custom(lambda pa, u: pa["x"] * u, parents=["x"], noise=Gaussian()),
})
print(world.sample(3, random_state=0))
```

Counterfactuals are exact for every mechanism: each unit keeps its noise under
any intervention.

## Noise

Passed as `noise=` to mechanisms that take it: `Gaussian(scale)`,
`Laplace(scale)`, `Logistic(scale)`, `StudentT(df, scale)`,
`Uniform(low, high)`, `Uniform01()` (for inverse-CDF mechanisms),
`Gumbel(k)` (used by `Categorical`), `Empirical(values)` (resample observed
values, such as residuals).

```python
import numpy as np
from causal_finder.simulate import Empirical, Laplace, Linear, StudentT, Uniform

heavy = Linear({"age": 0.1}, noise=StudentT(df=3, scale=2.0))      # heavy tails
lingam_friendly = Linear({"age": 0.1}, noise=Uniform(-1, 1))       # non-Gaussian: LiNGAM can orient it
resampled = Linear({"age": 0.1}, noise=Empirical(np.random.default_rng(0).laplace(size=1_000)))
```

## simulate, SimulatedDataset and Truth

`simulate(scm, n, treatment=, outcome=, covariates=)` draws `n` units and
returns a `SimulatedDataset`:

- `.data`: a `CausalData` with the roles set, ready for any method;
- `.truth`: a `Truth` that answers any query exactly for these units;
- `.graph`: the true DAG; `.split(test_size)` splits rows and truth together;
- `.with_assignment(treatment, values)`: the same units and noise under a
  different treatment assignment (for designed experiments).

```python
import causal_finder as cf
from causal_finder import simulate as sim

ds = sim.simulate(scm, 5_000, random_state=0, treatment="offer", outcome="spend", covariates=["age", "segment"])
q = cf.ATE("offer", "spend")
print(ds.truth.answer(q))                      # exact effect in this sample (2.0)

res = cf.estimation.AIPW(random_state=0).fit(ds.data).estimate(q)
print(cf.evaluate.score(res, ds.truth))        # error and coverage against the truth

print(ds.truth.ite(cf.ITE("offer", "spend")).head())                    # each unit's own effect
print(ds.truth.potential_outcomes("offer", "spend", arms=(0, 1)).head())
print(ds.truth.counterfactual(cf.Counterfactual(do={"offer": 1}, outcome="spend", units=(0, 1, 2))))
print(ds.truth.policy_value(lambda X: (X["age"] < 35).astype(int), "offer", "spend"))
train, test = ds.split(0.3, random_state=0)
```

`Truth` also answers `CATE`, `Uplift`, `ProbabilityOfCausation`,
`SurvivalEffect`, `NetworkEffects` and `Structure` queries.
`truth.propensity(treatment)` gives each unit's true probability of every
arm given the treatment's parents (exact for logistic, probit and
categorical mechanisms, Monte Carlo otherwise); the overlap-weighted effect
`cf.ATE(..., population="overlap")` uses it. It raises when the treatment
has hidden parents or a design set it.

## Random graphs and models

```python
from causal_finder import simulate as sim

dag = sim.random_dag(10, expected_degree=2.0, kind="er", random_state=0)     # also "scale_free", "layered"
lin = sim.linear_gaussian_scm(dag, coef_range=(0.5, 1.5), noise="gaussian", random_state=0)
mixed = sim.random_scm(dag, kinds={"binary": 0.3, "continuous": 0.7}, nonlinear=0.3, noise="mixed", random_state=0)
bench = sim.simulate(lin, 2_000, random_state=0)
```

These live in `cf.simulate.generators` and are re-exported here.

- `random_dag`: nodes are named `x0..x{n-1}` in a causal order.
- `linear_gaussian_scm`: coefficients bounded away from zero, random signs;
  `noise="uniform"` or `"laplace"` for LiNGAM tests.
- `random_scm`: mixed types (`kinds` gives shares or a type per node),
  a share of non-linear mechanisms, `hidden=` nodes for confounding tests.

## linear_total_effect

The total effect of one variable on another in a model whose mechanisms on
the way are `Linear`: the sum over directed paths of the products of
coefficients.

```python
from causal_finder import simulate as sim

print(sim.linear_total_effect(lin, "x0", "x9"))
```

## TemporalSCM and TemporalDataset

Mechanisms can read lags with `"name[t-k]"`; `init` gives starting values.

```python
import causal_finder as cf
from causal_finder import simulate as sim
from causal_finder.simulate import Gaussian, Linear

tw = sim.TemporalSCM(
    {
        "x": Linear({"x[t-1]": 0.6}, intercept=0.5),
        "y": Linear({"x": 1.0, "y[t-1]": 0.5, "x[t-1]": -0.3}, noise=Gaussian(0.7)),
    },
    init={"x": 0.0, "y": 0.0},
)
print(tw.graph)                                     # a TimeGraph: (source, target, lag) edges
panel = tw.simulate(n=100, n_steps=30, random_state=0)
print(panel.frame.head())                           # unit, time, x, y

ramp = cf.Scenario("ramp").at(20, x=cf.Ramp(3.0, over=3))
print(panel.trajectory(ramp, "y"))                   # every unit's exact path under the scenario (steps x units)
print(panel.scenario_effect(ramp, None, "y"))       # exact average effect per step, against no intervention
```

## NetworkSCM and NeighbourMean

A world over the units of a fixed network. `NeighbourMean(source, adjacency)`
is a unit's neighbours' average of `source`, which is how spillover enters.
The number of units is fixed by the network.

```python
import causal_finder as cf
from causal_finder import simulate as sim
from causal_finder.simulate import Bernoulli, Gaussian, Linear, NeighbourMean, NetworkSCM

adj = sim.networks.watts_strogatz(500, k=4, p=0.1, random_state=0)
nw = NetworkSCM(
    {"t": Bernoulli(0.5), "share": NeighbourMean("t", adj), "y": Linear({"t": 1.0, "share": 2.0}, noise=Gaussian())},
    adj,
)
nds = sim.simulate(nw, 500, random_state=0, treatment="t", outcome="y")
print(nds.truth.answer(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.0)))   # direct 1, spillover about 1
```

`sim.networks` has `erdos_renyi`, `watts_strogatz`, `barabasi_albert`, `grid`
and `stochastic_block` (see [agents](../agents/README.md#networks)), and for a network
of your own `check_undirected(links)`, which raises an error if it cannot be used, and
`degrees(links)`, the number of links of each customer.

## Ready-made worlds

`cf.simulate.worlds` has four banking worlds, each with documented effects,
confounding you can turn up, and exact truth. They are invented: the
variables, effect sizes and costs are made up to exercise the methods, and
none comes from a real bank.

In each world the **true effect** is computed from every simulated
customer's own outcome under each offer (the simulator keeps each customer's
noise), so it is exact for the sample drawn, not an estimate. Offers are
targeted on customer traits by default, so comparing offered with
non-offered customers is confounded; `randomized=True` gives a randomised
test instead. (`campaign_2x2` and `ab_test` are always randomised, and
`ab_test`'s truth is that of the population its customers are drawn from.)

### churn

**Churn** is a customer leaving the bank: closing their accounts or moving
their money elsewhere. Banks try to keep customers with retention offers.
This world asks: does a retention offer reduce churn, and for whom?

- **Customers:** `tenure` (time with the bank), `segment` (`mass`,
  `affluent`, `sme` for small businesses), `log_balance` and `engagement`
  (how actively they use the bank). A hidden `stress` (financial stress) can
  drive both the offer and churn when `hidden_confounding > 0`.
- **Treatment** `offer`: `none`, `fee_waiver` (fees waived; helps
  low-balance customers most) or `rate_bump` (a better savings rate; helps
  high-balance customers most). Less engaged customers are more likely to get
  a fee waiver, and richer ones a rate bump.
- **Outcome**, two views of the same churn time: yes/no `churned_6m` (1 if
  the customer left within 6 months), and time to churn (`churn`, with
  `months_observed` and `churned`), observed for 6 to 24 months and censored
  after that, or earlier with `dropout=` (the customer left the data for
  another reason, such as an account migration).
- **True effect:** for example, `ATE("offer", "churned_6m", ("fee_waiver",
  "none"))` is how the 6-month churn rate would change if every customer got
  a fee waiver instead of nothing: about 14% to 10%, so about -0.04. Offer
  effects are set as hazard ratios, so the effect on time to churn is exact
  too (`cf.SurvivalEffect`).

```python
import causal_finder as cf
from causal_finder import simulate as sim

ch = sim.worlds.churn(n=4_000, random_state=0)
print(ch.data.frame.head())
print(ch.truth.answer(cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))))   # about -0.04

print(sim.worlds.churn(n=2_000, randomized=True, random_state=0))            # a randomised test
print(sim.worlds.churn(n=2_000, hidden_confounding=1.0, random_state=0))     # an unobserved driver of offer and churn
print(sim.worlds.churn(n=2_000, dropout=0.04, dropout_by=1.0, random_state=0))   # censoring that depends on engagement
print(sim.worlds.churn_scm())                                                # the SCM behind it
```

### nba_nbo

**Next best action (NBA)** or **next best offer (NBO)** means choosing, for
each customer, the action or product offer that does the most good compared
with doing nothing, or choosing nothing. NBA is the general term (any
action); NBO is the case where the actions are product offers, which is what
this world simulates. Causally it is an uplift question (how much does each
offer change this customer's chance of buying?) followed by a policy (who
gets which offer, within a budget).

- **Customers:** `age`, `log_income`, `digital` (1 if they use digital
  banking) and `products_held`. A hidden `intent` (already looking for a new
  product) can drive both targeting and conversion when
  `hidden_confounding > 0`.
- **Treatment** `offer`, four arms: `none` (the control), `credit_card`
  (works best for young, digital customers), `personal_loan` (middle
  incomes) and `savings_plus` (higher incomes, older customers). By default a
  legacy rule assigns offers using the same traits.
- **Outcomes:** `converted` (1 if the customer took up a new product in the
  window) and `margin` (the product's value if converted, minus the offer's
  cost, in made-up currency units; `VALUE` and `COST` in the module).
- **True effect:** each offer's uplift against `none`, for each customer
  (`cf.ITE`, `cf.Uplift`) and on average: a credit card offer raises
  conversion from about 7% to 17%. Because the best offer differs between
  customers, `nba_expected_outcomes` gives each customer's exact expected
  outcome under every offer, which gives the true best policy and the true
  value of any policy.

```python
from causal_finder import simulate as sim

nb = sim.worlds.nba_nbo(n=4_000, random_state=0)
print(sim.worlds.NBA_OFFERS)
print(sim.worlds.nba_expected_outcomes(nb.data.frame.head(), outcome="margin"))   # exact E[margin | covariates] per offer
print(sim.worlds.nba_scm(hidden_confounding=0.5))
```

### campaign_2x2

A **campaign test** checks whether a marketing campaign (for example a call
or message promoting a product) works. Here two selection methods each pick
customers: a business rule (or random selection) and a model. Within each,
a random holdout group is not contacted, and the outcome `converted` (1 if
the customer took up the product) is compared between the campaign and
holdout groups.

- **Treatment:** assignment to the campaign (`group`: `holdout` or
  `campaign`) and actual contact (`contacted`). They differ when holdouts
  are contacted anyway (contamination, set with `contamination=`) or
  campaign customers are never reached (`non_delivery=`).
- **True effects:** the campaign effect within each arm, as ITT (effect of
  being assigned) and CACE (effect of contact on customers whose contact
  followed their assignment), and the **model effect**: how much more the
  campaign gains on the model's picks than on the rule's. Also the **rollout
  effect**: the campaign as delivered against contacting nobody.
- **Bad records:** `unrecorded=` (contacts to holdouts missing from the data),
  `moved_holdouts=` (contacted holdouts shown as campaign customers) and
  `late_contact=` (holdouts contacted part-way through the window).

Returns a `CampaignDataset` with `data`,
`design` (a `FactorialCampaign`), `full` (latent per-customer quantities) and
`truth` (a `CampaignTruth` with `per_arm` and `interaction`).

```python
from causal_finder import simulate as sim

camp = sim.worlds.campaign_2x2(n_base=50_000, volume=8_000, contamination={"model": 0.1}, random_state=0)
print(camp.truth.per_arm)        # true ITT, CACE, ... per selection arm
print(camp.truth.interaction)    # true model effect (model minus rule)
```

See [experiments](../experiments/README.md) for the estimator.

### ab_test

A plain **A/B test**: customers are put at random into a control group and one
or more variants, and several metrics are compared.

- **Metrics:** `converted` and `complained` (0/1), `transactions` (a count) and
  `fees` (their total). Fees per transaction is a ratio of the last two.
- **True effects:** you set them as relative changes in `lifts=`, for
  `"converted"`, `"complained"`, `"transactions"` and `"fee"` (per transaction).
- **Complications:** `n_branches=` randomises whole branches,
  `actual_shares=` breaks the planned split, `only_in="north"` limits the
  effects to one `region`. `entry_days=28` lets customers enter over four weeks
  (column `entered`), and `drift=` changes the outcomes over those days.

Returns an `ABDataset` with `data`, `planned_shares` and `truth` (an `ABTruth`).

```python
from causal_finder import simulate as sim

ab = sim.worlds.ab_test(n=10_000, lifts={"offer": {"converted": 0.2, "fee": 0.05}}, random_state=0)
print(ab.truth.table)                    # exact values per metric and variant
print(ab.truth["converted", "offer"])    # the true difference
print(ab.truth.by_region)                # the same per region
```
