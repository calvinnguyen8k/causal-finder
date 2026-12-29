# `causal_finder.futures`: simulate scenarios over time, and choose policies

Two kinds of question:

- **Scenarios over time.** "What will engagement do over the next 24 months
  if we ramp outreach to 40% from month 3?" Answered with trajectories per
  Monte Carlo draw, so every answer has an interval, and two scenarios are
  compared on the same draws.
- **Policies.** "Which offer should each customer get, within a budget?"
  Learned from data, then valued on held-out data.

| Name | Use it to |
|---|---|
| [`TemporalSCM`](#temporalscm) | write a model yourself: equations, parameter priors, levers, valid ranges |
| [`ScenarioSimulator`](#scenariosimulator) | fit a linear temporal model to a panel of history and forecast scenarios |
| [`ScenarioResult`](#scenarioresult) | read trajectories, intervals and paired contrasts |
| [`backtest`, `rolling_backtest`](#backtest-and-rolling_backtest) | score a declared model against what happened |
| [`rolling_origin`](#rolling_origin) | refit a fitted simulator at several past origins and score its forecasts |
| [`MechanismPrior`, `SupportReport`, `OutOfSupport`](#valid-ranges-mechanismprior-supportreport-outofsupport) | declare where a mechanism is trusted, and see where a run left it |
| [`StructuralRule`, `StructuralIntervention`](#structural-rules) | change the graph when a condition fires |
| [`DRPolicyLearner`](#drpolicylearner) | give each unit the arm with the largest estimated gain, under a budget and per-arm limits |
| [`PolicyTree`](#policytree) | learn a short, readable rule (depth 1 or 2) |
| [`evaluate_policies`](#evaluate_policies) | value any policies on held-out data, with intervals |
| [`solve_assignment`](#solve_assignment) | the optimiser behind the policy learners, for your own gain matrix |

Scenarios are written with `cf.Scenario` and `cf.Ramp` (from `core`):

```python
import numpy as np

import causal_finder as cf
from causal_finder import futures

push = cf.Scenario("Retention push").at(3, outreach=cf.Ramp(0.4, over=3)).at(12, outreach=None)
```

- A value holds from its step until the variable gets another one.
- `cf.Ramp(to, over)` moves linearly from the previous value to `to` over `over` steps.
- `None` releases the variable (a lever goes back to its default, a node to its equation).
- Setting a node (not a lever) is a `do` on it from that step.
- `a | b` merges plans; `a.without("outreach")` drops a variable.

Longer guides: [docs/futures.md](../../docs/futures.md) and
[docs/policy.md](../../docs/policy.md). All the examples below run as written
(CI runs them), in order.

---

## Scenarios

### TemporalSCM

A model you declare: parameters with priors, levers (policy variables), states
that depend on their own past, and the ranges where each mechanism is trusted.
Ported from PyCausalSim's futures engine (Apache 2.0, see NOTICE).

```python
import causal_finder as cf
from causal_finder import futures

m = futures.TemporalSCM(horizon=range(24), draws=500, random_state=3)
print(m.parameter("decay", "uniform", low=0.7, high=0.9))          # prior on a parameter
print(m.parameter("lift", "normal", loc=0.5, scale=0.1))
print(m.lever("outreach", default=0.0))                              # a policy variable
print(m.state(
    "engaged",
    lambda c: c.p.decay * c.lag("engaged") + c.p.lift * c["outreach"] + 0.1 * c.normal(),
    parents=["engaged:lag(1)", "outreach"],
    init=lambda p: 1.0,
))
print(m.mechanism("engaged ~ outreach", valid_range=(0, 0.3), outside="flag"))

base = m.run()
pushed = m.run(cf.Scenario("push").at(3, outreach=cf.Ramp(0.4, over=3)))
print(pushed.contrast(base).mean("engaged"))    # effect per month, paired draw by draw
print(pushed.diagnostics["support"])            # warns: outreach went past 0.3, outside the declared range
```

Building blocks:

- `parameter(name, dist, **kw)`: `"normal"`, `"lognormal"`, `"uniform"`,
  `"fixed"` or `"choice"`; read in equations as `c.p.name`.
- `lever(name, default)`: read as `c["name"]` or `c.lever("name")`.
- `state(name, fn, parents, init)`: depends on its own lag; `add_equation`
  for a variable without one; `exogenous(name, fn)` for an outside driver.
- `empirical_path(name, paths)`: resample whole past episodes so the
  correlation across steps is kept.
- `Context` (the `c` passed to equations): `c["x"]` current value,
  `c.lag("x", k)`, `c.p`, `c.lever`, and `c.normal()` / `c.uniform()`, whose
  noise is fixed per node, step and draw (common random numbers).

- **Assumes:** your equations and priors. Nothing is learned from data.
- **Fails when:** a scenario pushes a lever outside where its mechanism was
  observed; declare `valid_range` so the run flags, clips or errors.

### ScenarioSimulator

Fits one linear mechanism per variable on its parents in a `TimeGraph` (with
lags), from a panel with `unit` and `time` roles, then forecasts every unit
from the end of its own history.

```python
import causal_finder as cf
from causal_finder import futures
from causal_finder.simulate.mechanisms import Gaussian, Linear

world = cf.simulate.TemporalSCM({                 # a known world, to compare with
    "x": Linear({"x[t-1]": 0.6}, intercept=0.5),
    "y": Linear({"x": 1.0, "y[t-1]": 0.5, "x[t-1]": -0.3}, noise=Gaussian(0.7)),
})
panel = world.simulate(100, 38, random_state=0)
history = cf.CausalData(panel.frame[panel.frame.time < 30], unit="unit", time="time")

sim = futures.ScenarioSimulator(world.graph, horizon=8, draws=200, random_state=0).fit(history)
ramp = cf.Scenario("ramp").at(32, x=cf.Ramp(3.0, over=3))
res = sim.estimate(ramp)                  # the scenario
print(res.contrast(sim.estimate()).mean("y"))    # average effect of the ramp per step
print(panel.trajectory(ramp, "y")[30:])          # simulation only: the true counterfactual trajectories
```

- **Options:** `graph` (a `TimeGraph`, for example from
  `cf.discovery.VARLiNGAM`), `horizon`, `draws`, `noise` (`"bootstrap"`
  residuals), `parameter_uncertainty`.
- **Assumes:** the time graph is right with no hidden common causes;
  mechanisms are linear, the same for every unit and stable over time; noise
  is independent over time and units.
- **Fails when:** a scenario sets a variable outside the range it took in
  history (flagged by the `support` check), or the relations are non-linear or
  drift over time. Check with [`rolling_origin`](#rolling_origin).

### ScenarioResult

What `TemporalSCM.run` and `ScenarioSimulator.estimate` return.

```python
print(res.mean("y"))                   # mean trajectory (per step)
print(res.interval("y", 0.9))          # interval of the mean trajectory
print(res.unit_interval("y", 0.9))     # each unit's own forecast interval (fitted simulator)
print(res.at("y", 33))                 # all draws at one step
print(res.window("y", 32, 37))         # average over a window, per draw
print(res.to_frame().head())           # tidy table: variable, step, mean, lower, upper
print(res.summary(variables=["y"]))
```

`contrast(other)` subtracts another result draw by draw. Both must come from
the same model so they share their draws (a `common_random_numbers` warning
says otherwise).

### backtest and rolling_backtest

For declared models: score the forecast against observed anchors
`{node: {step: value}}`.

```python
from causal_finder import futures

bt = futures.backtest(m, {"engaged": {6: 0.9, 12: 0.7}})
print(bt.summary())
print(futures.rolling_backtest([("2025", m, {"engaged": {6: 0.9}}), ("2026", m, {"engaged": {12: 0.7}})]).scores)
```

Steps outside the horizon are counted as `skipped`, not dropped silently. For
`rolling_backtest`, building each model with only what was known at its
origin is up to you.

### rolling_origin

For fitted simulators: at each origin, clone the simulator, refit it on rows
**before** the origin only, forecast `horizon` steps and score every observed
value against its unit's interval.

```python
import causal_finder as cf
from causal_finder import futures

data = cf.CausalData(panel.frame, unit="unit", time="time")
bt = futures.rolling_origin(
    futures.ScenarioSimulator(world.graph, draws=100), data, origins=[25, 30], horizon=4, variables=["y"]
)
print(bt.summary())          # MAE, bias, coverage, and whether coverage is consistent with 90%
print(bt.by_origin())
```

`BacktestResult` has `scores` (one row per observed value), `by_origin()`,
`coverage_p_value()` and `calibration_note()`. The binomial test treats
observations as independent; correlated units make it optimistic.

### Valid ranges: MechanismPrior, SupportReport, OutOfSupport

`m.mechanism("child ~ parent", valid_range=(lo, hi), outside=...)` declares a
`MechanismPrior`. When a run takes the parent outside the range:

- `outside="flag"`: recorded in the result's `SupportReport` and the
  `support` check warns;
- `outside="clip"`: the value used by the mechanism is clipped to the range;
- `outside="error"`: the run raises `OutOfSupport`.

```python
print(pushed.diagnostics["support"].status, pushed.diagnostics["support"].message)
```

### Structural rules

`structural_rule(when, apply)` changes the graph, per draw, in every step
where a condition holds; the change ends when the condition does. `StructuralIntervention` has `remove_edge(u, v)`,
`add_edge(u, v)` and `rewire(u, v, to)`.

```python
import causal_finder as cf
from causal_finder.futures import StructuralIntervention as SI

print(m.structural_rule(when="engaged > 3", apply=SI.remove_edge("outreach", "engaged"), note="saturated"))
print(m.run(cf.Scenario("big push").at(3, outreach=2.0)).fired)   # share of draws where each rule fired, per step
```

---

## Policies

A policy gives each unit one arm. In banking this is **next best offer**
(NBO) or **next best action** (NBA): for each customer, pick the offer that
does the most good compared with no offer, or no offer at all. The example
uses the synthetic `nba_nbo` world: customers, three product offers
(`credit_card`, `personal_loan`, `savings_plus`) or `none`, and `margin`,
the value of any product taken up minus the offer's cost (see
[simulate/README.md](../simulate/README.md#nba_nbo)). The query is `cf.Policy`:

```python
import causal_finder as cf

nba = cf.simulate.worlds.nba_nbo(n=8_000, random_state=1)    # four arms; "none" is the control
data = nba.data.with_roles(outcome="margin")                  # value net of the offer's cost
train, test = data.split(0.5, random_state=0)

query = cf.Policy(
    "offer", "margin",
    cost={"credit_card": 15.0, "personal_loan": 25.0, "savings_plus": 5.0},
    budget_per_unit=6.0,                   # spend at most 6 per customer on average
    max_share={"personal_loan": 0.10},     # at most 10% of customers get a loan offer
)
```

Constraints are per unit (`budget_per_unit`, `max_share`), so a learned rule
carries over to a population of any size.

### DRPolicyLearner

Estimates each arm's gain with a CATE learner (default
`DRLearner(final_model="boosting")`), then solves the constrained assignment.

```python
from causal_finder import futures

pol = futures.DRPolicyLearner(random_state=0).fit(train).estimate(query)
print(pol.estimate)                                  # share of customers given each arm
print(pol.assign(test.frame.iloc[:500]))             # arms for new customers, by the learned rule
print(pol.assign(test.frame.iloc[:500], exact=True)) # meet the budget and limits exactly on this list
```

- **Options:** `cate_estimator` (any learner from `cf.estimation`).
- **Assumes:** what the CATE learner assumes (no unmeasured confounding,
  overlap).
- **Fails when:** confounding is hidden: the learned policy and its estimated
  value are both biased (in the benchmark, value +11 too high and coverage 0).

### PolicyTree

A depth-1 or depth-2 tree on cross-fitted doubly robust scores (Athey and
Wager, 2021): a rule you can read and explain.

```python
import causal_finder as cf
from causal_finder import futures

tree = futures.PolicyTree(depth=1, random_state=0).fit(train).estimate(
    cf.Policy("offer", "margin", budget_per_unit=6.0,
              cost={"credit_card": 15.0, "personal_loan": 25.0, "savings_plus": 5.0})
)
print(tree.summary())                         # the splits, e.g. "if age <= 29.6: credit_card, else none"
print(tree.rule(test.frame.iloc[:5]))                # a PolicyRule is a function of the covariates
```

- **Options:** `depth` (1 or 2), `split_features`, `n_bins`, `min_leaf`,
  nuisance models.
- **Fails when:** the best rule needs many splits; a short tree leaves value
  on the table. `max_share` is not supported.

`PolicyResult` (both learners) has `estimate` (shares), `rule` (a
`PolicyRule`: call it on a frame), `mean_cost`, `assign(data, exact)` and
`summary()`.

### evaluate_policies

Doubly robust (AIPW) value of each policy on **held-out** data, with intervals
and paired differences. A policy is a learned result, an arm name (everyone
gets it), or a function of the covariates.

```python
from causal_finder import futures

ev = futures.evaluate_policies(
    test,
    {"learned": pol, "tree": tree, "loan for all": "personal_loan"},
    cost=query.cost,
    random_state=0,
)
print(ev.estimate)                                # value, se, shares and mean cost per policy (and "observed")
                                           # compare values at similar mean cost: "loan for all" spends 25 per customer
print(ev.interval("learned", 0.9))
print(ev.difference("learned", "observed"))       # paired difference with an interval
```

It returns a `PolicyEvaluation`: `estimate` (the table), `scores` (per-row
doubly robust scores), `value(policy)`, `interval(policy, level)`,
`difference(policy, baseline, level)` and `summary()`.

- **Fails when:** `data` overlaps the rows a policy was learned on (raises
  `LeakageError` unless `allow_in_sample=True`), or there is hidden
  confounding.

### solve_assignment

Gives each unit one arm to maximise the mean gain, within an average budget
and per-arm shares (a linear program solved by prices). The policy learners
call it; use it directly with your own gain matrix.

```python
import numpy as np
from causal_finder import futures

rng = np.random.default_rng(0)
gains = np.column_stack([np.zeros(1_000), rng.normal(1.0, 1.0, (1_000, 2))])   # arm 0 is the control
a = futures.solve_assignment(gains, cost=[0.0, 2.0, 1.0], budget_per_unit=0.5, max_share=[np.inf, 0.1, np.inf])
print(a.arms[:10], a.shares, a.mean_cost)         # an Assignment: arm per unit, shares, cost
```

The control arm must cost nothing and have no share limit (`np.inf`), so the
constraints can always be met.
