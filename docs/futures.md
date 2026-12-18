# Futures: scenarios over time in causal-finder

A scenario asks what a set of variables would do over the next months if we
acted: "ramp outreach to 40% from month 3", "hold the fee at zero for a
year". causal-finder answers with trajectories per Monte Carlo draw, so every
answer has an interval, and two scenarios are always compared on the same
draws (design.md, Section 4.5 and Phase 5).

There are two ways to get a model:

| | `futures.TemporalSCM` (declared) | `futures.ScenarioSimulator` (fitted) |
|---|---|---|
| Model | equations you write, parameters with priors, levers | linear mechanisms on lagged parents, fitted to a panel of history |
| Uncertainty | parameter priors and noise you declare | coefficient sampling distribution and resampled residuals |
| Units | one aggregate system per draw | every unit in the history, forecast from its own last values |
| Extrapolation | declared per edge (valid range, flag/clip/error) | intervened values outside the history's range are flagged |
| Backtest | `backtest(model, anchors)` | `rolling_origin(simulator, data, origins)`, refits on pre-origin rows |

The declared engine is ported from PyCausalSim's futures engine (Apache 2.0;
see NOTICE), adapted to causal-finder's `Scenario` query and results.

## Scenarios

`cf.Scenario(name)` holds a plan `{step: {variable: value}}`:

```python
import causal_finder as cf

push = cf.Scenario("Retention push").at(3, outreach=cf.Ramp(0.4, over=3)).at(12, outreach=None)
```

- A value holds from its step until the variable gets another value.
- `cf.Ramp(to, over)` moves the variable linearly from where it was the step
  before to `to` over `over` steps.
- `None` releases the variable: a lever goes back to its default, a node goes
  back to its own equation.
- Setting a node (not a lever) is a `do` on it: its equation is replaced from
  that step on.
- Steps are labels of the horizon (months, years, `YYYYMM`): a label before
  the horizon acts at its first step, a label between steps at the next one.
- `a | b` merges plans (b wins where both set a variable at a step), and
  `a.without("outreach")` drops one variable.

The same `Scenario` drives the exact simulator in `cf.simulate.TemporalSCM`,
which is what the known-truth tests use.

## Common random numbers

Every run of a model uses the same parameter draws and the same noise
(declared equations take theirs from `c.normal()` and `c.uniform()`, which are
fixed per node, step and draw). So `push.contrast(base)` is the effect of the
scenario for each draw, with no Monte Carlo noise in it, and two identical
scenarios differ by exactly zero. Contrasting results that do not share their
draws raises a `common_random_numbers` warning.

## Declared models

```python
import causal_finder as cf

m = cf.futures.TemporalSCM(horizon=range(24), draws=2000, random_state=3)
print(m.parameter("decay", "uniform", low=0.7, high=0.9))       # prior on a parameter
print(m.parameter("lift", "normal", loc=0.5, scale=0.1))
print(m.lever("outreach", default=0.0))                           # a policy variable
print(m.state("engaged", lambda c: c.p.decay * c.lag("engaged") + c.p.lift * c["outreach"] + 0.1 * c.normal(),
        parents=["engaged:lag(1)", "outreach"], init=lambda p: 1.0))
print(m.mechanism("engaged ~ outreach", valid_range=(0, 0.3), outside="flag"))

base = m.run()
push = m.run(cf.Scenario("push").at(3, outreach=cf.Ramp(0.4, over=3)))
print(push.contrast(base).mean("engaged"))   # effect per month, paired draw by draw
print(push.ci(0.9))                          # 90% interval per month and variable
print(push.diagnostics["support"])           # warns: outreach went past 0.3, where the mechanism is assumed
```

Parameters can be `normal`, `lognormal`, `uniform`, `fixed` or `choice`.
`empirical_path(name, paths)` resamples whole past episodes (a past winter,
a past year) so that the correlation across steps is kept. A structural rule
changes the graph when a condition fires, per draw:

```python
from causal_finder.futures import StructuralIntervention as SI
print(m.structural_rule(when="engaged > 3", apply=SI.remove_edge("outreach", "engaged"), note="saturated"))
```

## Fitted models

`ScenarioSimulator(graph, horizon, draws)` fits one linear mechanism per
variable on its parents in a `TimeGraph` (with lags), from a panel with
`unit` and `time` roles, then forecasts every unit from the end of its
history:

```python
import causal_finder as cf
from causal_finder.simulate.mechanisms import Gaussian, Linear

world = cf.simulate.TemporalSCM({
    "x": Linear({"x[t-1]": 0.6}, intercept=0.5),
    "y": Linear({"x": 1.0, "y[t-1]": 0.5, "x[t-1]": -0.3}, noise=Gaussian(0.7)),
})
ds = world.simulate(200, 38, random_state=0)
history = cf.CausalData(ds.frame[ds.frame.time < 30], unit="unit", time="time")

sim = cf.futures.ScenarioSimulator(world.graph, horizon=8, draws=400, random_state=0).fit(history)
ramp = cf.Scenario("ramp").at(32, x=cf.Ramp(3.0, over=3))
res = sim.estimate(ramp)
print(res.unit_interval("y", 0.9))                   # each unit's 90% forecast interval, steps x units
print(res.contrast(sim.estimate()).mean("y"))        # average effect of the ramp per step
print(ds.trajectory(ramp, "y")[30:])                 # the true counterfactual trajectories
```

Each draw uses coefficients drawn from their sampling distribution and noise
resampled from the residuals, so intervals include both parameter and noise
uncertainty. Assumptions (listed on each result): the time graph is right with
no hidden common causes; mechanisms are linear, the same for every unit and
stable over time; noise is independent over time and units. Setting a
variable outside the range it took in history is flagged (`support`).

**Coverage against the truth** (tests/test_futures_simulator.py): in the
world above, with a ramp intervention two steps after the origin, 90%
intervals covered each unit's true counterfactual trajectory 89.3% of the
time, and the mean trajectory 90.3%, over 150 simulated worlds of 200 units.

## Backtests

```python
import causal_finder as cf

data = cf.CausalData(ds.frame, unit="unit", time="time")
bt = cf.futures.rolling_origin(cf.futures.ScenarioSimulator(world.graph, draws=300), data,
                               origins=[25, 30, 34], horizon=5)
print(bt.summary())      # MAE, bias, coverage and whether it is consistent with 90% (binomial test)
print(bt.by_origin())
```

At each origin the simulator is cloned and refitted on the rows **before**
the origin only; later rows are removed from the data before fitting. The
tests poison every later row with NaN and check that the forecasts do not
change. Scores are kept per unit, step and variable (`bt.scores`). A wrong
graph (dropping the effect of `x` on `y`) shows up as a larger error.

For a declared model, `backtest(model, {"node": {step: observed}})` scores
anchors, and `rolling_backtest` pools models built at several origins (the
caller builds each one with only what was known then). Steps outside the
horizon are counted as skipped, not dropped silently.

The binomial test treats observations as independent. Observations on one
path, or units hit by a common shock, are correlated, so read the test as a
guide.
