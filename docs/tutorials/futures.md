# 7. Simulate the future

What would happen over the next year if we contacted customers more often? This tutorial learns
from 36 months of history, plays a plan forward, and checks whether such
forecasts can be trusted.

## 1. A history with several customers

We simulate 300 customers over 48 months. Contact raises engagement a month later, and engagement raises the
balance:

```mermaid
graph LR
  C(["contact"]) -- "a month later" --> E(["engagement"])
  E -- "same month" --> B(["balance"])
  C -- "a month later" --> C
  E -- "a month later" --> E
  B -- "a month later" --> B
```

```python
import causal_finder as cf
from causal_finder.simulate.mechanisms import Gaussian, Linear

world = cf.simulate.TemporalSCM(
    {
        "contact": Linear(
            {"contact[t-1]": 0.6}, intercept=0.4, noise=Gaussian(0.5)
        ),
        "engagement": Linear(
            {"engagement[t-1]": 0.7, "contact[t-1]": 0.5}, noise=Gaussian(0.6)
        ),
        "balance": Linear(
            {"balance[t-1]": 0.8, "engagement": 0.4}, noise=Gaussian(0.7)
        ),
    }
)
ds = world.simulate(300, 48, random_state=0)
# we only see 36 months
history = cf.CausalData(ds.frame[ds.frame["time"] < 36], unit="unit", time="time")
print(history.frame.head())
```

`[t-1]` means "last month". The method gets the arrows, `world.graph`, but not the numbers on them. It has to learn
those.

## 2. Write down the plan

```python
import causal_finder as cf

# from month 37, raise contact to 2 over 3 months
plan = cf.Scenario("more contact").at(37, contact=cf.Ramp(2.0, over=3))
```

## 3. Play it forward

```python
import causal_finder as cf

simulator = cf.futures.ScenarioSimulator(
    world.graph, horizon=12, draws=400, random_state=0
).fit(history)
with_plan = simulator.estimate(plan)
as_usual = simulator.estimate()

effect = with_plan.contrast(as_usual)
low, high = effect.ci(0.9)
print(effect.mean("balance").round(2))
```

The simulator learned how each variable follows from the others. It then played the next 12 months 400 times, each time with slightly
different numbers and new random shocks. Both futures use the *same* shocks, so the difference between them is the effect of
the plan and nothing else.

<!-- figure: lines(range(36, 48), {"simulated": effect.mean("balance"), "truth": (ds.trajectory(plan, "balance") - ds.trajectory(cf.Scenario("as usual"), "balance")).mean(axis=1)[36:]}, "Effect of the plan on the average balance, per month", "Balance, by month. Shaded: 90% interval.", band=(low["balance"], high["balance"])) -->

The effect needs time to build up, because contact works through engagement. The truth of this simulated world
lies inside the interval.

<!-- check: all(l <= t <= h for l, t, h in zip(low["balance"], (ds.trajectory(plan, "balance") - ds.trajectory(cf.Scenario("as usual"), "balance")).mean(axis=1)[36:], high["balance"], strict=True)) -->

## 4. Would it have worked in the past?

You cannot check a forecast before the future arrives. But you can go back to an earlier month, hide
everything after it, forecast, and compare with what happened:

```python
import causal_finder as cf

backtest = cf.futures.rolling_origin(
    cf.futures.ScenarioSimulator(world.graph, draws=200, random_state=0),
    history,
    origins=[20, 25, 30],
    horizon=5,
)
print(backtest.summary())
```

The 90% intervals contained about 89<!-- = 100 * backtest.coverage -->% of what happened. That is close, but the library points out that with this many
observations it is a real, small shortfall.

<!-- check: backtest.coverage < 0.9 and backtest.coverage_p_value() < 0.05 -->

A good backtest says that the model describes the past. It does not prove that the plan will work: for that, the
arrows have to be right, which is your knowledge and not the model's.

## What to remember

1. Compare a plan with "as usual" on the same random shocks.
2. Backtest before you believe a forecast.
3. If the plan goes beyond anything in the history, the result warns (`support`). Take that seriously.

**Go deeper:** [Futures guide](../futures.md), also for models that you
write yourself, without history.
