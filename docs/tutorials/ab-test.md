# 3. Which variant should go live?

An A/B test puts customers at random into a control group and one or more
variants. In this tutorial two offers are tested against a control. You decide
which one goes live, and then learn how to look at a running test every day
without fooling yourself.

## 1. Look at the data

```python
import causal_finder as cf

ds = cf.simulate.worlds.ab_test(
    n=60_000,
    shares={"control": 0.5, "offer_a": 0.25, "offer_b": 0.25},
    lifts={
        "offer_a": {"converted": 0.2},
        "offer_b": {"converted": 0.2, "complained": 1.0},
    },
    random_state=0,
)
print(
    ds.data.frame.groupby("variant")[
        ["converted", "complained", "fees", "transactions"]
    ]
    .mean()
    .round(3)
)
```

Both offers raise conversion. `offer_b` also doubles complaints.

## 2. Say what counts, before you look

- The **primary metric** is what a variant should improve.
- A **guardrail** is what it must not harm. You state the largest harm you would accept.
- **Secondary metrics** are for understanding. They never decide.

```python
from causal_finder.experiments import ABTest, Metric, Ratio

test = ABTest(
    group="variant",
    control="control",
    primary=[Metric("converted")],
    # at most 0.5 points more complaints
    guardrails=[Metric("complained", better="lower", margin=0.005)],
    # total fees / total transactions
    secondary=[Ratio("fees", "transactions")],
    planned_shares=ds.planned_shares,
    adjust="lin",
)
res = test.fit(ds.data).estimate()
```

## 3. Read the verdict

```python
print(res.verdict())
```

`offer_a` can go live. `offer_b` cannot: it converts just as well, but breaks the
complaints guardrail.

<!-- check: res.verdict()["verdict"].tolist() == ["go", "no go"] -->

## 4. Look behind it

```python
print(res.table()[["role", "estimate", "ci_low", "ci_high", "finding"]].round(4))
```

<!-- figure: intervals([(f"{metric}, {variant}", *res.table().loc[(metric, variant), ["estimate", "ci_low", "ci_high"]], ds.truth.table.loc[(metric, variant), "estimate"]) for metric in ("converted", "complained") for variant in ("offer_a", "offer_b")], "Difference from the control group") -->

The more metrics and variants you test, the more likely one looks good by chance.
`finding` allows for that; the interval of a single row does not.

## 5. Looking every day

It is tempting to check a running test each morning and stop when it looks good.
With 28 looks, a variant that does nothing then "wins" or "loses" in 27% of
tests, not 5%. `monitor` lets you look every day and keeps the promise.

```python
import causal_finder as cf
from causal_finder.experiments import ABTest, Metric

# customers enter over 8 weeks; the offer raises conversion from 10% to 11.5%
ds = cf.simulate.worlds.ab_test(
    n=40_000,
    entry_days=56,
    start="2027-01-04",
    lifts={"offer": {"converted": 0.15}},
    random_state=0,
)
running = ABTest(
    group="variant",
    control="control",
    primary=[Metric("converted")],
    guardrails=[Metric("complained", better="lower", margin=0.01)],
    planned_shares=ds.planned_shares,
)
watch = running.monitor(
    ds.data,
    entered="entered",  # the day each customer joined the test
    outcome_days=14,  # "converted within 14 days"
    start="2027-01-04",
    end="2027-02-28",  # fixed before the test
    as_of="2027-02-20",  # today
)
print(watch.decision())
```

The offer could be declared a winner on the date under `look`. That is the 15<!-- = watch.path().index.get_level_values("look").unique().get_loc(watch.decision()["look"].iloc[0]) + 1 -->th daily look, about four
weeks before the planned end. The chart shows why it was safe to stop only then: the interval that allows for daily
looks is wide at first, and narrows as customers come in.

<!-- check: str(watch.decision()["look"].iloc[0])[:10] == "2027-02-01" -->

<!-- figure: (lambda p: lines(p["look_number"], {"estimate": 100 * p["estimate"]}, "Effect on conversion, as seen at each daily look", "Percentage points, by look (one per day). Shaded: the interval that allows for looking every day. The first few looks are not shown, because their interval has no limit yet.", band=(100 * p["ci_low"], 100 * p["ci_high"])))(watch.path().xs("converted", level="metric").assign(look_number=lambda t: range(1, len(t) + 1)).query("ci_low > -1 and ci_high < 1")) -->

The estimate of a test that stopped early is usually somewhat too large, because tests
stop when chance helps. For a business case, use the end of the interval that is closer to
zero.

## What to remember

1. Name one primary metric and your guardrails before the test.
2. Read the verdict first, and the table to understand it.
3. If you want to look before the end, use `monitor`.

**Go deeper:** [Experiments guide](../experiments.md#ab-tests-with-several-variants-and-metrics) ·
[all options of `ABTest`](../components/experiments.md#abtest-one-control-any-variants-several-metrics) ·
[planning an A/B test](../components/experiments.md#planning-an-ab-test-several-variants-guardrails-and-ratios)
