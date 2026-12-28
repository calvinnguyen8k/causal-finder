# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Running tests with known effects, looked at every day (docs/design.md, 10.14.8).

Every world is a simulated test from ``cf.simulate.worlds.ab_test`` whose
customers enter over time, analysed by ``ABTest.monitor`` on every day. An
outcome is final a week after a customer entered.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from ab_tests.simulation import false_finding, harmful, truly_improves
from sklearn.linear_model import LinearRegression

import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, MonitorResult, Ratio

START, WAIT = pd.Timestamp("2027-01-04"), 7
CONVERTED, TRANSACTIONS, PER_TRANSACTION = Metric("converted"), Metric("transactions"), Ratio("fees", "transactions")
THREE = (CONVERTED, TRANSACTIONS, PER_TRANSACTION)
#: At this level each of three primary metrics gets the budget that a single one has at 95%.
EACH_OF_THREE = 0.85


@dataclass(frozen=True)
class World:
    """A simulated test: its data, its ``ABTest``, and how it is looked at."""

    name: str
    group: str  # "false", "decision" or "no mark"
    days: int = 28
    end: bool = True
    sim: Mapping = field(default_factory=dict)
    test: Mapping = field(default_factory=dict)

    def data(self, seed: int) -> cf.simulate.worlds.ABDataset:
        settings = {"n": 4_000, "entry_days": self.days, "start": str(START.date()), **self.sim}
        return cf.simulate.worlds.ab_test(random_state=seed, **settings)

    def watch(self, data: cf.CausalData, planned: Mapping) -> MonitorResult:
        last = START + pd.Timedelta(days=self.days - 1)
        test = ABTest(
            "variant",
            "control",
            planned_shares=planned,
            adjust_learner=LinearRegression(),
            random_state=0,
            **self.test,
        )
        end = last if self.end else None
        return test.monitor(data, "entered", WAIT, start=START, end=end, as_of=last + pd.Timedelta(days=WAIT))

    def drift_until(self, look: pd.Timestamp, metric: Metric | Ratio) -> float:
        """The average effect on the customers who are final at a look, relative to that on everyone in the test.

        A variant adds a percentage to rates and counts, which themselves change with ``drift``.
        """
        drift = self.sim.get("drift", 0.0)
        if not drift or isinstance(metric, Ratio):
            return 1.0
        days = min((look - START).days - WAIT, self.days - 1)
        return 1 + drift * (days / 2 / (self.days - 1) - 0.5)


def worlds() -> list[World]:
    three = {"primary": THREE, "level": EACH_OF_THREE}
    by_branch = {"cluster": "branch"}
    drift = {"drift": 1.0}  # the rates and counts triple from the first to the last day
    safe = Metric("complained", better="lower", margin=0.01)
    worth = Metric("converted", smallest_effect=0.02)
    exact = {"lifts": {"offer": {"converted": 0.2, "complained": 0.5}}}  # +2 points and +1 point
    return [
        World("28 looks", "false", test=three),
        World("28 looks, drift, Lin adjustment", "false", sim=drift, test=three | {"adjust": "lin"}),
        World("28 looks, CUPAC adjustment", "false", test=three | {"adjust": "cupac"}),
        World("28 looks, no end, drift, CUPAC adjustment", "false", 28, False, drift, three | {"adjust": "cupac"}),
        World("56 looks, drift", "false", 56, sim=drift, test=three),
        World("56 looks, no end, Lin adjustment", "false", 56, False, test=three | {"adjust": "lin"}),
        World("28 looks, no end, 500 customers per group", "false", 28, False, {"n": 1_000}, three),
        World(
            "28 looks, drift, 100 branches per group", "false", sim=drift | {"n_branches": 200}, test=three | by_branch
        ),
        World("28 looks, drift, a rate of 1%", "false", sim=drift | {"base_rate": 0.01}, test={"primary": [CONVERTED]}),
        World(
            "28 looks, drift, 2 variants, 2 primary metrics",
            "false",
            sim=drift | {"n": 6_000, "shares": {"control": 1 / 3, "a": 1 / 3, "b": 1 / 3}},
            test={"primary": [CONVERTED, PER_TRANSACTION]},
        ),
        World(
            "complaints rise by exactly the margin, conversion by exactly the smallest effect",
            "decision",
            sim=exact,
            test={"primary": [worth], "guardrails": [safe]},
        ),
        World(
            "the same, no end",
            "decision",
            end=False,
            sim=exact,
            test={"primary": [worth], "guardrails": [safe]},
        ),
        World(
            "fees fall by exactly the relative margin, conversion rises, drift, Lin adjustment",
            "decision",
            sim=drift | {"lifts": {"offer": {"converted": 0.3, "fee": -0.1}}},
            test={"primary": [CONVERTED], "guardrails": [Metric("fees", relative_margin=0.1)], "adjust": "lin"},
        ),
        World(
            "fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect",
            "decision",
            sim={"lifts": {"offer": {"transactions": 0.1, "fee": -0.05}}},
            test={
                "primary": [Metric("transactions", smallest_effect=0.2)],
                "guardrails": [Ratio("fees", "transactions", relative_margin=0.05)],
            },
        ),
        World(
            "a variant that does nothing, with a guardrail",
            "decision",
            sim={"n": 8_000},
            test={"primary": [worth], "guardrails": [safe]},
        ),
        World("the split changes from 5% to 50%, drift", "no mark", sim=drift, test={"primary": [CONVERTED]}),
        World("outcomes that are not final", "no mark", test={"primary": [Metric("converted")]}),
    ]


CHANGING, UNFINISHED = worlds()[-2:]


# ---------------------------------------------------------------------------------------------- scoring
def first(hit: np.ndarray) -> int:
    """The first look with a hit, or the last one."""
    return int(hit.argmax()) if hit.any() else len(hit) - 1


def score(world: World, watch: MonitorResult, truth: pd.DataFrame, tally: Counter) -> None:
    """Add one test: what was found at any look, against the truth."""
    guardrails = world.test.get("guardrails", ())
    path, decision = watch.path(), watch.decision()
    primary = path[path["role"] == "primary"]
    any_false = False
    for (metric, variant), own in primary.groupby(level=["metric", "variant"], sort=False):
        m = next(m for m in world.test["primary"] if m.name == metric)
        true = truth.loc[(metric, variant), "estimate"]
        false = [false_finding(m, f, true) for f in own["finding"]]
        any_false |= any(false)
        tally["false", metric, variant] += any(false)
        if true == 0:
            tally["ordinary test", metric, variant] += (own["p_value"] < 0.05).any()
        if world.group == "false":  # a test of this metric alone stops at its own first finding
            stop = own.iloc[first((own["finding"] != "unclear").to_numpy())]
        else:
            stop = own.loc[(decision.loc[variant, "look"], metric, variant)]
        so_far = true * world.drift_until(stop.name[0], m)
        tally["covers", metric, variant] += stop["ci_low"] <= so_far <= stop["ci_high"]
        if m.smallest_effect is not None and true >= m.smallest_effect - 1e-9:
            tally["given up", metric, variant] += own["too_small"].any()
    tally["any false",] += any_false
    if world.group == "false":
        return
    for variant, d in decision.iterrows():
        rails = [(g, harmful(g, truth.loc[g.name, variant])) for g in guardrails]
        for g, harm in rails:
            if harm:
                finding = watch.guardrails.xs((g.name, variant), level=("metric", "variant"))["finding"]
                tally["harm holds", g.name, variant] += (finding == "holds").any()
        improves = any(truly_improves(m, truth.loc[(m.name, variant), "estimate"]) for m in world.test["primary"])
        tally["wrong go", variant] += d["verdict"] == "go" and (not improves or any(harm for _, harm in rails))
        tally["verdict", variant, d["verdict"] or "continue"] += 1


def run_tests(task: tuple[int, World, int, int]) -> tuple[int, Counter]:
    index, world, seed, reps = task
    warnings.simplefilter("ignore")
    tally: Counter = Counter({("tests",): reps})
    for s in range(seed, seed + reps):
        ds = world.data(s)
        if world.name == CHANGING.name:
            changing_split(world, ds, s, tally)
        elif world.name == UNFINISHED.name:
            unfinished(world, ds, s, tally)
        else:
            score(world, world.watch(ds.data, ds.planned_shares), ds.truth.table, tally)
    return index, tally


# ---------------------------------------------------------------------------------------------- two mistakes
def changing_split(world: World, ds: cf.simulate.worlds.ABDataset, seed: int, tally: Counter) -> None:
    """5% of the customers get the useless variant in the first half and 50% in the second, as planned overall."""
    frame = ds.data.frame
    late = (frame["entered"] - START).dt.days >= world.days / 2
    offer = np.random.default_rng([seed, 1]).random(len(frame)) < np.where(late, 0.5, 0.05)
    data = cf.CausalData(frame.assign(variant=np.where(offer, "offer", "control")))
    watch = world.watch(data, {"control": 0.725, "offer": 0.275})
    tally["false",] += watch.path()["finding"].iloc[-1] != "unclear"
    tally["one look at the end",] += watch.path()["p_value"].iloc[-1] < 0.05
    tally["do not use",] += watch.decision()["verdict"].iloc[0] == "do not use"


def unfinished(world: World, ds: cf.simulate.worlds.ABDataset, seed: int, tally: Counter) -> None:
    """Eight looks at whoever has entered, although a customer converts up to 14 days after entering.

    Each look uses the data of its day, so past looks are analysed with the newer data, as in practice.
    """
    frame = ds.data.frame
    done = frame["entered"] + pd.to_timedelta(np.random.default_rng([seed, 1]).integers(0, 15, len(frame)), unit="D")
    last = START + pd.Timedelta(days=world.days - 1)
    looks = pd.date_range(end=last, periods=8, freq="3D")
    test = ABTest("variant", "control", planned_shares=ds.planned_shares, **world.test)
    found = False
    for day in looks:
        so_far = frame[frame["entered"] <= day]
        so_far = so_far.assign(converted=(so_far["converted"] == 1) & (done[so_far.index] <= day))
        watch = test.monitor(cf.CausalData(so_far), "entered", 0, START, last, day, looks)
        found |= len(watch.path()) and watch.path()["finding"].iloc[-1] != "unclear"
    tally["false",] += found
