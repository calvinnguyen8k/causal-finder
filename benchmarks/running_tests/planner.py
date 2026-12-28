# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Does ``power(plan, looks=)`` keep its promise? (docs/design.md, 10.14.8, mark 6)

Each plan runs twice: with a variant that has the planned effect, and with one
that does nothing. Without ``smallest_effect`` a test stops at the first
finding on its metric; with it, also when the effect is shown to be too small.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

import causal_finder as cf
from causal_finder.experiments import ABTest, CampaignPlan, Metric, Ratio, power
from running_tests.simulation import START, first

DAYS = 28
HISTORY, HISTORY_SEED = 2_000_000, 9_999  # so many that chance in the plan itself does not count


@dataclass(frozen=True)
class Plan:
    name: str
    metric: Metric | Ratio
    what: str  # what the variant changes, as in ``lifts``
    lift: float
    looks: int
    control: float = 0.5
    sim: Mapping = field(default_factory=dict)

    def plan(self) -> CampaignPlan:
        """The true baseline and the spread of earlier customers, sized for 80% power with a single look."""
        world = cf.simulate.worlds.ab_test(n=HISTORY, random_state=HISTORY_SEED, **self.sim)
        history, m = world.data, self.metric
        if isinstance(m, Ratio):
            settings = {"history": history, "ratio": m.columns}
        else:
            settings = {"history": cf.CausalData(history.frame, outcome=m.column)}
        plan = CampaignPlan.from_history(
            arms={"offer": 10_000},
            holdout_share=self.control,
            baseline=world.truth.table.loc[(m.name, "offer"), "control_value"],
            lift=self.lift,
            r2=0.0,
            **settings,
        )
        return dataclasses.replace(plan, arms={"offer": round(power(plan).table()["n_required"].iloc[0])})


def plans() -> list[Plan]:
    return [
        Plan("conversion, 10% to 12%", Metric("converted"), "converted", 0.2, 28),
        Plan(
            "complaints, 8% to 6%, control group of 20%",
            Metric("complained", better="lower"),
            "complained",
            -0.25,
            14,
            0.2,
            {"complaint_rate": 0.08},
        ),
        Plan("transactions, +5%", Metric("transactions"), "transactions", 0.05, 28),
        Plan("fees per transaction, +4%", Ratio("fees", "transactions"), "fee", 0.04, 7),
    ]


@dataclass(frozen=True)
class Case:
    """One plan with a variant that works as planned, or does nothing."""

    plan: Plan
    size: int
    works: bool
    worth: float  # the planned effect as an absolute difference


def cases() -> list[tuple[Case, dict]]:
    """Every case with what ``power`` promises for it."""
    out = []
    for p in plans():
        plan = p.plan()
        row = power(plan, looks=p.looks).table().iloc[0]
        size, worth = round(plan.total), abs(row["effect"])
        for works in (True, False):
            promised = (
                {
                    "power, one look": row["power"],
                    "power": row["power_looks"],
                    "length": row["length_if_effect"],
                }
                if works
                else {"length": row["length_if_none"], "length, too small declared": row["length_if_none_declared"]}
            )
            out.append((Case(p, size, works, worth), promised))
    return out


def run_tests(task: tuple[int, Case, int, int]) -> tuple[int, Counter]:
    index, case, seed, reps = task
    warnings.simplefilter("ignore")
    p = case.plan
    last = START + pd.Timedelta(days=DAYS - 1)
    looks = pd.date_range(end=last, periods=p.looks, freq=f"{DAYS // p.looks}D")
    metric = p.metric if case.works else dataclasses.replace(p.metric, smallest_effect=case.worth)
    shares = {"control": p.control, "offer": 1 - p.control}
    test = ABTest("variant", "control", [metric], planned_shares=shares)
    tally: Counter = Counter({("tests",): reps})
    for s in range(seed, seed + reps):
        ds = cf.simulate.worlds.ab_test(
            n=case.size,
            shares=shares,
            lifts={"offer": {p.what: p.lift}} if case.works else None,
            entry_days=DAYS,
            start=str(START.date()),
            random_state=s,
            **p.sim,
        )
        watch = test.monitor(ds.data, "entered", 0, START, last, last, looks)
        path = watch.path()
        path = path[path["role"] == "primary"]
        found = (path["finding"] != "unclear").to_numpy()
        stop = first(found)
        row, true = path.iloc[stop], ds.truth[metric.name, "offer"]
        tally["covers",] += row["ci_low"] <= true <= row["ci_high"]
        lengths = {"length": stop}
        if case.works:
            improved = row["finding"] == "improved"
            tally["power",] += improved
            sign = 1 if metric.better == "higher" else -1
            end = path.iloc[-1]
            single = bool(end["p_value"] < 0.05 and sign * end["estimate"] > 0)
            tally["power, one look",] += single
            for name, hit, r in (
                ("winner", improved, row),
                ("winner in the first half", improved and stop + 1 <= p.looks / 2, row),
                ("winner, one look", single, end),
            ):
                tally[name, "tests"] += hit
                tally[name, "estimate / truth"] += r["estimate"] / true if hit else 0.0
        else:
            lengths["length, too small declared"] = first(found | path["too_small"].to_numpy())
        for name, k in lengths.items():
            share = (k + 1) / p.looks
            tally[name,] += share
            tally[name, "squared"] += share**2
    return index, tally
