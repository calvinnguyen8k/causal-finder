# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Simulated A/B tests with known effects, analysed by ``ABTest`` and scored against the truth (design.md, 10.13.8).

A world is a setting of ``simulate.worlds.ab_test`` with the metrics to read
and how to adjust. Every test is analysed by the library itself, and by the
habits it replaces, on the same data. What is true of each metric, guardrail
and verdict follows from the world's exact truth, not from the world's name.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio

FEE = Ratio("fees", "transactions")
CONVERTED, TRANSACTIONS, FEES = Metric("converted"), Metric("transactions"), Metric("fees")
TINY = 1e-12


@dataclass(frozen=True)
class World:
    name: str
    group: str  # "coverage", "findings", "guardrails", "verdict" or "no mark"
    per_group: int  # customers in the smallest group
    variants: int = 1
    lifts: Mapping = field(default_factory=dict)  # {variant number: {...}}
    primary: tuple = (CONVERTED,)
    secondary: tuple = ()
    guardrails: tuple = ()
    segments: tuple = ()
    control_size: int = 1  # the control group's size, in multiples of per_group
    adjust: tuple = (None, "lin")  # each test is analysed once per entry
    sim: Mapping = field(default_factory=dict)
    looks: int = 1  # the analysis is repeated as customers arrive, and stops at the first "go"
    drop_inactive: bool = False
    learner: str = "linear"

    @property
    def customers(self) -> int:
        return self.per_group * (self.control_size + self.variants)

    def data(self, seed: int) -> cf.simulate.worlds.ABDataset:
        parts = self.control_size + self.variants
        shares = {"control": self.control_size / parts} | {f"v{k}": 1 / parts for k in range(1, self.variants + 1)}
        lifts = {f"v{k}": v for k, v in self.lifts.items()}
        return cf.simulate.worlds.ab_test(self.customers, shares, lifts, random_state=seed, **self.sim)

    def test(self, adjust: str | None, planned: Mapping) -> ABTest:
        learner = LinearRegression() if self.learner == "linear" else None
        return ABTest(
            "variant",
            "control",
            self.primary,
            self.secondary,
            self.guardrails,
            self.segments,
            planned_shares=planned,
            adjust=adjust,
            adjust_learner=learner,
            cluster="branch" if "n_branches" in self.sim else None,
            random_state=0,
        )


def _all(k: int, lift: Mapping) -> dict:
    return {v: lift for v in range(1, k + 1)}


def worlds() -> list[World]:
    three = (None, "lin", "cupac")
    some = {"converted": 0.1, "complained": 0.1, "transactions": 0.1, "fee": 0.05}
    large = {"converted": 0.4, "complained": 0.4, "transactions": 0.3, "fee": 0.2}
    small = {"converted": 0.02, "transactions": 0.02, "fee": 0.01}
    cover = {
        "primary": (CONVERTED, FEE),
        "secondary": (TRANSACTIONS, FEES, Metric("complained", "lower")),
        "adjust": three,
    }

    def harm(lift: float, **margin) -> tuple:
        return {"complained": lift}, Metric("complained", "lower", **margin)

    at_abs, abs_guard = harm(0.25, margin=0.005)  # complaints from 2% to 2.5%
    at_rel, rel_guard = harm(0.25, relative_margin=0.25)
    better = {"converted": 0.25}
    safe = (Metric("complained", "lower", margin=0.01), Metric("transactions", relative_margin=0.1))
    everything = {"primary": (CONVERTED, TRANSACTIONS, FEE), "secondary": (FEES, Metric("complained", "lower"))}
    return [
        # 1. intervals
        World("no effect", "coverage", 5_000, **cover),
        World("effects of 5% to 10%", "coverage", 5_000, lifts={1: some}, **cover),
        World("effects of 20% to 40%", "coverage", 5_000, lifts={1: large}, **cover),
        World("control group 4 times the variant's", "coverage", 5_000, lifts={1: some}, control_size=4, **cover),
        World("3 variants", "coverage", 5_000, 3, {1: some, 2: small}, **cover),
        World(
            "rates of 1% and 0.5%",
            "coverage",
            20_000,
            lifts={1: some},
            sim={"base_rate": 0.01, "complaint_rate": 0.005},
            **cover,
        ),
        World("fee and activity unrelated", "coverage", 5_000, lifts={1: some}, sim={"fee_correlation": 0.0}, **cover),
        World("100 branches per group", "coverage", 5_000, lifts={1: some}, sim={"n_branches": 200}, **cover),
        World("effects of 1% to 2%, large groups", "coverage", 20_000, lifts={1: small}, **cover),
        # 2. findings
        World("no effect, 1 variant", "findings", 5_000, segments=("region",), **everything),
        World("no effect, 3 variants", "findings", 5_000, 3, segments=("region",), **everything),
        World("no effect, 5 variants", "findings", 5_000, 5, segments=("region",), **everything),
        World("1 of 3 variants works", "findings", 5_000, 3, {1: some}, segments=("region",), **everything),
        World(
            "works in one region only",
            "findings",
            5_000,
            3,
            {1: large},
            segments=("region",),
            sim={"only_in": "north"},
            **everything,
        ),
        World(
            "only the fee per transaction rises",
            "findings",
            5_000,
            3,
            _all(3, {"fee": 0.1}),
            segments=("region",),
            **everything,
        ),
        # 3. a harmful variant exactly at the margin
        World("complaints, 0.5 points", "guardrails", 5_000, 1, {1: at_abs | better}, guardrails=(abs_guard,)),
        World("complaints, 25%", "guardrails", 5_000, 1, {1: at_rel | better}, guardrails=(rel_guard,)),
        World(
            "complaints from 0.5%, 50%",
            "guardrails",
            20_000,
            1,
            {1: {"complained": 0.5} | better},
            guardrails=(Metric("complained", "lower", relative_margin=0.5),),
            sim={"complaint_rate": 0.005},
        ),
        World(
            "transactions, 5%",
            "guardrails",
            5_000,
            1,
            {1: {"transactions": -0.05} | better},
            guardrails=(Metric("transactions", relative_margin=0.05),),
        ),
        World(
            "fees per transaction, 5%",
            "guardrails",
            5_000,
            1,
            {1: {"fee": -0.05} | better},
            guardrails=(Ratio("fees", "transactions", relative_margin=0.05),),
        ),
        # 4. verdicts: variants that must not get a "go"
        World(
            "every variant at the margin, 3 variants",
            "verdict",
            5_000,
            3,
            _all(3, at_abs | better),
            adjust=("lin",),
            guardrails=(abs_guard,),
        ),
        World(
            "every variant at the margin, 5 variants",
            "verdict",
            5_000,
            5,
            _all(5, at_abs | better),
            adjust=("lin",),
            guardrails=(abs_guard,),
        ),
        World(
            "harmful in 1 of 3 guardrails, 3 variants",
            "verdict",
            5_000,
            3,
            _all(3, at_abs | better),
            adjust=("lin",),
            guardrails=(abs_guard, Metric("transactions", relative_margin=0.1), Metric("fees", relative_margin=0.1)),
        ),
        World("improves nothing, safe, 1 variant", "verdict", 20_000, adjust=("lin",), guardrails=safe),
        World("improves nothing, safe, 5 variants", "verdict", 20_000, 5, adjust=("lin",), guardrails=safe),
        World(
            "improves nothing, safe, 3 primary metrics, 3 variants",
            "verdict",
            20_000,
            3,
            primary=(CONVERTED, FEE, FEES),
            adjust=("lin",),
            guardrails=safe,
        ),
        World(
            "one improves nothing, one harms, one is good",
            "verdict",
            20_000,
            3,
            {2: at_abs | better, 3: better},
            adjust=("lin",),
            guardrails=(abs_guard, Metric("transactions", relative_margin=0.1)),
        ),
        # what the marks do not cover
        World("500 customers per group", "no mark", 500, lifts={1: some}, **cover),
        World("10 branches per group", "no mark", 5_000, lifts={1: some}, sim={"n_branches": 20}, **cover),
        World("rates of 0.1%", "no mark", 5_000, sim={"base_rate": 0.001, "complaint_rate": 0.001}, **cover),
        World("no effect, 10 looks at the results", "no mark", 10_000, looks=10, primary=(CONVERTED,)),
        World(
            "customers without transactions left out",
            "no mark",
            5_000,
            1,
            {1: {"transactions": 0.1}},
            primary=(CONVERTED, FEE),
            drop_inactive=True,
        ),
        World(
            "adjusted by boosted trees (the default for CUPAC)",
            "no mark",
            5_000,
            lifts={1: some},
            **(cover | {"adjust": ("cupac",)}),
            learner="default",
        ),
    ]


# ---------------------------------------------------------------------------------------------- the truth
def _sign(m) -> float:
    return 1.0 if m.better == "higher" else -1.0


def truly_improves(m, truth: float) -> bool:
    return _sign(m) * truth > TINY


def false_finding(m, finding: str, truth: float) -> bool:
    """A direction was reported that the metric does not have."""
    return (finding == "improved" and not truly_improves(m, truth)) or (
        finding == "got worse" and not _sign(m) * truth < -TINY
    )


def harmful(m, row: pd.Series) -> bool:
    """The variant harms the guardrail metric by its margin or more."""
    margin = m.margin if m.margin is not None else m.relative_margin * abs(row["control_value"])
    return _sign(m) * row["estimate"] <= -margin + 1e-9


# ---------------------------------------------------------------------------------------------- one test
def order_level_z(frame: pd.DataFrame, variant: str) -> float:
    """The z statistic of fees per transaction if every transaction were an independent observation.

    The world gives each customer's total, the sum of gamma fees with shape 4. Given the total T of n fees, their
    squares around their mean sum to T^2 (1 - 1/n) / (4n + 1) on average (a Dirichlet split); this is added to the
    spread between customers.
    """
    ratio, var = [], []
    for g in ("control", variant):
        f = frame[(frame["variant"] == g) & (frame["transactions"] > 0)]
        n, total = f["transactions"].to_numpy(float), f["fees"].to_numpy()
        mean = total.sum() / n.sum()
        squares = n * (total / n - mean) ** 2 + total**2 * (1 - 1 / n) / (4 * n + 1)
        ratio.append(mean)
        var.append(squares.sum() / n.sum() ** 2)
    return float((ratio[1] - ratio[0]) / np.sqrt(sum(var)))


def score(world: World, res, truth, tally: Counter, adjust: str | None) -> None:
    """Add one analysis of one test to the tallies."""
    a = str(adjust)
    t, true = res.table(), truth.table
    metrics = {m.name: m for m in (*world.primary, *world.secondary, *world.guardrails)}
    known = true.loc[t.index]
    hit = (t["ci_low"] <= known["estimate"]) & (known["estimate"] <= t["ci_high"])
    lift_hit = (t["lift_ci_low"] <= known["lift"]) & (known["lift"] <= t["lift_ci_high"])
    for key, d, li in zip(t.index, hit, lift_hit, strict=True):
        tally[("covers", a, *key)] += d
        tally[("lift covers", a, *key)] += li
    for m in dict.fromkeys(t.index.get_level_values("metric")):
        tally[("rare", a, m)] += res.diagnostics[f"relative_error[{m}]"].status.value == "warn"

    wrong = [false_finding(metrics[m], r["finding"], true.loc[(m, v), "estimate"]) if m in metrics else False
             for (m, v), r in t.iterrows()]  # fmt: skip
    wrong = pd.Series(wrong, index=t.index)
    tally[("any false primary", a)] += wrong[t["role"] == "primary"].any()
    found = t["finding"].isin(["improved", "got worse"]) & (t["role"] == "secondary")
    tally[("false share, secondary", a)] += (wrong & found).sum() / max(1, found.sum())
    if res.segments is not None:
        s = res.segments
        bad = [
            false_finding(metrics[m], f, truth.by_region.loc[(value, m, v), "estimate"])
            for (_, value, m, v), f in s["finding"].items()
        ]
        tally[("false share, segments", a)] += sum(bad) / max(1, (s["finding"] != "unclear").sum())

    verdicts = res.verdict()["verdict"]
    wrong_go = wrong_naive = False
    for v, verdict in verdicts.items():
        good = any(truly_improves(m, true.loc[(m.name, v), "estimate"]) for m in world.primary)
        harms = [m for m in world.guardrails if harmful(m, true.loc[(m.name, v)])]
        tally[("verdict", a, v, verdict)] += 1
        wrong_go |= verdict == "go" and (bool(harms) or not good)
        for m in harms:
            held = res.guardrails.loc[(m.name, v), "finding"] == "holds"
            tally[("harm passes", a, m.name, v)] += held
            tally[("no significant harm", a, m.name, v)] += not (
                t.loc[(m.name, v), "p_value"] < 0.05 and _sign(m) * t.loc[(m.name, v), "estimate"] < 0
            )
        # the habit: any metric "significantly" better, and no guardrail significantly worse
        own = t.xs(v, level="variant")
        own = own[own["role"] != "component"]
        side = np.array([_sign(metrics[m]) for m in own.index]) * own["estimate"]
        better, worse = (own["p_value"] < 0.05) & (side > 0), (own["p_value"] < 0.05) & (side < 0)
        go = better[own["role"] != "guardrail"].any() and not worse[own["role"] == "guardrail"].any()
        any_good = good or any(truly_improves(m, true.loc[(m.name, v), "estimate"]) for m in world.secondary)
        wrong_naive |= bool(go and (bool(harms) or not any_good))
    tally[("any wrong go", a)] += wrong_go
    tally[("any wrong go, by habit", a)] += wrong_naive


def run_tests(task: tuple[int, World, int, int]) -> tuple[int, Counter]:
    """``reps`` tests of one world, from ``seed`` on."""
    index, world, seed, reps = task
    warnings.simplefilter("ignore")
    tally: Counter = Counter()
    for s in range(seed, seed + reps):
        ds = world.data(s)
        frame, planned = ds.data.frame, ds.planned_shares
        data = ds.data
        if world.drop_inactive:
            data = data.subset((frame["transactions"] > 0).to_numpy())
        for a in world.adjust:
            test = world.test(a, planned)
            if world.looks > 1:
                stop = [data.subset(np.arange(len(frame)) < len(frame) * k // world.looks)
                        for k in range(1, world.looks + 1)]  # fmt: skip
                gone = [test.fit(d).estimate().verdict()["verdict"].eq("go").any() for d in stop]
                tally[("any wrong go, stopping at the first go", str(a))] += any(gone)
                tally[("any wrong go", str(a))] += gone[-1]
                continue
            score(world, test.fit(data).estimate(), ds.truth, tally, a)
        if world.looks == 1 and not world.drop_inactive and "n_branches" not in world.sim:
            z = [abs(order_level_z(frame, f"v{k}")) > 1.959964 for k in range(1, world.variants + 1)]
            for k, x in enumerate(z, start=1):
                if abs(ds.truth["fees / transactions", f"v{k}"]) < TINY:
                    tally[("order-level false alarm", f"v{k}")] += x
        tally[("tests",)] += 1
    return index, tally
