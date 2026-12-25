# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Does ``power()`` keep its promise for guardrails and ratios? (docs/design.md, 10.13.8, mark 5)

Each plan takes its baseline, standard deviation and explained variance from
one million simulated customers before the test (``CampaignPlan.from_history``),
predicts the power, and is compared with how often ``ABTest`` finds the effect
or shows that the guardrail holds.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field

import causal_finder as cf
from causal_finder.experiments import ABTest, CampaignPlan, Metric, Ratio, power

HISTORY, HISTORY_SEED = 1_000_000, 987_654


@dataclass(frozen=True)
class Plan:
    name: str
    column: str  # a column, or "ratio"
    per_group: int
    lifts: Mapping = field(default_factory=dict)  # what the variants do
    margin: float | None = None  # of a guardrail; without it, the metric is the primary one
    better: str = "higher"
    variants: int = 1
    adjust: str | None = None

    def metric(self):
        kw = {"better": self.better, "margin": self.margin}
        return Ratio("fees", "transactions", **kw) if self.column == "ratio" else Metric(self.column, **kw)


def plans() -> list[Plan]:
    low = {"better": "lower"}
    return [
        Plan("complaints, harmless", "complained", 10_000, margin=0.005, **low),
        Plan("complaints, harmless, 3 variants", "complained", 10_000, margin=0.006, variants=3, **low),
        Plan("complaints, a little harm", "complained", 20_000, {"complained": 0.1}, margin=0.006, **low),
        Plan("complaints, harm above the margin", "complained", 10_000, {"complained": 0.3}, margin=0.005, **low),
        Plan("transactions, harmless", "transactions", 10_000, margin=0.1),
        Plan("transactions, harmless, adjusted", "transactions", 10_000, margin=0.1, adjust="lin"),
        Plan("fees per transaction, harmless", "ratio", 10_000, margin=0.2),
        Plan("fees per transaction, harmless, adjusted", "ratio", 10_000, margin=0.2, adjust="lin"),
        Plan("fees per transaction +2%", "ratio", 20_000, {"fee": 0.02}),
        Plan("fees per transaction +4%", "ratio", 10_000, {"fee": 0.04}),
        Plan("fees per transaction +4%, adjusted", "ratio", 10_000, {"fee": 0.04}, adjust="lin"),
        Plan("fees per transaction +4%, 3 variants", "ratio", 10_000, {"fee": 0.04}, variants=3),
    ]


def predict(plan: Plan, history: cf.CausalData) -> float:
    what = {"ratio": ("fees", "transactions")} if plan.column == "ratio" else {}
    truth = cf.simulate.worlds.ab_test(n=10, lifts={"offer": plan.lifts}, random_state=0).truth
    data = cf.CausalData(history.frame, outcome=None if what else plan.column, covariates=["pre_transactions"])
    p = CampaignPlan.from_history(
        data, arms={"v": 2 * plan.per_group}, holdout_share=0.5, effect=truth[plan.metric().name, "offer"], **what,
        **({} if plan.adjust else {"r2": 0.0}),
    )  # fmt: skip
    res = power(p, alpha=0.05 / plan.variants, margin=plan.margin, better=plan.better)
    return float(res.table()["power"].iloc[0])


def run_tests(task: tuple[int, Plan, int, int]) -> tuple[int, int, int]:
    """(plan, tests of variant 1, how often it did what the plan predicts), for tests from ``seed`` on."""
    index, plan, seed, reps = task
    warnings.simplefilter("ignore")
    groups = ["control", *(f"v{k}" for k in range(1, plan.variants + 1))]
    metric, found = plan.metric(), 0
    primary, guardrails = ([metric], []) if plan.margin is None else ([Metric("converted")], [metric])
    test = ABTest("variant", "control", primary, guardrails=guardrails, adjust=plan.adjust)
    for s in range(seed, seed + reps):
        ds = cf.simulate.worlds.ab_test(
            plan.per_group * len(groups),
            {g: 1 / len(groups) for g in groups},
            {g: plan.lifts for g in groups[1:]},
            random_state=s,
        )
        res = test.fit(ds.data).estimate()
        if plan.margin is not None:
            found += res.guardrails.loc[(metric.name, "v1"), "finding"] == "holds"
        else:  # planned at the Bonferroni level, so read at that level; Holm finds a little more
            low, high = res.row(metric.name, "v1")[["ci_adjusted_low", "ci_adjusted_high"]]
            found += low > 0 or high < 0
    return index, reps, found
