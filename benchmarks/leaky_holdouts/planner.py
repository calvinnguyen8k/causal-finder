# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Pass mark 4 of docs/design.md, Section 10.12.8: does the planner predict how often a test says "adds"?

For each campaign, ``power(plan, estimand="rollout")`` is asked how many
customers give a 50%, 80% and 95% chance of confirming the better model. That
many tests' worth of customers are then drawn from the campaign's population,
and the share of tests whose verdict is "adds" is compared with the promise.
The plan knows only what a planner could state: base rates, effects and
contact rates, not who leaked or how strongly they responded.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from causal_finder.experiments import CampaignPlan, power

from . import engine, public, simulation

TARGETS = (0.5, 0.8, 0.95)
MODEL = "model effect (model - rule), rollout"
SIMULATED = (("none", "none"), ("5% / 5%", "none"), ("5% / 15%", "none"), ("15% / 5%", "10% / 30%"))


def plan_for(arms: dict[str, engine.Arm], n: float) -> CampaignPlan:
    def each(value) -> dict:
        return {a: float(value(arms[a])) for a in engine.ARMS}

    return CampaignPlan(
        arms=dict.fromkeys(engine.ARMS, n),
        holdout_share=simulation.HOLDOUT_SHARE,
        baseline=each(lambda a: a.holdout[:, 1].sum()),
        effect=each(lambda a: a.itt),
        contamination=each(lambda a: a.holdout[1].sum()),
        non_delivery=each(lambda a: a.campaign[0].sum()),
    )


def cases(campaigns: list[public.PublicCampaign], seed: int) -> list[dict]:
    """Campaigns whose model is better than the rule, with their populations."""
    out = []
    for i, (leak, undelivered) in enumerate(SIMULATED):
        world = {"model": "responders", "leak": leak, "undelivered": undelivered, "who": "baseline", "response": 1.0}
        name = f"simulated, leak {leak}, not reached {undelivered}"
        out.append({"case": name, "arms": simulation.population(world, seed + i)})
    for c in campaigns:
        for i, leak in enumerate(public.LEAK_RATES):
            rng = np.random.default_rng([seed, 4, i])
            world = {"model": "uplift", "leak": leak, "who": "random", "undelivered": 0.1}
            out.append({"case": f"{c.name}, leak {leak}", "arms": public.build_arms(c, world, rng)})
    return out


def run_case(args: tuple[int, dict, int, int]) -> list[dict]:
    """The planner's promise and what happened, at each target power that some number of customers reaches."""
    index, case, reps, seed = args
    plan, rows = plan_for(case["arms"], 10_000), []
    for target in TARGETS:
        t = power(plan, estimand="rollout", target_power=target).table().loc[MODEL]
        if not np.isfinite(t["size_factor"]):
            continue
        n = int(np.ceil(10_000 * t["size_factor"]))
        promised = power(dataclasses.replace(plan, arms=dict.fromkeys(engine.ARMS, n)), estimand="rollout")
        rng = np.random.default_rng([seed, 5, index, n])
        truth, scores, _ = engine.score(case["arms"], n, simulation.HOLDOUT_SHARE, reps, rng)
        p = float(promised.table().loc[MODEL, "power"])
        rows.append(
            {
                "case": case["case"],
                "truth": truth,
                "smallest": float(t["mde_floor"]),
                "n": n,
                "predicted": p,
                "adds": scores["rollout"]["adds"],
                "mc_se": float(np.sqrt(p * (1 - p) / reps)),
            }
        )
    return rows
