# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Step 1 of docs/design.md, Section 10.12.6: simulated campaigns whose holdouts leak.

Every world is ``cf.simulate.worlds.campaign_2x2`` with 100,000 customers per
arm picked from a base of a million; those customers are then the population
from which tests of 20,000 and 100,000 per arm are drawn (``engine.py``), so
the true rollout effect is known exactly. A second part runs whole simulated
campaigns, customer by customer, through ``CampaignEstimator``.
"""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

from . import engine

HOLDOUT_SHARE = 0.2
SIZES = (20_000, 100_000)
MODELS = ("rule_like", "sure_things", "responders")
LEAKS = {
    "none": (0.0, 0.0),
    "5% / 5%": (0.05, 0.05),
    "15% / 15%": (0.15, 0.15),
    "15% / 5%": (0.15, 0.05),
    "5% / 15%": (0.05, 0.15),
}
UNDELIVERED = {"none": (0.0, 0.0), "10% / 10%": (0.1, 0.1), "10% / 30%": (0.1, 0.3)}
SLACK = 0.02  # a true response of 2.004 is the edge of the range 0 to 2, not outside it


def _by_arm(pair) -> dict:
    return dict(zip(engine.ARMS, pair, strict=True))


def worlds() -> list[dict]:
    """Main grid: assumptions hold by construction, except where the true response leaves the stated range."""
    out = []
    for model, leak, undelivered in product(MODELS, LEAKS, UNDELIVERED):
        whos = [("random", 1.0)] if leak == "none" else product(("random", "score", "baseline"), (0.0, 1.0, 2.0, 3.0))
        for who, response in whos:
            out.append(
                {
                    "part": "main",
                    "model": model,
                    "leak": leak,
                    "undelivered": undelivered,
                    "who": who,
                    "response": response,
                }
            )
    return out + broken_worlds()


def broken_worlds() -> list[dict]:
    """Worlds that break an assumption, or whose contact records are wrong (leak 15% rule, 5% model)."""
    base = {"leak": "15% / 5%", "undelivered": "none", "who": "random", "response": 1.0}
    cases = [
        ("holdout flag itself adds 1 point", {"exclusion": 0.01}, {}),
        ("holdout flag itself costs 1 point", {"exclusion": -0.01}, {}),
        ("5% defiers", {"defiers": 0.05}, {}),
        ("half the contacted holdouts shown in the campaign group", {"moved": 0.5}, {}),
        ("all contacted holdouts shown in the campaign group", {"moved": 1.0}, {}),
    ]
    records = [
        ("half the contacts to holdouts missing, not stated", {"unrecorded": 0.5}, {}),
        ("half missing, 0 to 60% stated", {"unrecorded": 0.5}, {"holdout": {"missed": (0.0, 0.6)}}),
        ("half missing, 0 to 30% stated", {"unrecorded": 0.5}, {"holdout": {"missed": (0.0, 0.3)}}),
        ("contact halfway through the window", {"late_contact": 0.5}, {}),
        ("contact at the end of the window", {"late_contact": 1.0}, {}),
    ]
    out = []
    for model in ("rule_like", "responders"):
        for part, group in (("broken", cases), ("records", records)):
            for name, knobs, stated in group:
                out.append({"part": part, "model": model, **base, "case": name, "knobs": knobs, "stated": stated})
    return out


def population(world: dict, seed: int) -> dict[str, engine.Arm]:
    """The world's customers as cell probabilities per arm, with the true effects."""
    knobs = dict(world.get("knobs", {}))
    moved, unrecorded = knobs.pop("moved", 0.0), knobs.pop("unrecorded", 0.0)
    ds = cf.simulate.worlds.campaign_2x2(
        n_base=1_000_000,
        volume=100_000,
        model=world["model"],
        contamination=_by_arm(LEAKS[world["leak"]]),
        contamination_by=world["who"],
        non_delivery=_by_arm(UNDELIVERED[world["undelivered"]]),
        always_taker_effect=world["response"],
        random_state=seed,
        **knobs,
    )
    arms = {}
    for a in engine.ARMS:
        g = ds.full[ds.full["selection_arm"] == a]
        cells = []
        for contact, p in (("d_if_campaign", "p_if_campaign"), ("d_if_holdout", "p_if_holdout")):
            d, p = g[contact].to_numpy(), g[p].to_numpy()
            cells.append(np.array([[np.mean((d == k) * (1 - p)), np.mean((d == k) * p)] for k in (0, 1)]))
        campaign, holdout = cells
        shift = np.zeros((2, 2))
        shift[1] = moved * holdout[1]
        seen = holdout.copy()
        lost = unrecorded * (holdout[1] - shift[1])
        seen[1] -= lost
        seen[0] += lost
        arms[a] = engine.Arm(campaign, seen, ds.truth[a, "rollout"], shift, leak=float(holdout[1].sum()))
    return arms


def run_world(args: tuple[int, dict, int, int]) -> list[dict]:
    index, world, reps, seed = args
    arms = population(world, seed)
    stated = world.get("stated") or None
    needed = {a: arms[a].response for a in engine.ARMS}
    holds = world["part"] != "broken" and all(-SLACK <= r <= 2 + SLACK for r in needed.values())
    if world.get("knobs", {}).get("unrecorded"):
        holds = holds and bool(stated) and stated["holdout"]["missed"][1] >= world["knobs"]["unrecorded"]
    rows = []
    for n in SIZES:
        rng = np.random.default_rng([seed, index, n])
        truth, scores, first = engine.score(arms, n, HOLDOUT_SHARE, reps, rng, contact_errors=stated)
        if n == SIZES[0]:
            engine.check_against_estimator(first, contact_errors=stated)
        rows.append(
            {
                **{k: v for k, v in world.items() if k not in ("knobs", "stated")},
                "n": n,
                "reps": reps,
                "truth": truth,
                "truth_itt": arms["model"].itt - arms["rule"].itt,
                "response_needed": needed,
                "assumptions_hold": holds,
                "readings": scores,
            }
        )
    return rows


def more_tests(args: tuple[int, dict, int, int, int, int]) -> dict:
    """New tests from the population a reported run used (``seed``), drawn with other random numbers (``draws``)."""
    index, world, n, reps, seed, draws = args
    rng = np.random.default_rng([draws, index, n])
    stated = world.get("stated") or None
    return engine.score(population(world, seed), n, HOLDOUT_SHARE, reps, rng, contact_errors=stated)[1]["rollout"]


# ---------------------------------------------------------------------- whole campaigns, customer by customer
CAMPAIGNS = {
    # name: (settings, customers per arm)
    "clean, 20,000 per arm": ({}, 20_000),
    "clean, 100,000 per arm": ({}, 100_000),
    "5% of holdouts moved, 20,000 per arm": ({"contamination": 0.05, "moved_holdouts": 1.0}, 20_000),
    "5% of holdouts moved, 100,000 per arm": ({"contamination": 0.05, "moved_holdouts": 1.0}, 100_000),
    "good model, 5% / 15% leak, 20,000 per arm": (
        {"contamination": {"rule": 0.05, "model": 0.15}, "contamination_by": "baseline"},
        20_000,
    ),
}


def run_campaign(args: tuple[str, int]) -> dict:
    """One whole campaign: its verdict and its interval for the model effect."""
    name, seed = args
    settings, volume = CAMPAIGNS[name]
    ds = cf.simulate.worlds.campaign_2x2(
        n_base=max(200_000, 4 * volume), volume=volume, holdout_share=HOLDOUT_SHARE, random_state=seed, **settings
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = CampaignEstimator(ds.design, estimands=("itt", "rollout")).fit(ds.data).estimate()
    row, truth = res.row("model effect (model - rule), rollout"), ds.truth.interaction["rollout"]
    return {
        "campaign": name,
        "seed": seed,
        "verdict": res.verdict().loc["model effect (model - rule)", "verdict"],
        "covers": bool(row["ci_low"] <= truth <= row["ci_high"]),
        "itt_covers": bool(
            res.row("model effect (model - rule), ITT")["ci_low"]
            <= truth
            <= res.row("model effect (model - rule), ITT")["ci_high"]
        ),
    }
