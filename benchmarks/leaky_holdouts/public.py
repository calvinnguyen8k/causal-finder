# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Step 2 of docs/design.md, Section 10.12.7: leaked holdouts built from randomised public campaigns.

The customers, their outcomes and their random assignment are real. The two
selection arms and the leak are built here:

1. a third of the rows train the targeting models; the rest are the population;
2. the rule and the model each pick half of the population;
3. every picked customer gets a fixed type: follows the assignment, leaks
   (contacted even as a holdout), or is not reached;
4. a customer who would be contacted has the outcomes of real rows of their
   type that were contacted, and one who would not, of real rows that were not.

The population is the finite set of rows, so the true rollout effect is a
difference of row means, known exactly.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suite"))

FOLLOWS, LEAKS, NOT_REACHED = 0, 1, 2
HOLDOUT_SHARE = 0.2
PICKS = ("same as the rule", "likely responders", "uplift")
WHO = ("random", "likely responders", "uplift")
LEAK_RATES = {"none": (0.0, 0.0), "5% / 5%": (0.05, 0.05), "15% / 5%": (0.15, 0.05), "5% / 15%": (0.05, 0.15)}
SLACK = 0.02


def arm_from_rows(y, treated, contacted, types) -> engine.Arm:
    """One arm's population from its rows. ``treated``: the real random assignment; ``contacted``: real contact."""

    def cells(rows) -> np.ndarray:
        c, o = contacted[rows].astype(int), y[rows].astype(int)
        return np.array([[np.mean((c == k) & (o == v)) for v in (0, 1)] for k in (0, 1)])

    campaign, holdout, nobody = np.zeros((2, 2)), np.zeros((2, 2)), 0.0
    for t in (FOLLOWS, LEAKS, NOT_REACHED):
        share = float(np.mean(types == t))
        if share == 0:
            continue
        with_, without = cells((types == t) & (treated == 1)), cells((types == t) & (treated == 0))
        campaign += share * (without if t == NOT_REACHED else with_)
        holdout += share * (with_ if t == LEAKS else without)
        nobody += share * without[:, 1].sum()
    return engine.Arm(campaign, holdout, rollout=float(campaign[:, 1].sum() - nobody))


def assign_types(n: int, leak: float, not_reached: float, weight: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fixed types; ``weight`` makes some customers likelier to leak, keeping the average rate."""
    p = np.clip(leak * weight / weight.mean(), 0, 1)
    u = rng.random(n)
    return np.where(u < p, LEAKS, np.where(u < p + not_reached, NOT_REACHED, FOLLOWS))


def top_half(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The half with the highest scores, ties broken at random."""
    order = np.lexsort((rng.random(len(score)), -score))
    picked = np.zeros(len(score), dtype=bool)
    picked[order[: len(score) // 2]] = True
    return picked


def score_customers(X, y, treated, train) -> dict[str, np.ndarray]:
    """Scores for the rows outside ``train``: the outcome rate without contact, and the uplift (two models)."""
    fits = []
    for t in (0, 1):
        rows = train & (treated == t)
        fits.append(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[rows], y[rows]))
    p0, p1 = (f.predict_proba(X[~train])[:, 1] for f in fits)
    return {"likely responders": p0, "uplift": p1 - p0}


class PublicCampaign:
    """The population of one randomised campaign, with what the rule and each model would pick."""

    def __init__(self, name, X, y, treated, contacted, rule_score, seed: int) -> None:
        rng = np.random.default_rng([seed, 1])
        train = rng.random(len(y)) < 1 / 3
        self.name = name
        self.scores = score_customers(X, y, treated, train)
        self.y, self.treated, self.contacted = (np.asarray(v)[~train] for v in (y, treated, contacted))
        rule = self.scores["likely responders"] if rule_score is None else rule_score[~train]
        self.picked = {"same as the rule": top_half(rule, rng)}
        self.picked |= {k: top_half(s, rng) for k, s in self.scores.items()}

    def arm(self, picks: str, leak: float, who: str, not_reached: float, rng) -> engine.Arm:
        rows = self.picked[picks]
        if who == "random":
            weight = np.ones(rows.sum())
        else:
            s = self.scores[who][rows]
            weight = expit(2 * (s - s.mean()) / s.std())
        types = assign_types(rows.sum(), leak, not_reached, weight, rng)
        return arm_from_rows(self.y[rows], self.treated[rows], self.contacted[rows], types)


def worlds(campaigns: list[str], undelivered: tuple[float, ...]) -> list[dict]:
    out = []
    for name, picks, leak, missed in product(campaigns, PICKS, LEAK_RATES, undelivered):
        for who in ("random",) if leak == "none" else WHO:
            out.append({"campaign": name, "model": picks, "leak": leak, "who": who, "undelivered": missed})
    return out


def build_arms(campaign: PublicCampaign, world: dict, rng: np.random.Generator) -> dict[str, engine.Arm]:
    rates = dict(zip(engine.ARMS, LEAK_RATES[world["leak"]], strict=True))
    picks = {"rule": "same as the rule", "model": world["model"]}
    return {a: campaign.arm(picks[a], rates[a], world["who"], world["undelivered"], rng) for a in engine.ARMS}


CAMPAIGNS: dict[str, PublicCampaign] = {}


def use(campaigns: list[PublicCampaign]) -> None:
    """Hand the campaigns to a worker process once, not with every world."""
    CAMPAIGNS.update({c.name: c for c in campaigns})


def run_world(args: tuple[int, dict, tuple, int, int]) -> list[dict]:
    index, world, sizes, reps, seed = args
    campaign = CAMPAIGNS[world["campaign"]]
    rng = np.random.default_rng([seed, 2, index])
    arms = build_arms(campaign, world, rng)
    needed = {a: arms[a].response for a in engine.ARMS}
    rows = []
    for n in sizes:
        truth, scores, first = engine.score(arms, n, HOLDOUT_SHARE, reps, np.random.default_rng([seed, 3, index, n]))
        if n == min(sizes):
            engine.check_against_estimator(first)
        rows.append(
            {
                **world,
                "n": n,
                "reps": reps,
                "truth": truth,
                "truth_itt": arms["model"].itt - arms["rule"].itt,
                "effects": {a: arms[a].rollout for a in engine.ARMS},
                "response_needed": needed,
                "assumptions_hold": all(-SLACK <= r <= 2 + SLACK for r in needed.values()),
                "readings": scores,
            }
        )
    return rows


# ---------------------------------------------------------------------- Hillstrom
HILLSTROM_SIZES = (20_000, 100_000)


def hillstrom(seed: int) -> list[PublicCampaign]:
    """Men's and women's e-mail, each against no e-mail; outcome: visit within two weeks. Rule: highest past spend."""
    from cfbench.real.data import hillstrom as load

    df = load()
    covs = [c for c in df.columns if c not in ("arm", "visit", "conversion", "spend")]
    out = []
    for arm, name in ((1, "men's e-mail"), (2, "women's e-mail")):
        d = df[df["arm"].isin([0, arm])]
        treated = (d["arm"] == arm).to_numpy().astype(int)
        X, history = d[covs].to_numpy(dtype=float), d["history"].to_numpy(dtype=float)
        out.append(PublicCampaign(name, X, d["visit"].to_numpy(dtype=int), treated, treated, history, seed))
    return out


# ---------------------------------------------------------------------- Criteo
CRITEO_SIZES = (20_000, 100_000, 1_000_000)


def criteo(seed: int) -> list[PublicCampaign]:
    """Advertising against none; outcome: visit; contact: an ad was really shown.

    A holdout who leaks is treated like an assigned user, so is shown an ad
    only as often as assigned users were. The rule picks at random: the
    features are anonymous, so there is no business rule to imitate.
    """
    from cfbench.real.data import CRITEO_FEATURES
    from cfbench.real.data import criteo as load

    df = load()
    X, y = df[CRITEO_FEATURES].to_numpy(), df["visit"].to_numpy()
    treated, exposed = df["treatment"].to_numpy(), df["exposure"].to_numpy()
    random_picks = np.random.default_rng([seed, 6]).random(len(df))
    return [PublicCampaign("advertising", X, y, treated, exposed, random_picks, seed)]
