# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Real customers: Hillstrom's e-mail test (docs/design.md, 10.13.8, mark 7).

``splits``: its no-e-mail group cut at random in two, again and again. Nobody
got an e-mail, so every difference found is false. ``example``: its three
groups, the worked example of docs/experiments.md.
"""

from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

import causal_finder as cf
from causal_finder.experiments import ABResult, ABTest, Metric, Ratio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suite"))

GROUPS = ("no e-mail", "men's e-mail", "women's e-mail")
SPLIT_METRICS = (Metric("visit"), Metric("spend"), Ratio("spend", "visit"))


def load():
    from cfbench.real.data import hillstrom

    frame = hillstrom()
    return frame.assign(group=np.array(GROUPS)[frame["arm"]])


def splits(task: tuple[int, int]) -> Counter:
    """How often each metric shows a difference at 5% between two random halves, for ``reps`` splits."""
    seed, reps = task
    warnings.simplefilter("ignore")
    frame = load()
    frame = frame.loc[frame["group"] == GROUPS[0], ["visit", "spend"]].reset_index(drop=True).astype(float)
    test = ABTest("half", "a", SPLIT_METRICS)
    found: Counter = Counter()
    for s in range(seed, seed + reps):
        half = np.random.default_rng(s).permutation(np.arange(len(frame)) % 2)
        res = test.fit(cf.CausalData(frame.assign(half=np.where(half == 1, "b", "a")))).estimate()
        for name, p in res.table()["p_value"].droplevel("variant").items():
            found[name] += p < 0.05
    return found


def example() -> ABResult:
    """Did either e-mail bring customers to the site, without costing revenue per customer?"""
    frame = load()
    data = cf.CausalData(frame[["group", "visit", "spend", "recency", "history", "newbie"]],
                         covariates=["recency", "history"])  # fmt: skip
    test = ABTest(
        group="group",
        control=GROUPS[0],
        primary=[Metric("visit")],
        guardrails=[Metric("spend", relative_margin=0.1)],
        secondary=[Ratio("spend", "visit")],
        segments=["newbie"],
        planned_shares={g: 1 / 3 for g in GROUPS},
        adjust="lin",
    )
    return test.fit(data).estimate()
