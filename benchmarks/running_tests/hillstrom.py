# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Real customers: Hillstrom's no-e-mail group cut in two at random, looked at on 28 days (10.14.8, mark 8).

Nobody was treated differently, so every finding is false. The customers enter
in a random order, because the data do not say when each was assigned.
"""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pandas as pd
from ab_tests import public

import causal_finder as cf
from causal_finder.experiments import ABTest
from running_tests.simulation import EACH_OF_THREE, START

DAYS = 28


def splits(task) -> tuple[int, Counter]:
    index, _, seed, reps = task
    warnings.simplefilter("ignore")
    frame = public.load()
    frame = frame.loc[frame["group"] == public.GROUPS[0], ["visit", "spend"]].reset_index(drop=True).astype(float)
    test = ABTest("half", "a", public.SPLIT_METRICS, planned_shares={"a": 0.5, "b": 0.5}, level=EACH_OF_THREE)
    last = START + pd.Timedelta(days=DAYS - 1)
    tally: Counter = Counter({("tests",): reps})
    for s in range(seed, seed + reps):
        rng = np.random.default_rng(s)
        day = START + pd.to_timedelta(rng.integers(0, DAYS, len(frame)), unit="D")
        data = cf.CausalData(frame.assign(half=np.where(rng.random(len(frame)) < 0.5, "b", "a"), entered=day))
        path = test.monitor(data, "entered", 0, START, last, last).path()
        path = path[path["role"] == "primary"]
        for name, own in path.groupby(level="metric"):
            tally["false", name] += own["finding"].iloc[-1] != "unclear"
            tally["ordinary test", name] += (own["p_value"] < 0.05).any()
    return index, tally
