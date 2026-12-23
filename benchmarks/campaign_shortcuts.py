# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""What do the usual shortcuts for reading a campaign test get wrong?

The test has four groups: customers picked by a rule (B1 holdout, B2
campaign) or by a model (B3 holdout, B4 campaign). Some holdouts are
contacted anyway, mostly customers likely to convert. The question is
whether the model's targeting adds to the campaign, and by how much.

Four readings of the same simulated tests, each with a 95% interval:

- ``CampaignEstimator``: the model effect ``(B4 - B3) - (B2 - B1)`` (ITT);
- campaign groups only: ``B4 - B2``;
- drop the contacted holdouts, then take the difference of differences
  (per-protocol);
- compare by actual contact, ignoring assignment (as-treated).

Two worlds, both ``cf.simulate.worlds.campaign_2x2`` with 20,000 customers
per arm, 20% holdouts, and 5% (rule) and 15% (model) of holdouts contacted:

- ``responders``: the model picks customers whom the campaign persuades;
- ``sure_things``: the model picks customers who would convert anyway.

Each reading is scored against the true effect it is closest to: the ITT
model effect for the first two, the effect of contact (CACE) for the last
two, which is what those shortcuts try to measure.

    python benchmarks/campaign_shortcuts.py [--reps 2000] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

OUT = Path(__file__).parent / "results"
REPS = 2000
Z95 = 1.959963984540054
WORLDS = ("responders", "sure_things")
SETTINGS = {
    "volume": 20_000,
    "holdout_share": 0.2,
    "contamination": {"rule": 0.05, "model": 0.15},
    "contamination_by": "baseline",
}
READINGS = {
    "itt": ("`CampaignEstimator`: (B4 − B3) − (B2 − B1)", "itt"),
    "groups": ("campaign groups only: B4 − B2", "itt"),
    "per_protocol": ("drop contacted holdouts (per-protocol)", "cace"),
    "as_treated": ("compare by actual contact (as-treated)", "cace"),
}


def _case(args: tuple[str, int]) -> list[dict]:
    world, seed = args
    warnings.simplefilter("ignore")
    ds = cf.simulate.worlds.campaign_2x2(model=world, random_state=seed, **SETTINGS)
    t = CampaignEstimator(ds.design, naive=True).fit(ds.data).estimate().table()

    def arms_differ(name: str) -> tuple[float, float]:  # model minus rule; the arms are independent
        m, r = t.loc[f"{name} (model)"], t.loc[f"{name} (rule)"]
        return m["estimate"] - r["estimate"], float(np.hypot(m["se"], r["se"]))

    estimates = {
        "itt": tuple(t.loc["model effect (model - rule), ITT", ["estimate", "se"]]),
        "groups": tuple(t.loc["campaign groups (model - rule)", ["estimate", "se"]]),
        "per_protocol": arms_differ("per-protocol"),
        "as_treated": arms_differ("as-treated"),
    }
    return [
        {
            "world": world,
            "seed": seed,
            "reading": k,
            "estimate": float(est),
            "se": float(se),
            "truth": float(ds.truth.interaction[READINGS[k][1]]),
        }
        for k, (est, se) in estimates.items()
    ]


def summarise(rows: list[dict]) -> tuple[str, list[dict]]:
    """The Markdown report, and the same numbers as records."""
    df = pd.DataFrame(rows)
    df["error"] = df.estimate - df.truth
    df["covers"] = df.error.abs() <= Z95 * df.se
    df["better"] = df.estimate - Z95 * df.se > 0
    df["worse"] = df.estimate + Z95 * df.se < 0
    reps = df.seed.nunique()
    records = []
    lines = [
        "# Shortcuts for reading a campaign test",
        "",
        f"causal-finder {cf.__version__}, {reps:,} simulated tests per world, 20,000 customers per arm, 20% holdouts, "
        "5% (rule) and 15% (model) of holdouts contacted anyway. Produced by "
        "`python benchmarks/campaign_shortcuts.py`; see its docstring for the setup.",
        "",
        "Points are percentage points of conversion. *Says better / worse* is the share of tests whose 95% interval "
        "for the model's advantage over the rule lies above / below zero. The simulated worlds are "
        "causal-finder's own; the arithmetic of the readings is not specific to this library.",
        "",
    ]
    titles = {
        "responders": "The model picks persuadable customers",
        "sure_things": "The model picks customers who would convert anyway",
    }
    for world in WORLDS:
        part = df[df.world == world]
        itt = part[part.reading == "itt"].truth.mean()
        cace = part[part.reading == "per_protocol"].truth.mean()
        lines += [
            f"## {titles[world]} (`model=\"{world}\"`)",
            "",
            f"True model effect: {100 * itt:+.2f} points of assignment (ITT), {100 * cace:+.2f} of contact (CACE).",
            "",
            "| reading | mean estimate | truth | bias (MC SE) | 95% coverage | says better | says worse |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, (label, _) in READINGS.items():
            g = part[part.reading == key]
            mc = g.error.std(ddof=1) / np.sqrt(len(g))
            r = {
                "world": world,
                "reading": key,
                "tests": len(g),
                "mean_estimate": g.estimate.mean(),
                "mean_truth": g.truth.mean(),
                "bias": g.error.mean(),
                "bias_mc_se": mc,
                "coverage": g.covers.mean(),
                "says_better": g.better.mean(),
                "says_worse": g.worse.mean(),
            }
            records.append(r)
            lines.append(
                f"| {label} | {100 * r['mean_estimate']:+.2f} | {100 * r['mean_truth']:+.2f} | "
                f"{100 * r['bias']:+.2f} ({100 * mc:.2f}) | {r['coverage']:.1%} | "
                f"{r['says_better']:.1%} | {r['says_worse']:.1%} |"
            )
        lines.append("")
    return "\n".join(lines), records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=REPS, help="fewer than the default only prints, and writes no file")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cases = [(w, s) for w in WORLDS for s in range(args.reps)]
    with Pool(args.jobs) as pool:
        rows = [r for part in pool.imap(_case, cases, chunksize=8) for r in part]
    text, records = summarise(rows)
    if args.reps >= REPS:
        OUT.mkdir(exist_ok=True)
        record = {"version": cf.__version__, "settings": SETTINGS, "results": records}
        dumped = json.dumps(record, indent=1, default=float)
        (OUT / "campaign_shortcuts.json").write_text(dumped + "\n", encoding="utf-8")
        (OUT / "campaign_shortcuts.md").write_text(text, encoding="utf-8")
    print(text)
