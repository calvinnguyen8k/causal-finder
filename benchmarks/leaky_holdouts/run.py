# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Can a campaign test be trusted when some holdouts were contacted? (docs/design.md, Section 10.12)

    python benchmarks/leaky_holdouts/run.py simulation [--jobs 4]
    python benchmarks/leaky_holdouts/run.py simulation-recheck   # worlds that missed a mark, 40,000 new tests each
    python benchmarks/leaky_holdouts/run.py hillstrom [--jobs 4]  # after benchmarks/suite/fetch.py
    python benchmarks/leaky_holdouts/run.py planner [--jobs 4]     # the same; does power() keep its promise?
    python benchmarks/leaky_holdouts/run.py criteo [--jobs 4]      # after fetch.py --sources criteo (non-commercial)
    ... --dev   # 200 tests per world on development seeds; prints only

A reported run uses 2,000 tests per world and seeds from 10,000, and writes
``benchmarks/results/leaky_holdouts/<step>.json`` and ``.md``. The pass marks
were fixed in Section 10.12.8 before the first reported run; a missed mark
stays in the results. The recheck only asks whether a miss was chance or a
fault; it never changes the mark.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import causal_finder as cf  # noqa: E402
from leaky_holdouts import planner, public, simulation  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "leaky_holdouts"
REPS, DEV_REPS = 2_000, 200
SEED, DEV_SEED = 10_000, 0
RECHECK_REPS, RECHECK_BATCHES, RECHECK_SEED = 5_000, 8, 20_000
USELESS = 0.0002  # a true rollout model effect of at most 0.02 points
LABELS = {
    "rollout": "rollout effect, response 0 to 2",
    "rollout_at_1": "rollout effect, response 1 assumed",
    "itt": "ITT: (B4 − B3) − (B2 − B1)",
    "cace": "CACE difference",
    "per_protocol": "drop contacted holdouts",
    "as_treated": "compare by actual contact",
    "campaign_groups": "campaign groups only: B4 − B2",
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pts(x: float) -> str:
    return f"{100 * x:+.2f}"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(str(c) for c in r) + " |" for r in rows
    ]


def flat(rows: list[dict]) -> pd.DataFrame:
    """One row per world and size, with ``<reading>.<score>`` columns."""
    out = []
    for r in rows:
        keep = {k: v for k, v in r.items() if k != "readings"}
        out.append(keep | {f"{k}.{s}": v for k, d in r["readings"].items() for s, v in d.items()})
    return pd.DataFrame(out)


def comparison(df: pd.DataFrame) -> list[str]:
    """Every reading over a set of worlds: its worst coverage and how often it names a winner."""
    rows = []
    for k, label in LABELS.items():
        rows.append(
            [
                label,
                pct(df[f"{k}.covers"].min()),
                pct(df[f"{k}.covers"].median()),
                pct(df[f"{k}.adds"].max()),
                pct(df[f"{k}.adds"].median()),
            ]
        )
    return table(
        ["reading", "coverage, worst world", "coverage, median", 'says "adds", most', 'says "adds", median'], rows
    )


def mark(number: int, question: str, value: str, passed: bool, detail: str) -> dict:
    return {"mark": number, "question": question, "result": value, "passed": bool(passed), "detail": detail}


def describe(r: pd.Series) -> str:
    return (
        f"{r['model']}, leak {r['leak']} by {r['who']}, response {r['response']:g}, "
        f"undelivered {r['undelivered']}, {r['n']:,} per arm"
    )


def marks_1_and_2(holds: pd.DataFrame, useless: pd.DataFrame, describe) -> list[dict]:
    """Coverage in every world whose assumptions hold, and false winners among useless models."""
    worst, winner = holds.loc[holds["rollout.covers"].idxmin()], useless.loc[useless["rollout.adds"].idxmax()]
    return [
        mark(
            1,
            "Is the interval right?",
            f"covers in {pct(worst['rollout.covers'])} or more of tests, over {len(holds)} worlds and sizes "
            "(mark: at least 93.5%)",
            worst["rollout.covers"] >= 0.935,
            f"lowest: {describe(worst)}",
        ),
        mark(
            2,
            "Is a useless model declared a winner?",
            f"in at most {pct(winner['rollout.adds'])} of tests, over {len(useless)} worlds and sizes "
            "(mark: at most 3.5%)",
            winner["rollout.adds"] <= 0.035,
            f"highest: {describe(winner)}",
        ),
    ]


def marks_table(marks: list[dict]) -> list[str]:
    rows = [[m["mark"], m["question"], m["result"], "pass" if m["passed"] else "**miss**", m["detail"]] for m in marks]
    return table(["#", "question", "result", "", "where"], rows)


def by_leak(df: pd.DataFrame, keys: dict[str, str]) -> list[str]:
    """Medians per group of worlds, the ITT against the rollout interval. ``keys``: column to its heading."""
    rows = []
    for names, g in df.groupby(list(keys), sort=False):
        rows.append(
            [
                *names,
                pts(g["truth"].median()),
                pct(g["itt.covers"].median()),
                pct(g["rollout.covers"].median()),
                pct(g["itt.adds"].median()),
                pct(g["rollout.adds"].median()),
                f"{100 * g['itt.width'].median():.1f}",
                f"{100 * g['rollout.width'].median():.1f}",
            ]
        )
    return table(
        [
            *keys.values(),
            "truth, points",
            "ITT covers",
            "rollout covers",
            'ITT "adds"',
            'rollout "adds"',
            "ITT width",
            "rollout width",
        ],
        rows,
    )


# ---------------------------------------------------------------------- simulation
def run_simulation(jobs: int, reps: int, seed: int) -> dict:
    worlds = simulation.worlds()
    done = []
    with Pool(jobs) as pool:
        tasks = [(i, w, reps, seed) for i, w in enumerate(worlds)]
        for k, rows in enumerate(pool.imap(simulation.run_world, tasks), 1):
            done += rows
            if k % 50 == 0:
                print(f"{k} of {len(worlds)} worlds", file=sys.stderr, flush=True)
        tasks = [(name, seed + s) for name in simulation.CAMPAIGNS for s in range(reps)]
        campaigns = pool.map(simulation.run_campaign, tasks, chunksize=10)
    return {"worlds": done, "campaigns": campaigns}


def report_simulation(raw: dict, reps: int) -> tuple[str, dict]:
    df = flat(raw["worlds"])
    whole = pd.DataFrame(raw["campaigns"])
    refused = whole["verdict"].eq("do not use").groupby(whole["campaign"], sort=False).mean()
    adds = whole["verdict"].eq("adds").groupby(whole["campaign"], sort=False).mean()
    holds = df[df["assumptions_hold"]]
    useless = holds[holds["truth"] <= USELESS]
    good = "good model, 5% / 15% leak, 20,000 per arm"
    moved, clean = "5% of holdouts moved, 100,000 per arm", [c for c in simulation.CAMPAIGNS if c.startswith("clean")]
    marks = [
        *marks_1_and_2(holds, useless, describe),
        mark(
            3,
            "Does it still find a good model?",
            f"in {pct(adds[good])} of tests (mark: at least 80%)",
            adds[good] >= 0.8,
            f"whole campaigns: {good}",
        ),
        mark(
            5,
            "Is bad data refused?",
            f"in {pct(refused[moved])} of tests with 5% of holdouts moved and 100,000 per arm (mark: at least 95%); "
            f"in {pct(refused[clean].max())} of clean tests (mark: at most 1%)",
            refused[moved] >= 0.95 and refused[clean].max() <= 0.01,
            f"with 20,000 per arm it is refused in {pct(refused['5% of holdouts moved, 20,000 per arm'])}",
        ),
    ]
    lines = [
        "# Campaign tests with contacted holdouts: simulation",
        "",
        f"causal-finder {cf.__version__}, {reps:,} tests per world and size, 20% holdouts, yes/no outcome. Produced by "
        "`python benchmarks/leaky_holdouts/run.py simulation`. Design and pass marks: docs/design.md, Section 10.12, "
        "fixed before this run.",
        "",
        "The truth is the **rollout model effect**: how much more the campaign adds on the model's picks than on the "
        "rule's, against contacting nobody. All worlds are causal-finder's own simulations.",
        "",
        "## Pass marks",
        "",
        *marks_table(marks),
        "",
        "Marks 4, 6 and 7 are checked elsewhere (planner, `tests/test_reference_iv.py`, Criteo).",
        "",
        "## Useless models",
        "",
        f"Worlds where the assumptions hold and the model's true advantage is at most 0.02 points ({len(useless)} "
        'worlds and sizes). A 95% interval should say "adds" in at most 2.5% of tests.',
        "",
        *comparison(useless),
        "",
        "## All worlds whose assumptions hold",
        "",
        f"{len(holds)} worlds and sizes, any model.",
        "",
        *comparison(holds),
        "",
        "## By leak, 100,000 customers per arm",
        "",
        "Median over worlds whose assumptions hold; widths in points. A wider rollout interval is the price of a leak.",
        "",
    ]
    big = holds[(holds["n"] == max(simulation.SIZES)) & (holds["part"] == "main")]
    lines += by_leak(big, {"model": "model", "leak": "leak (rule / model)"})
    outside = df[(df["part"] == "main") & ~df["assumptions_hold"]]
    lines += [
        "",
        "## Contacted holdouts responded outside the stated range",
        "",
        f"{len(outside)} worlds and sizes, most with a true response of 3 against the stated 0 to 2. No pass mark.",
        "",
        *comparison(outside),
        "",
        "## Broken assumptions and wrong records",
        "",
        "Holdouts leak 15% (rule) and 5% (model), 100,000 customers per arm. No pass mark, except where the stated "
        "record range is right. Nothing in the data shows most of these problems.",
        "",
    ]
    rest = df[(df["part"] != "main") & (df["n"] == max(simulation.SIZES))]
    lines += table(
        ["model", "what is wrong", "truth", "rollout estimate", "rollout covers", 'says "adds"', "ITT covers"],
        [
            [
                r["model"],
                r["case"],
                pts(r["truth"]),
                pts(r["rollout.mean"]),
                pct(r["rollout.covers"]),
                pct(r["rollout.adds"]),
                pct(r["itt.covers"]),
            ]
            for _, r in rest.iterrows()
        ],
    )
    lines += [
        "",
        "## Whole campaigns through `CampaignEstimator`",
        "",
        "Simulated customer by customer, with covariates, verdicts from `res.verdict()`.",
        "",
        *table(
            ["campaign", "adds", "cannot say", "do not use", "rollout covers", "ITT covers the rollout effect"],
            [
                [
                    name,
                    pct(adds[name]),
                    pct(g["verdict"].str.startswith("cannot").mean()),
                    pct(refused[name]),
                    pct(g["covers"].mean()),
                    pct(g["itt_covers"].mean()),
                ]
                for name, g in whole.groupby("campaign", sort=False)
            ],
        ),
        "",
    ]
    summary = {
        "marks": marks,
        "worlds": raw["worlds"],
        "campaigns": {
            name: {
                "tests": len(g),
                "covers": g["covers"].mean(),
                "itt_covers": g["itt_covers"].mean(),
                "verdicts": g["verdict"].value_counts(normalize=True).to_dict(),
            }
            for name, g in whole.groupby("campaign", sort=False)
        },
    }
    return "\n".join(lines), summary


# ---------------------------------------------------------------------- public data
def describe_public(r: pd.Series) -> str:
    return (
        f"{r['campaign']}, model picks {r['model']}, leak {r['leak']} by {r['who']}, "
        f"{pct(r['undelivered'])} not reached, {r['n']:,} per arm"
    )


def run_public(load, sizes, undelivered):
    def run(jobs: int, reps: int, seed: int) -> dict:
        campaigns = load(seed)
        worlds = public.worlds([c.name for c in campaigns], undelivered)
        with Pool(jobs, initializer=public.use, initargs=(campaigns,)) as pool:
            tasks = [(i, w, sizes, reps, seed) for i, w in enumerate(worlds)]
            return {"worlds": [r for rows in pool.imap(public.run_world, tasks) for r in rows]}

    return run


def report_public(title: str, command: str, about: str, confirmation: bool = False):
    def report(raw: dict, reps: int) -> tuple[str, dict]:
        df = flat(raw["worlds"])
        holds = df[df["assumptions_hold"]]
        useless, outside = holds[holds["truth"] <= USELESS], df[~df["assumptions_hold"]]
        marks = marks_1_and_2(holds, useless, describe_public)
        if confirmation:
            both = [m["passed"] for m in marks]
            result = f"marks 1 and 2: {' and '.join('pass' if p else 'miss' for p in both)}, in the only run made"
            marks.append(mark(7, "Does it hold on data nobody tuned on?", result, all(both), "both marks above"))
        lines = [
            f"# Campaign tests with contacted holdouts: {title}",
            "",
            f"causal-finder {cf.__version__}, {reps:,} tests per world and size, 20% holdouts. Produced by "
            f"`python benchmarks/leaky_holdouts/run.py {command}`. Design: docs/design.md, Section 10.12.",
            "",
            about,
            "",
            "**What is real and what is not.** The customers, their outcomes and their random assignment are real. The "
            "rule and model arms, the holdouts and the leak were built by us, so this is not a real leaked campaign. "
            "Contacted holdouts have the outcomes of real customers who were contacted. The true effect is known "
            "because the rows are the whole population that tests are drawn from.",
            "",
            "## Pass marks",
            "",
            *marks_table(marks),
            "",
            "## Useless models",
            "",
            f"Worlds where the assumptions hold and the model's true advantage is at most 0.02 points ({len(useless)} "
            "worlds and sizes).",
            "",
            *comparison(useless),
            "",
            "## All worlds whose assumptions hold",
            "",
            f"{len(holds)} of {len(df)} worlds and sizes. The response the contacted holdouts really had, against the "
            f"others, ran from {min(min(r.values()) for r in df['response_needed']):.1f} to "
            f"{max(max(r.values()) for r in df['response_needed']):.1f}; the stated range is 0 to 2.",
            "",
            *comparison(holds),
            "",
        ]
        if len(outside):
            lines += [
                "## Contacted holdouts responded outside the stated range",
                "",
                f"{len(outside)} worlds and sizes. No pass mark.",
                "",
                *comparison(outside),
                "",
            ]
        for n, g in df.groupby("n"):
            lines += [f"## By leak, {n:,} customers per arm", "", "Medians over all worlds; widths in points.", ""]
            lines += by_leak(g, {"campaign": "campaign", "model": "model picks", "leak": "leak (rule / model)"}) + [""]
        return "\n".join(lines), {"marks": marks, "worlds": raw["worlds"]}

    return report


# ---------------------------------------------------------------------- the planner
def run_planner(jobs: int, reps: int, seed: int) -> dict:
    campaigns = [c for c in public.hillstrom(seed) if c.name == "women's e-mail"]  # the one with a better model
    with Pool(jobs) as pool:
        tasks = [(i, c, reps, seed) for i, c in enumerate(planner.cases(campaigns, seed))]
        return {"rows": [r for rows in pool.map(planner.run_case, tasks, chunksize=1) for r in rows]}


def report_planner(raw: dict, reps: int) -> tuple[str, dict]:
    df = pd.DataFrame(raw["rows"])
    off = (df["adds"] - df["predicted"]) / df["mc_se"]
    worst = df.loc[off.abs().idxmax()]
    marks = [
        mark(
            4,
            "Is the planner right?",
            f'simulated share of "adds" at most {off.abs().max():.1f} Monte Carlo standard errors from the predicted '
            f"power, over {len(df)} plans (mark: at most 3)",
            off.abs().max() <= 3,
            f"furthest: {worst['case']}, {worst['n']:,} per arm",
        )
    ]
    rows = [
        [
            r["case"],
            pts(r["truth"]),
            pts(r["smallest"]) if r["smallest"] else "0",
            f"{r['n']:,}",
            pct(r["predicted"]),
            pct(r["adds"]),
            f"{z:+.1f}",
        ]
        for (_, r), z in zip(df.iterrows(), off, strict=True)
    ]
    head = [
        "campaign",
        "model effect, points",
        "smallest any size can confirm",
        "customers per arm",
        "predicted",
        'says "adds"',
        "off by, SE",
    ]
    lines = [
        "# Does the planner keep its promise?",
        "",
        f"causal-finder {cf.__version__}, {reps:,} tests per plan, 20% holdouts. Produced by "
        "`python benchmarks/leaky_holdouts/run.py planner`. Design: docs/design.md, Section 10.12.",
        "",
        '`power(plan, estimand="rollout")` was asked how many customers give a 50%, 80% and 95% chance of confirming a '
        "model that is truly better. The plan states base rates, effects and contact rates, not who leaked or how "
        "strongly they responded. That many customers were then drawn, many times. Hillstrom's customers are real; "
        "the arms, holdouts and leak are ours.",
        "",
        "## Pass mark",
        "",
        *marks_table(marks),
        "",
        "## Every plan",
        "",
        *table(head, rows),
        "",
    ]
    return "\n".join(lines), {"marks": marks, **raw}


HILLSTROM = (
    "Hillstrom's e-mail campaign (64,000 customers of a clothing shop, 2008; outcome: a visit within two weeks). A "
    "third of the customers train the models. The rule picks the half with the highest past spend; the models pick the "
    "half most likely to visit without an e-mail, or the half with the highest predicted uplift."
)

CRITEO = (
    "Criteo's randomised advertising tests (14 million users; outcome: a visit; licence CC BY-NC-SA 4.0, "
    "non-commercial). Users were assigned to advertising or to none at random, but few of those assigned were really "
    "shown an ad. That non-delivery is real, and contact here means an ad was shown. A holdout who leaks is treated "
    "like an assigned user, so the leak rates below are shares of holdouts treated that way, and far fewer were shown "
    "an ad. A third of the users train the models. The rule picks a random half; the models pick the half most likely "
    "to visit without advertising, or the half with the highest predicted uplift. No choice was made after looking at "
    "these data."
)

STEPS = {
    "simulation": (run_simulation, report_simulation),
    "hillstrom": (
        run_public(public.hillstrom, public.HILLSTROM_SIZES, (0.0, 0.1)),
        report_public("Hillstrom", "hillstrom", HILLSTROM),
    ),
    "criteo": (
        run_public(public.criteo, public.CRITEO_SIZES, (0.0,)),
        report_public("Criteo", "criteo", CRITEO, confirmation=True),
    ),
    "planner": (run_planner, report_planner),
}


def missed(rows: list[dict]) -> list[dict]:
    """The worlds and sizes of a reported run that miss mark 1 or mark 2 on their own."""
    out = []
    for r in rows:
        got = r["readings"]["rollout"]
        if r["assumptions_hold"] and (got["covers"] < 0.935 or (r["truth"] <= USELESS and got["adds"] > 0.035)):
            out.append(r)
    return out


def recheck_simulation(jobs: int) -> None:
    """New tests from the same populations as every world that missed a mark, and what they show."""
    reported = json.loads((OUT / "simulation.json").read_text(encoding="utf-8"))
    worlds, rows = simulation.worlds(), []
    with Pool(jobs) as pool:
        for r in missed(reported["worlds"]):
            index = next(i for i, w in enumerate(worlds) if all(r.get(k) == v for k, v in w.items() if k in r))
            tasks = [
                (index, worlds[index], r["n"], RECHECK_REPS, reported["seed"], RECHECK_SEED + b)
                for b in range(RECHECK_BATCHES)
            ]
            again = pd.DataFrame(pool.map(simulation.more_tests, tasks)).mean()
            rows.append({k: v for k, v in r.items() if k != "readings"} | {"first": r["readings"]["rollout"]})
            rows[-1]["again"] = again.to_dict()
    n = RECHECK_REPS * RECHECK_BATCHES
    holds = [r["readings"]["rollout"]["covers"] for r in reported["worlds"] if r["leak"] == "none"]
    lines = [
        "# Worlds that missed a mark, tested again",
        "",
        f"causal-finder {cf.__version__}. Produced by `python benchmarks/leaky_holdouts/run.py simulation-recheck`, "
        "added after seeing [simulation.md](simulation.md). **The mark stays missed.** This only asks whether the miss "
        f"was chance or a fault: {n:,} new tests from the same population of customers, by the same code.",
        "",
        *table(
            ["world", "reported coverage", "new coverage", 'reported "adds"', 'new "adds"'],
            [
                [
                    describe(pd.Series(r)),
                    pct(r["first"]["covers"]),
                    f"{100 * r['again']['covers']:.2f}% ± {196 * np.sqrt(0.05 * 0.95 / n):.2f}",
                    pct(r["first"]["adds"]),
                    f"{100 * r['again']['adds']:.2f}%",
                ]
                for r in rows
            ],
        ),
        "",
        f"Without a leak the interval is an ordinary 95% interval. Over all {len(holds)} worlds and sizes without a "
        f"leak, the reported run covered in {pct(float(np.mean(holds)))} of tests on average.",
        "",
    ]
    record = {"version": cf.__version__, "reps": n, "seed": RECHECK_SEED, "worlds": rows}
    write("simulation-recheck", "\n".join(lines), record)


def write(name: str, text: str, record: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(_plain(record), separators=(",", ":")) + "\n", encoding="utf-8")
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)


def _plain(x):
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return round(x, 5)
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "simulation-recheck"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dev", action="store_true", help="few tests on development seeds; prints and writes nothing")
    a = ap.parse_args(argv)
    if a.step == "criteo" and a.dev:
        ap.error("Criteo is the confirmation data: run once, with the code frozen. Develop on hillstrom")
    if a.step == "simulation-recheck":
        recheck_simulation(a.jobs)
        return 0
    run, report = STEPS[a.step]
    reps, seed = (DEV_REPS, DEV_SEED) if a.dev else (REPS, SEED)
    text, summary = report(run(a.jobs, reps, seed), reps)
    if a.dev:
        print(text)
    else:
        write(a.step, text, {"version": cf.__version__, "reps": reps, "seed": seed, **summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
