# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Does ``ABTest.monitor`` keep its promises when a running test is looked at every day? (docs/design.md, 10.14.8)

    python benchmarks/running_tests/run.py arithmetic              # the limits, against published ones
    python benchmarks/running_tests/run.py simulation [--jobs 4]   # about 7 hours on 4 cores
    python benchmarks/running_tests/run.py planner [--jobs 4]      # about 2 hours: power(plan, looks=)
    python benchmarks/running_tests/run.py hillstrom [--jobs 4]    # after benchmarks/suite/fetch.py --sources hillstrom
    ... --dev            # few tests on development seeds; prints only
    ... --partial FILE   # keep finished parts in FILE, and skip those already there
    ... --share K/N --partial FILE   # only one of N shares, for several computers; then put the files together

A reported run uses 10,000 tests per world, plan or data set (2,000 in worlds
without a mark) and seeds from 10,000, and writes
``benchmarks/results/running_tests/<step>.json`` and ``.md``. The pass marks
were fixed in Section 10.14.8 before the first reported run; a missed mark
stays in the results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]  # the library next to this file, not an installed one

from ab_tests.run import _plain, code_version, in_parts, mark, marks_table, pct, table  # noqa: E402

import causal_finder as cf  # noqa: E402
from running_tests import arithmetic, hillstrom, planner, simulation  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "running_tests"
REPS, FEWER, SEED, DEV_SEED = 10_000, 2_000, 10_000, 0


def head(title: str, step: str, *more: str) -> list[str]:
    return [
        f"# {title}",
        "",
        f"causal-finder {cf.__version__}. Produced by `python benchmarks/running_tests/run.py {step}`. Design and pass "
        "marks: docs/design.md, Section 10.14, fixed before this run.",
        "",
        *(x for text in more for x in (text, "")),
    ]


def worst(rows: pd.DataFrame, highest: bool = True) -> pd.Series:
    return rows.loc[rows["rate"].idxmax() if highest else rows["rate"].idxmin()]


# ---------------------------------------------------------------------- simulation
def run_simulation(a: argparse.Namespace) -> dict:
    worlds = simulation.worlds()
    reps = [FEWER if w.group == "no mark" else REPS for w in worlds]
    tallies = parts(simulation.run_tests, worlds, reps, a)
    rows = []
    for w, t in zip(worlds, tallies, strict=True):
        n = t[("tests",)]
        rates = [[list(k), v / n] for k, v in t.items() if k != ("tests",)]
        rows.append({"world": w.name, "group": w.group, "tests": n, "rates": rates})
    return {"worlds": rows}


def rates_of(worlds: list[dict], name: str) -> pd.DataFrame:
    rows = [
        {"world": w["world"], "key": tuple(key[1:]), "place": ", ".join([w["world"], *key[1:]]), "rate": v}
        for w in worlds
        for key, v in w["rates"]
        if key[0] == name
    ]
    return pd.DataFrame(rows, columns=["world", "key", "place", "rate"])


def report_simulation(raw: dict) -> tuple[str, dict]:
    marked = [w for w in raw["worlds"] if w["group"] != "no mark"]
    # with two variants and two metrics, any false finding counts; elsewhere each metric is a test of its own
    family = [w for w in marked if "2 variants" in w["world"]]
    alone = [w for w in marked if w not in family]
    false = pd.concat([rates_of(alone, "false"), rates_of(family, "any false")], ignore_index=True)
    harm, go = rates_of(marked, "harm holds"), rates_of(marked, "wrong go")
    given_up, covers = rates_of(marked, "given up"), rates_of(marked, "covers")
    f, h, g, u, c = worst(false), worst(harm), worst(go), worst(given_up), worst(covers, highest=False)
    marks = [
        mark(
            1,
            "Are false winners controlled with daily looks?",
            f"a false primary finding at any look in at most {pct(f['rate'], 2)} of tests (mark: 5.7%)",
            f["rate"] <= 0.057,
            f["place"],
        ),
        mark(
            2,
            "Do guardrails stop harm?",
            f"a variant exactly at the margin holds at any look in at most {pct(h['rate'], 2)} of tests (mark: 3.0%)",
            h["rate"] <= 0.03,
            h["place"],
        ),
        mark(
            3,
            "Is the decision safe?",
            f'a wrong "go" in at most {pct(g["rate"], 2)} of tests (mark: 5%)',
            g["rate"] <= 0.05,
            g["place"],
        ),
        mark(
            4,
            'Is "too small" safe?',
            f"an effect of exactly the smallest one worth having is given up in at most {pct(u['rate'], 2)} of tests "
            "(mark: 3.0%)",
            u["rate"] <= 0.03,
            u["place"],
        ),
        mark(
            5,
            "Do the intervals hold when the test stops?",
            f"they contain the true effect in at least {pct(c['rate'], 2)} of tests (mark: 94.3%)",
            c["rate"] >= 0.943,
            c["place"],
        ),
    ]
    tests = sum(w["tests"] for w in raw["worlds"])
    lines = head(
        "Running A/B tests with known effects: simulation",
        "simulation",
        f"{tests:,} simulated tests, {max(w['tests'] for w in marked):,} per world with a mark. Every test is a table "
        "of customers from `cf.simulate.worlds.ab_test`, whose true effects are known, with 2,000 customers per group "
        "unless it says otherwise. They enter over 28 or 56 days, an outcome is final after 7 days, and "
        "`ABTest.monitor` looks every day. "
        "With drift, all rates and transactions triple from the first to the last day. The worlds share their seeds, "
        "so chance moves similar worlds together.",
        "In worlds with three metrics each is judged as if it were the only primary metric at 95%. In the world with "
        "two variants and two metrics, any false finding counts.",
    )
    lines += ["## Pass marks", "", *marks_table(marks), ""]
    lines += ["Marks 5 (also) and 6: [planner](planner.md). Mark 7: [arithmetic](arithmetic.md). Mark 8: "]
    lines[-1] += "[Hillstrom](hillstrom.md)."
    lines += [
        "",
        "## No effect",
        "",
        "How often a metric without any effect shows a finding at any look. "
        '"Ordinary test": the habit of looking every day at p < 0.05.',
        "",
    ]
    habit, cover = (
        {(r["world"], r["key"]): r["rate"] for r in rates_of(marked, name).to_dict("records")}
        for name in ("ordinary test", "covers")
    )
    rows = [
        [r["world"], *r["key"], pct(r["rate"]), pct(habit[r["world"], r["key"]]), pct(cover[r["world"], r["key"]])]
        for r in rates_of(marked, "false").to_dict("records")
        if (r["world"], r["key"]) in habit
    ]
    names = ["world", "metric", "variant", "`monitor`", "ordinary test", "interval contains 0 at the stop"]
    lines += table(names, rows)
    (total,) = rates_of(family, "any false")["rate"]
    lines += [
        "",
        f"Any false finding with two variants and two metrics: {pct(total)}.",
        "",
        "## Exactly at the limits",
        "",
        "How often a variant whose harm is exactly the margin ever passes the guardrail, and how often one whose "
        'effect is exactly the `smallest_effect` is ever called "too small".',
        "",
        *table(
            ["world, metric, variant", "what", "rate"],
            [[r["place"], what, pct(r["rate"], 2)] for d, what in ((harm, "harm passes"), (given_up, "given up"))
             for r in d.to_dict("records")],
        ),
        "",
        "## Decisions",
        "",
        "On the last day. Without a planned end a test may still go on.",
        "",
    ]  # fmt: skip
    verdicts = ["go", "no go", "too small", "do not use", "cannot say", "continue"]
    rows = []
    for w in (w for w in marked if w["group"] == "decision"):
        got = {tuple(k)[2]: v for k, v in w["rates"] if k[0] == "verdict"}
        rows.append([w["world"], *(pct(got.get(v, 0.0)) for v in verdicts)])
    lines += table(["world", *verdicts], rows)
    split, unfinished = (
        {tuple(k): v for k, v in w["rates"]} for w in raw["worlds"] if w["group"] == "no mark"
    )  # fmt: skip
    lines += [
        "",
        "## Two mistakes",
        "",
        f"With {FEWER:,} tests each, and no effect.",
        "",
        "- **The split changes during the test**, from 5% in the first half to 50% in the second, while the rate "
        f"triples: a finding in {pct(split[('false',)])} of tests, and a difference in "
        f"{pct(split[('one look at the end',)])} with a single ordinary look at the end. `monitor` says "
        f'"do not use" in {pct(split[("do not use",)])}.',
        "- **Outcomes that are not final.** Customers convert up to 14 days after entering, but the test counts them "
        f"from the first day (`outcome_days=0`), with eight looks: a finding in {pct(unfinished[('false',)])} of "
        "tests. `monitor` cannot notice this.",
        "",
    ]
    return "\n".join(lines), {"marks": marks, **raw}


# ---------------------------------------------------------------------- the planner
def run_planner(a: argparse.Namespace) -> dict:
    cases = planner.cases()
    tallies = parts(planner.run_tests, [c for c, _ in cases], [REPS] * len(cases), a)
    rows = []
    for (c, promised), t in zip(cases, tallies, strict=True):
        n = t[("tests",)]
        row = {
            "plan": c.plan.name,
            "looks": c.plan.looks,
            "customers": c.size,
            "works": c.works,
            "tests": n,
            "covers": t[("covers",)] / n,
            "promises": [],
        }
        for name, value in promised.items():
            got = t[(name,)] / n
            spread = value * (1 - value) if "power" in name else t[(name, "squared")] / n - got**2
            row["promises"].append({"what": name, "promised": value, "simulated": got, "mc_se": np.sqrt(spread / n)})
        if c.works:
            row["overstated"] = {
                k[0]: {"tests": t[k] / n, "estimate / truth": t[k[0], "estimate / truth"] / max(t[k], 1)}
                for k in t
                if k[-1] == "tests" and len(k) == 2
            }
        rows.append(row)
    return {"cases": rows}


def report_planner(raw: dict) -> tuple[str, dict]:
    rows = [{**{k: c[k] for k in ("plan", "looks", "works")}, **p} for c in raw["cases"] for p in c["promises"]]
    df = pd.DataFrame(rows)
    df["off"] = (df["simulated"] - df["promised"]) / df["mc_se"]
    asked = df[df["what"] != "power, one look"]
    far = asked.loc[asked["off"].abs().idxmax()]
    covers = min(raw["cases"], key=lambda c: c["covers"])

    def variant(works: bool) -> str:
        return "as planned" if works else "no effect"

    marks = [
        mark(
            5,
            "Do the intervals hold when the test stops?",
            f"they contain the true effect in at least {pct(covers['covers'], 2)} of tests (mark: 94.3%)",
            covers["covers"] >= 0.943,
            f"{covers['plan']}, {variant(covers['works'])}",
        ),
        mark(
            6,
            "Is the planner right?",
            f"power and average length at most {asked['off'].abs().max():.1f} Monte Carlo errors from the simulation, "
            f"over {len(asked)} numbers (mark: at most 3)",
            asked["off"].abs().max() <= 3,
            f"furthest: {far['what']}, {far['plan']}, {variant(far['works'])}: {pct(far['promised'])} promised, "
            f"{pct(far['simulated'])} simulated",
        ),
    ]
    lines = head(
        "Does the planner keep its promise for a test with looks?",
        "planner",
        f"{max(c['tests'] for c in raw['cases']):,} tests per plan and variant. Each plan has the true baseline, the "
        f"spread of {planner.HISTORY:,} simulated earlier customers, and the size that finds the effect "
        "in 80% of tests with a single look at the end. `power(plan, looks=)` then predicts the power with looks, and "
        "the average share of the test that is used until it stops.",
    )
    lines += ["## Pass marks", "", *marks_table(marks), "", "## Every promise", ""]
    shown = [
        [r["plan"], r["looks"], variant(r["works"]), r["what"], pct(r["promised"]), pct(r["simulated"]), f"{z:+.1f}"]
        for r, z in zip(rows, df["off"], strict=True)
    ]
    names = ["plan", "looks", "variant", "what", "promised", "simulated", "off by, Monte Carlo errors"]
    lines += table(names, shown)
    lines += [
        "",
        '"Power, one look" is that of an ordinary test at the planned end, on the same customers: the power lost '
        "by looking is the difference. It has no mark here (see [A/B tests](../ab_tests/planner.md)). "
        "`power()` plans with one spread for both groups. Where the variant raises every amount, its spread grows too.",
        "",
        "## After an early stop the estimate is too high",
        "",
        "The average estimate of the winners, divided by the true effect.",
        "",
    ]
    rows = []
    for c in (c for c in raw["cases"] if c["works"]):
        o = c["overstated"]
        kinds = ("winner", "winner in the first half", "winner, one look")
        rows.append([c["plan"], *(f"{o[k]['estimate / truth']:.2f} ({pct(o[k]['tests'])} of tests)" for k in kinds)])
    lines += table(["plan", "stopped at any look", "stopped in the first half", "one ordinary look at the end"], rows)
    return "\n".join([*lines, ""]), {"marks": marks, **raw}


# ---------------------------------------------------------------------- the limits
def run_arithmetic(a: argparse.Namespace) -> dict:
    return arithmetic.compare()


def report_arithmetic(raw: dict) -> tuple[str, dict]:
    differ = [r for r in raw["published"] if r["ours"] != r["published"]]
    where = "; ".join(
        f"{r['type']}, look {r['look']} of {r['looks']}: {r['published']} published, {r['ours']} here" for r in differ
    )
    marks = [
        mark(
            7,
            "Is the arithmetic right?",
            f"{len(raw['published']) - len(differ)} of {len(raw['published'])} published limits equal to every printed "
            "digit (mark: all)",
            not differ,
            where or "all of them",
        )
    ]
    largest = max(r["difference"] for r in raw["slowly"])
    sources = ", ".join(f"[{name}]({link})" for name, link in arithmetic.LINKS.items())
    lines = head("Are the daily limits right?", "arithmetic")
    lines += [
        "## Pass mark",
        "",
        *marks_table(marks),
        "",
        "## Against published limits",
        "",
        f"Equally spaced looks, one-sided 2.5%, as z-values. Sources: {sources}. The last column is the same limit "
        "from a slow calculation on a fine grid that shares no code with the library.",
        "",
        *table(
            ["source", "type", "look", "published", "here", "slowly"],
            [
                [r["source"], r["type"], f"{r['look']} of {r['looks']}", r["published"], r["ours"], r["slowly"]]
                for r in raw["published"]
            ],
        ),
        "",
        f"The library and the slow calculation differ by at most {largest:.0e} over 4 and 28 looks.",
        "",
        "No Python library is compared: `gsdesign` calls itself experimental and was not tried.",
        "",
    ]
    return "\n".join(lines), {"marks": marks, **raw}


# ---------------------------------------------------------------------- real customers
def run_hillstrom(a: argparse.Namespace) -> dict:
    (t,) = parts(hillstrom.splits, [None], [REPS], a)
    n = t[("tests",)]
    return {"tests": n, "rates": [[list(k), v / n] for k, v in t.items() if k != ("tests",)]}


def report_hillstrom(raw: dict) -> tuple[str, dict]:
    rates = {tuple(k): v for k, v in raw["rates"]}
    false = {k[1]: v for k, v in rates.items() if k[0] == "false"}
    most = max(false, key=false.get)
    marks = [
        mark(
            8,
            "Does it hold on real customers?",
            f"a false finding at any look in at most {pct(false[most], 2)} of {raw['tests']:,} random splits "
            "(mark: 5.7%)",
            false[most] <= 0.057,
            most,
        )
    ]
    lines = head(
        "Daily looks on real customers: Hillstrom",
        "hillstrom",
        "The customers of Hillstrom's e-mail test who got no e-mail (21,306), cut at random into two groups, again "
        "and again. They enter in a random order over 28 days, because the data do not say when each was assigned. "
        "Nobody was treated differently, so every finding is false. Each metric is judged as if it were the only "
        "primary one at 95%. This tests false findings only. Hillstrom is development data; earlier versions were "
        "tried on it.",
    )
    lines += ["## Pass mark", "", *marks_table(marks), "", "## Every metric", ""]
    rows = [[m, pct(v, 2), pct(rates["ordinary test", m])] for m, v in false.items()]
    lines += table(["metric", "a finding with `monitor`", "p < 0.05 on any of the 28 days"], rows)
    return "\n".join([*lines, ""]), {"marks": marks, **raw}


# ---------------------------------------------------------------------- the command
STEPS = {
    "arithmetic": (run_arithmetic, report_arithmetic),
    "simulation": (run_simulation, report_simulation),
    "planner": (run_planner, report_planner),
    "hillstrom": (run_hillstrom, report_hillstrom),
}


def parts(run, items: list, reps: list[int], a: argparse.Namespace) -> list:
    reps = [n // 50 if a.dev else n for n in reps]
    code = code_version("ab_tests", "running_tests")
    return in_parts(run, items, reps, DEV_SEED if a.dev else SEED, a.jobs, a.partial, code, a.share)


def one_share(text: str) -> tuple[int, int]:
    """K and N of a text "K/N", with K from 1 to N."""
    k, n = map(int, text.split("/"))
    if not 1 <= k <= n:
        raise ValueError(text)
    return k, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dev", action="store_true", help="few tests on development seeds; prints and writes nothing")
    ap.add_argument("--partial", type=Path, help="keep finished parts in this file, and continue from it")
    ap.add_argument("--share", type=one_share, help="K/N: only the K-th of N shares, K from 1 to N")
    a = ap.parse_args(argv)
    if a.share is not None and a.partial is None:
        ap.error("--share needs --partial")
    run, report = STEPS[a.step]
    text, summary = report(_plain(run(a)))  # as rounded in the record, so that both always agree
    if not a.dev:
        OUT.mkdir(parents=True, exist_ok=True)
        record = _plain({"version": cf.__version__, "seed": SEED, **summary})
        (OUT / f"{a.step}.json").write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
        (OUT / f"{a.step}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
