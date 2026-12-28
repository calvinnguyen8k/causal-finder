# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Can the findings and verdicts of ``ABTest`` be trusted? (docs/design.md, Section 10.13)

    python benchmarks/ab_tests/run.py arithmetic              # against statsmodels and tea-tasting
    python benchmarks/ab_tests/run.py simulation [--jobs 4]   # about 3 hours on 4 cores
    python benchmarks/ab_tests/run.py planner [--jobs 4]      # does power() keep its promise?
    python benchmarks/ab_tests/run.py hillstrom [--jobs 4]    # after benchmarks/suite/fetch.py --sources hillstrom
    ... --dev            # few tests on development seeds; prints only
    ... --partial FILE   # keep finished parts in FILE, and skip those already there

A reported run uses 10,000 tests per world, plan or data set (2,000 in worlds
without a mark, 1,000 with boosted trees) and seeds from 10,000, and writes
``benchmarks/results/ab_tests/<step>.json`` and ``.md``. The pass marks were
fixed in Section 10.13.8 before the first reported run; a missed mark stays in
the results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]  # the library next to this file, not an installed one

import causal_finder as cf  # noqa: E402
from ab_tests import arithmetic, planner, public, simulation  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "ab_tests"
REPS, SEED, DEV_SEED = 10_000, 10_000, 0
PART = 50  # tests per task
ADJUST = {"None": "none", "lin": "lin", "cupac": "cupac"}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(str(c) for c in r) + " |" for r in rows
    ]


def mark(number: int, question: str, value: str, passed: bool, detail: str) -> dict:
    return {"mark": number, "question": question, "result": value, "passed": bool(passed), "detail": detail}


def marks_table(marks: list[dict]) -> list[str]:
    rows = [[m["mark"], m["question"], m["result"], "pass" if m["passed"] else "**miss**", m["detail"]] for m in marks]
    return table(["#", "question", "result", "", "where"], rows)


# ---------------------------------------------------------------------- running in parts
def code_version(*folders: str) -> str:
    """A fingerprint of the library and of the benchmark, so that parts of different versions never mix."""
    files = list((ROOT / "causal_finder").rglob("*.py"))
    for folder in folders or ("ab_tests",):
        files += (ROOT / "benchmarks" / folder).glob("*.py")
    digest = hashlib.sha256()
    for f in sorted(files):
        if f.name != "run.py":  # how results are shown does not change them
            digest.update(f.relative_to(ROOT).as_posix().encode() + f.read_bytes())
    return digest.hexdigest()[:16]


def in_parts(
    run,
    items: list,
    reps: list[int],
    seed: int,
    jobs: int,
    partial: Path | None,
    code: str | None = None,
    share: tuple[int, int] | None = None,
) -> list[Counter]:
    """``run((index, item, first seed, tests)) -> (index, Counter)`` over all tests; the sum per item.

    ``share=(k, n)``: only the ``k``-th of ``n`` equal shares of the work, for one of several computers. It fills
    ``partial`` and stops; the files of all shares, put together, then hold the whole run.
    """
    done, code, step = {}, code or code_version(), f"{run.__module__}.{run.__name__}"
    if partial is not None and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if (r["code"], r["step"]) != (code, step):
                raise SystemExit(f"{partial} was made by another step or other code; use another file or delete it")
            done[r["index"], r["seed"], r["tests"]] = Counter({tuple(k): v for k, v in r["tally"]})
    tasks = [
        (i, item, seed + s, min(PART, n - s))
        for i, (item, n) in enumerate(zip(items, reps, strict=True))
        for s in range(0, n, PART)
    ]
    if share is not None:
        tasks = tasks[share[0] - 1 :: share[1]]
    rest = [t for t in tasks if (t[0], *t[2:]) not in done]
    with Pool(jobs) as pool:
        for k, (index, first, tests, tally) in enumerate(pool.imap_unordered(_Part(run), rest), 1):
            done[index, first, tests] = tally
            if partial is not None:
                line = {
                    "code": code,
                    "step": step,
                    "index": index,
                    "seed": first,
                    "tests": tests,
                    "tally": [[k, _plain(v)] for k, v in tally.items()],
                }
                with partial.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(line) + "\n")
            if k % 200 == 0:
                print(f"{k} of {len(rest)} parts", file=sys.stderr, flush=True)
    if share is not None:
        raise SystemExit(0)
    totals = [Counter() for _ in items]
    for t in tasks:
        totals[t[0]].update(done[t[0], *t[2:]])  # unlike a sum of Counters, this keeps zeros
    return totals


class _Part:
    def __init__(self, run):
        self.run = run

    def __call__(self, task):
        index, tally = self.run(task)
        return index, *task[2:], tally


# ---------------------------------------------------------------------- simulation
def world_reps(world, dev: bool) -> int:
    reps = 1_000 if world.learner == "default" else 2_000 if world.group == "no mark" else REPS
    return reps // 50 if dev else reps


def run_simulation(jobs: int, seed: int, dev: bool, partial: Path | None) -> dict:
    worlds = simulation.worlds()
    tallies = in_parts(simulation.run_tests, worlds, [world_reps(w, dev) for w in worlds], seed, jobs, partial)
    rows = []
    for w, t in zip(worlds, tallies, strict=True):
        rates = [[list(map(str, k)), v / t[("tests",)]] for k, v in t.items() if k != ("tests",)]
        rows.append(
            {"world": w.name, "group": w.group, "per_group": w.per_group, "tests": t[("tests",)], "rates": rates}
        )
    return {"worlds": rows}


def coverage(worlds: list[dict]) -> pd.DataFrame:
    """One row per world, adjustment, metric and variant."""
    out = []
    for w in worlds:
        rates = {tuple(k): v for k, v in w["rates"]}
        for key, v in rates.items():
            if key[0] == "covers":
                _, a, metric, variant = key
                out.append(
                    {
                        "world": w["world"],
                        "group": w["group"],
                        "adjust": ADJUST[a],
                        "metric": metric,
                        "variant": variant,
                        "covers": v,
                        "lift covers": rates.get(("lift covers", a, metric, variant), 0.0),
                        "rare": rates.get(("rare", a, metric), 0.0) > 0.5,
                    }
                )
    return pd.DataFrame(out)


def rates_of(worlds: list[dict], name: str) -> pd.DataFrame:
    """One row per world and further key, such as the adjustment, for one kind of rate."""
    rows = []
    for w in worlds:
        for key, v in w["rates"]:
            if key[0] == name:
                place = ", ".join([w["world"], *(ADJUST.get(k, k) for k in key[1:])])
                rows.append({"world": w["world"], "group": w["group"], "key": key[1:], "place": place, "rate": v})
    return pd.DataFrame(rows, columns=["world", "group", "key", "place", "rate"])


def report_simulation(raw: dict) -> tuple[str, dict]:
    worlds = raw["worlds"]
    marked = [w for w in worlds if w["group"] != "no mark"]
    cov = coverage(worlds)
    fair = cov[(cov["group"] != "no mark") & ~cov["rare"]]
    both = fair.melt(["world", "adjust", "metric", "variant"], ["covers", "lift covers"], "what", "rate")
    low, high = both.loc[both["rate"].idxmin()], both.loc[both["rate"].idxmax()]

    def place(r) -> str:
        what = "lift of " if r["what"] == "lift covers" else ""
        return f"{pct(r['rate'])}: {what}{r['metric']}, {r['variant']}, adjust {r['adjust']}, in “{r['world']}”"

    primary = rates_of(marked, "any false primary")
    second, segments = rates_of(marked, "false share, secondary"), rates_of(marked, "false share, segments")
    shares = pd.concat([second, segments])
    harm = rates_of([w for w in marked if w["group"] == "guardrails"], "harm passes")
    go = rates_of(marked, "any wrong go")
    p, s, h, g = (d.loc[d["rate"].idxmax()] for d in (primary, shares, harm, go))
    marks = [
        mark(
            1,
            "Are the intervals right?",
            f"95% intervals cover in {pct(low['rate'])} to {pct(high['rate'])} of tests, over {len(both)} intervals "
            "(mark: 93.5% to 96.5%)",
            low["rate"] >= 0.935 and high["rate"] <= 0.965,
            f"{place(low)}; {place(high)}",
        ),
        mark(
            2,
            "Are false findings controlled?",
            f"any false primary finding in at most {pct(p['rate'])} of tests; false share of secondary and segment "
            f"findings at most {pct(s['rate'])} (mark: 5.7% each)",
            p["rate"] <= 0.057 and s["rate"] <= 0.057,
            f"{p['place']}; {s['place']}",
        ),
        mark(
            3,
            "Do guardrails stop harm?",
            f"a variant exactly at the margin holds in at most {pct(h['rate'])} of tests (mark: 3.0%)",
            h["rate"] <= 0.03,
            h["place"],
        ),
        mark(
            4,
            "Is the verdict safe?",
            f'any wrong "go" in at most {pct(g["rate"])} of tests (mark: 5%)',
            g["rate"] <= 0.05,
            g["place"],
        ),
    ]
    tests = sum(w["tests"] for w in worlds)
    lines = [
        "# A/B tests with known effects: simulation",
        "",
        f"causal-finder {cf.__version__}, {tests:,} simulated tests, {max(w['tests'] for w in worlds):,} per world "
        "with a mark. Produced by `python benchmarks/ab_tests/run.py simulation`. Design and pass marks: "
        "docs/design.md, Section 10.13, fixed before this run.",
        "",
        *([raw["note"], ""] if "note" in raw else []),
        "Every test is a simulated table of customers from `cf.simulate.worlds.ab_test`, whose true effects are known "
        "exactly, analysed by `ABTest`. All worlds are causal-finder's own simulations. They share their seeds, so "
        "chance moves similar worlds together.",
        "",
        "## Pass marks",
        "",
        *marks_table(marks),
        "",
        f"{int(cov.loc[cov['group'] != 'no mark', 'rare'].sum())} of {int((cov['group'] != 'no mark').sum())} metric "
        "rows are left out of mark 1 because `relative_error` warned in more than half of their tests. Marks 5 to 7: "
        "[planner](planner.md), [arithmetic](arithmetic.md), [Hillstrom](hillstrom.md).",
        "",
        "## Coverage of the 95% intervals",
        "",
        "Lowest and highest over metrics and variants. Rows with a `relative_error` warning are shown apart.",
        "",
    ]
    rows = []
    for (world, a), d in cov.groupby(["world", "adjust"], sort=False):
        cells = [
            f"{pct(x[c].min())} to {pct(x[c].max())}" if len(x) else ""
            for x in (d[~d["rare"]], d[d["rare"]])
            for c in ("covers", "lift covers")
        ]
        rows.append([world + (" (no mark)" if d["group"].iloc[0] == "no mark" else ""), a, *cells])
    lines += table(["world", "adjust", "difference", "lift", "difference, rare", "lift, rare"], rows)

    lines += [
        "",
        "## False findings",
        "",
        "Share of tests with any false primary finding; average false share. "
        "Settings with 0.0% throughout are left out.",
        "",
    ]
    rows = []
    for w in worlds:
        r = {tuple(k): v for k, v in w["rates"]}
        for a in ADJUST:
            if ("any false primary", a) in r:
                cells = [
                    r.get((n, a)) for n in ("any false primary", "false share, secondary", "false share, segments")
                ]
                shown = [pct(c) if c is not None else "" for c in cells]
                if set(shown) - {"0.0%", ""}:
                    rows.append([w["world"], ADJUST[a], *shown])
    lines += table(["world", "adjust", "any false primary", "secondary", "segments"], rows)

    lines += [
        "",
        "## Harmful variants",
        "",
        'A variant whose harm is exactly the margin. "No significant harm" is the habit of calling a guardrail safe '
        "when its ordinary test finds nothing.",
        "",
    ]
    habit = {
        (d["world"], tuple(d["key"])): d["rate"] for d in rates_of(marked, "no significant harm").to_dict("records")
    }
    rows = [
        [d["place"], pct(d["rate"]), pct(habit.get((d["world"], tuple(d["key"])), 0.0))]
        for d in rates_of(marked, "harm passes").to_dict("records")
    ]
    lines += table(["world, adjust, metric, variant", "guardrail holds", '"no significant harm"'], rows)

    lines += [
        "",
        "## Wrong decisions",
        "",
        'A "go" for any variant that improves no primary metric or harms a guardrail by its margin or more. By habit: '
        '"go" when any metric is better at p < 0.05 and no guardrail is worse at p < 0.05. '
        "Settings with 0.0% twice are left out.",
        "",
    ]
    naive = {
        (d["world"], tuple(d["key"])): d["rate"] for d in rates_of(worlds, "any wrong go, by habit").to_dict("records")
    }
    rows = [
        [
            d["place"],
            pct(d["rate"]),
            pct(naive[d["world"], tuple(d["key"])]) if (d["world"], tuple(d["key"])) in naive else "",
        ]
        for d in rates_of(worlds, "any wrong go").to_dict("records")
    ]
    lines += table(["world, adjust", "`ABTest` verdict", "by habit"], [r for r in rows if r[1:] != ["0.0%", "0.0%"]])

    lines += ["", "## Verdicts", "", "How often each variant got each verdict.", ""]
    v = rates_of([w for w in worlds if w["group"] == "verdict"], "verdict")
    rows = []
    for (world, variant), d in v.assign(variant=[k[1] for k in v["key"]]).groupby(["world", "variant"], sort=False):
        got = {k[2]: x for k, x in zip(d["key"], d["rate"], strict=True)}
        rows.append([world, variant, *(pct(got.get(x, 0.0)) for x in ("go", "no go", "cannot say", "do not use"))])
    lines += table(["world", "variant", "go", "no go", "cannot say", "do not use"], rows)

    alarm = rates_of(worlds, "order-level false alarm")
    looks = rates_of(worlds, "any wrong go, stopping at the first go")
    lines += [
        "",
        "## Two mistakes this avoids or cannot see",
        "",
        "- **Treating every transaction as independent** declares a difference in fees per transaction at 5% when "
        f"there is none in {pct(alarm['rate'].min())} to {pct(alarm['rate'].max())} of tests ({len(alarm)} cases).",
        '- **Looking at a running test ten times** and stopping at the first "go": a wrong "go" in '
        f"{pct(looks['rate'].max())} of tests of a variant without effect. `ABTest` is made for one analysis at the "
        "planned end, and cannot notice this.",
        "",
    ]
    return "\n".join(lines), {"marks": marks, **raw}


# ---------------------------------------------------------------------- the planner
def _plan_tests(task):
    index, reps, found = planner.run_tests(task)
    return index, Counter({("tests",): reps, ("found",): found})


def run_planner(jobs: int, seed: int, dev: bool, partial: Path | None) -> dict:
    plans = planner.plans()
    history = cf.simulate.worlds.ab_test(n=planner.HISTORY, random_state=planner.HISTORY_SEED).data
    predicted = [planner.predict(p, history) for p in plans]
    tallies = in_parts(_plan_tests, plans, [REPS // 50 if dev else REPS] * len(plans), seed, jobs, partial)
    rows = []
    for p, power, t in zip(plans, predicted, tallies, strict=True):
        n, rate = t[("tests",)], t[("found",)] / t[("tests",)]
        error = float(np.sqrt(power * (1 - power) / n))
        rows.append(
            {
                "plan": p.name,
                "per_group": p.per_group,
                "tests": n,
                "predicted": power,
                "simulated": rate,
                "mc_se": error,
            }
        )
    return {"plans": rows}


def report_planner(raw: dict) -> tuple[str, dict]:
    df = pd.DataFrame(raw["plans"])
    off = (df["simulated"] - df["predicted"]) / df["mc_se"]
    worst = df.loc[off.abs().idxmax()]
    marks = [
        mark(
            5,
            "Is the planner right?",
            f"simulated rate at most {off.abs().max():.1f} Monte Carlo errors from the predicted power, over {len(df)} "
            "plans (mark: at most 3)",
            off.abs().max() <= 3,
            f"furthest: {worst['plan']}, {pct(worst['predicted'])} predicted, {pct(worst['simulated'])} simulated",
        )
    ]
    rows = [
        [r["plan"], f"{r['per_group']:,}", pct(r["predicted"]), pct(r["simulated"]), f"{z:+.1f}"]
        for r, z in zip(raw["plans"], off, strict=True)
    ]
    lines = [
        "# Does the planner keep its promise for guardrails and ratios?",
        "",
        f"causal-finder {cf.__version__}, {df['tests'].max():,} tests per plan. Produced by "
        "`python benchmarks/ab_tests/run.py planner`. Design: docs/design.md, Section 10.13.",
        "",
        f"Each plan takes its baseline, spread and explained variance from {planner.HISTORY:,} simulated customers "
        "before the test (`CampaignPlan.from_history`). `power()` predicts how often the guardrail holds or the effect "
        "is found, and `ABTest` then analyses new customers, many times.",
        "",
        "## Pass mark",
        "",
        *marks_table(marks),
        "",
        "## Every plan",
        "",
        *table(["plan", "customers per group", "predicted", "simulated", "off by, Monte Carlo errors"], rows),
        "",
        "`power()` plans with one spread for both groups. In the plans with a fee effect every fee grows by 2% or 4%, "
        "and so does the spread in the variant's group, which makes the real test a little less sensitive than "
        "planned. Guardrail plans have no such effect on their metric or little of it.",
        "",
    ]
    return "\n".join(lines), {"marks": marks, **raw}


# ---------------------------------------------------------------------- against other libraries
def run_arithmetic(jobs: int, seed: int, dev: bool, partial: Path | None) -> dict:
    return {"differences": arithmetic.compare(seed, 3 if dev else 20)}


def report_arithmetic(raw: dict) -> tuple[str, dict]:
    df = pd.DataFrame(raw["differences"]).fillna({"difference": np.inf})  # a missing number does not agree
    worst = df.loc[df["difference"].idxmax()]
    marks = [
        mark(
            6,
            "Does the arithmetic agree?",
            f"largest relative difference {worst['difference']:.1e} over {len(df)} comparisons (mark: 1e-8)",
            worst["difference"] <= 1e-8,
            f"{worst['what']}, against {worst['reference']}",
        )
    ]
    rows = [
        [what, ref, len(d), f"{d['difference'].max():.1e}"]
        for (what, ref), d in df.groupby(["what", "reference"], sort=False)
    ]
    lines = [
        "# Does the arithmetic agree with other libraries?",
        "",
        f"causal-finder {cf.__version__}, {arithmetic.versions()}. Produced by "
        "`python benchmarks/ab_tests/run.py arithmetic`. Design: docs/design.md, Section 10.13.",
        "",
        "## Pass mark",
        "",
        *marks_table(marks),
        "",
        "## Every comparison",
        "",
        *table(["what", "against", "numbers compared", "largest relative difference"], rows),
        "",
        "P-values of `ABTest` are not in this table: a finding has to pass both Welch's and Student's t test, which no "
        "reference library does in one step. `tests/test_ab.py` compares them with scipy.",
        "",
    ]
    return "\n".join(lines), {"marks": marks, "largest": df.groupby("what")["difference"].max().to_dict()}


# ---------------------------------------------------------------------- real customers
def _splits(task):
    index, _, seed, reps = task
    found = public.splits((seed, reps))
    return index, Counter({("tests",): reps} | {("found", k): v for k, v in found.items()})


def run_hillstrom(jobs: int, seed: int, dev: bool, partial: Path | None) -> dict:
    (t,) = in_parts(_splits, [None], [REPS // 20 if dev else REPS], seed, jobs, partial)
    n = t[("tests",)]
    return {"tests": n, "false_differences": {k[1]: v / n for k, v in t.items() if k[0] == "found"}}


def report_hillstrom(raw: dict) -> tuple[str, dict]:
    rates = raw["false_differences"]
    asked = {m.name: rates[m.name] for m in public.SPLIT_METRICS}
    marks = [
        mark(
            7,
            "Does it hold on real customers?",
            f"a false difference in {pct(min(asked.values()))} to {pct(max(asked.values()))} of {raw['tests']:,} "
            "random splits (mark: 4% to 6%)",
            min(asked.values()) >= 0.04 and max(asked.values()) <= 0.06,
            ", ".join(f"{k} {pct(v)}" for k, v in asked.items()),
        )
    ]
    res = public.example()
    t = res.table()
    rows = [
        [m, v, r["role"], f"{r['estimate']:+.4f}", f"{r['ci_low']:+.4f} to {r['ci_high']:+.4f}", r["finding"]]
        for (m, v), r in t.iterrows()
    ]
    verdict = [[v, *r] for v, r in res.verdict().iterrows()]
    lines = [
        "# A/B tests on real customers: Hillstrom",
        "",
        f"causal-finder {cf.__version__}. Produced by `python benchmarks/ab_tests/run.py hillstrom`. Design: "
        "docs/design.md, Section 10.13.",
        "",
        "Hillstrom's e-mail test: 64,000 customers of a clothing shop, 2008, in three groups at random (no e-mail, a "
        "men's or a women's e-mail). Outcomes: a visit and spend within two weeks.",
        "",
        "## Pass mark",
        "",
        *marks_table(marks),
        "",
        "Only the customers without an e-mail, cut into two random halves, again and again. Nobody was treated "
        "differently, so every difference at 5% is false. This tests false findings only: no real test comes with a "
        "known true effect. Hillstrom is development data; earlier versions were tried on it.",
        "",
        "## The real test",
        "",
        "The three groups as they were. Primary metric: visits. Guardrail: spend per customer may fall by at most 10% "
        "of the control's.",
        "",
        *table(["variant", "verdict", "why"], verdict),
        "",
        *table(["metric", "variant", "role", "difference", "95% interval", "finding"], rows),
        "",
    ]
    return "\n".join(lines), {"marks": marks, **raw, "verdicts": res.verdict()["verdict"].to_dict()}


STEPS = {
    "arithmetic": (run_arithmetic, report_arithmetic),
    "simulation": (run_simulation, report_simulation),
    "planner": (run_planner, report_planner),
    "hillstrom": (run_hillstrom, report_hillstrom),
}


def _plain(x):
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dev", action="store_true", help="few tests on development seeds; prints and writes nothing")
    ap.add_argument("--partial", type=Path, help="keep finished parts in this file, and continue from it")
    a = ap.parse_args(argv)
    run, report = STEPS[a.step]
    seed = DEV_SEED if a.dev else SEED
    text, summary = report(run(a.jobs, seed, a.dev, a.partial))
    if not a.dev:
        OUT.mkdir(parents=True, exist_ok=True)
        record = _plain({"version": cf.__version__, "seed": seed, **summary})
        (OUT / f"{a.step}.json").write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
        (OUT / f"{a.step}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
