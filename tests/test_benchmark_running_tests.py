"""The benchmark of running tests (benchmarks/running_tests): scoring follows the truth, results follow the records."""

import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from ab_tests.run import in_parts  # noqa: E402
from ab_tests.simulation import harmful  # noqa: E402
from running_tests import arithmetic, planner, run, simulation  # noqa: E402

RESULTS = BENCHMARKS / "results" / "running_tests"


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_worlds_sit_exactly_at_the_limits():
    worlds = {w.name: w for w in simulation.worlds()}
    assert len(worlds) == len(simulation.worlds())
    at_margin = at_smallest = 0
    for w in worlds.values():
        truth = w.data(0).truth.table
        if w.group == "false":
            assert (truth["estimate"] == 0).all(), w.name
        for m in w.test.get("guardrails", ()):
            row = truth.loc[(m.name, "offer")]
            if row["estimate"] != 0:
                margin = m.margin if m.margin is not None else m.relative_margin * row["control_value"]
                assert abs(row["estimate"]) == pytest.approx(margin) and harmful(m, row), w.name
                at_margin += 1
        for m in w.test["primary"]:
            effect = truth.loc[(m.name, "offer" if "offer" in w.data(0).planned_shares else "a"), "estimate"]
            if m.smallest_effect is not None and effect > 0:
                assert effect == pytest.approx(m.smallest_effect), w.name
                at_smallest += 1
    assert at_margin == 4 and at_smallest == 3


def _count(task):
    index, _, first, tests = task
    return index, Counter({("tests",): tests, ("first seeds",): first})


def test_shares_for_several_computers_hold_the_whole_run(tmp_path):
    whole = in_parts(_count, ["a", "b"], [230, 120], 0, 1, None)
    files = []
    for k in (1, 2, 3):
        files.append(tmp_path / f"{k}.jsonl")
        with pytest.raises(SystemExit):
            in_parts(_count, ["a", "b"], [230, 120], 0, 1, files[-1], share=run.one_share(f"{k}/3"))
    lines = [line for f in files for line in f.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == len(set(lines)) == 8  # parts of 50 tests: 5 and 3
    (together := tmp_path / "all.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = together.read_text(encoding="utf-8")
    assert in_parts(_count, ["a", "b"], [230, 120], 0, 1, together) == whole
    assert together.read_text(encoding="utf-8") == before  # nothing was left to run
    for wrong in ("0/3", "4/3", "1/0", "3"):
        with pytest.raises(ValueError):
            run.one_share(wrong)


def test_every_kind_of_world_is_scored():
    worlds = simulation.worlds()
    picked = ("28 looks", "the same, no end", simulation.CHANGING.name, simulation.UNFINISHED.name)
    tallies = {w.name: simulation.run_tests((0, w, 0, 2))[1] for w in worlds if w.name in picked}
    assert all(t[("tests",)] == 2 for t in tallies.values()) and len(tallies) == 4
    assert {k[0] for k in tallies["28 looks"]} == {"tests", "false", "ordinary test", "covers", "any false"}
    decided = tallies["the same, no end"]
    assert sum(v for k, v in decided.items() if k[0] == "verdict") == 2
    assert {"harm holds", "wrong go", "given up"} <= {k[0] for k in decided}


def test_the_effect_so_far_follows_the_drift():
    """Rates triple over the days, and an effect in percent of them grows as they do."""
    w = next(w for w in simulation.worlds() if w.name.startswith("fees fall"))
    ds = w.data(0)
    big = simulation.World("", "", sim=dict(w.sim) | {"n": 400_000}).data(1).data.frame
    day = simulation.START + np.timedelta64(13, "D")
    early = big[big["entered"] <= day].groupby("variant")["converted"].mean()
    look = day + np.timedelta64(simulation.WAIT, "D")
    expected = ds.truth["converted", "offer"] * w.drift_until(look, simulation.CONVERTED)
    assert early["offer"] - early["control"] == pytest.approx(expected, abs=0.004)
    assert w.drift_until(simulation.START + np.timedelta64(34, "D"), simulation.CONVERTED) == 1
    assert w.drift_until(look, simulation.PER_TRANSACTION) == 1


def test_planner_cases_promise_what_is_simulated():
    cases = planner.cases()
    assert len(cases) == 8
    for case, promised in cases:
        assert all(0 < v < 1 for v in promised.values())
        if case.works:
            assert promised["power, one look"] == pytest.approx(0.8, abs=0.001)
    case, promised = cases[2]  # the fastest
    _, t = planner.run_tests((0, case, 0, 2))
    assert t[("tests",)] == 2 and {(name,) for name in promised} <= set(t)


def test_limits_match_published_ones_except_for_a_last_digit():
    rows = arithmetic.compare()
    differ = [r for r in rows["published"] if r["ours"] != r["published"]]
    assert [(r["published"], r["ours"]) for r in differ] == [("2.350030", "2.350036")]
    assert all(r["ours"] == r["slowly"] for r in rows["published"])
    assert max(r["difference"] for r in rows["slowly"]) < 2e-5


@pytest.mark.parametrize("step", ["arithmetic", "simulation", "planner", "hillstrom"])
def test_published_results_follow_from_the_records(step):
    record = json.loads((RESULTS / f"{step}.json").read_text(encoding="utf-8"))
    text, summary = run.STEPS[step][1]({k: v for k, v in record.items() if k not in ("version", "seed", "marks")})
    assert run._plain(summary["marks"]) == record["marks"]
    published = (RESULTS / f"{step}.md").read_text(encoding="utf-8")
    assert text.replace(run.cf.__version__, record["version"]) == published
