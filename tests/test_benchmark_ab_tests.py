"""The A/B test benchmark (benchmarks/ab_tests): scoring must follow the truth, and results must follow the records."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from ab_tests import planner, run, simulation  # noqa: E402

from causal_finder.experiments import Metric  # noqa: E402

RESULTS = BENCHMARKS / "results" / "ab_tests"


@pytest.fixture(autouse=True)
def _quiet():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_truth_of_findings_and_guardrails():
    up, down = Metric("y"), Metric("y", "lower")
    assert not simulation.false_finding(up, "improved", 0.1) and simulation.false_finding(up, "got worse", 0.1)
    assert simulation.false_finding(down, "improved", 0.1) and not simulation.false_finding(down, "got worse", 0.1)
    for finding in ("improved", "got worse"):
        assert simulation.false_finding(up, finding, 0.0)
    assert not simulation.false_finding(up, "unclear", 0.0)
    row = pd.Series({"control_value": 0.02, "estimate": 0.005})
    assert simulation.harmful(Metric("y", "lower", margin=0.005), row)
    assert simulation.harmful(Metric("y", "lower", relative_margin=0.25), row)
    assert not simulation.harmful(Metric("y", "lower", margin=0.006), row)
    assert not simulation.harmful(Metric("y", "higher", margin=0.001), row)


def test_guardrail_worlds_sit_exactly_at_the_margin():
    worlds = [w for w in simulation.worlds() if w.group == "guardrails"]
    assert len(worlds) >= 5
    for w in worlds:
        (m,), truth = w.guardrails, w.data(0).truth.table
        row = truth.loc[(m.name, "v1")]
        margin = m.margin if m.margin is not None else m.relative_margin * row["control_value"]
        harm = -row["estimate"] if m.better == "higher" else row["estimate"]
        assert harm == pytest.approx(margin) and simulation.harmful(m, row), w.name
        assert truth.loc[("converted", "v1"), "estimate"] > 0  # so that only the guardrail can stop it


def test_every_kind_of_world_is_scored():
    worlds = {w.name + w.group: w for w in simulation.worlds()}
    assert len(worlds) == len(simulation.worlds())
    w = next(w for w in worlds.values() if w.name == "harmful in 1 of 3 guardrails, 3 variants")
    _, t = simulation.run_tests((0, w, 0, 3))
    assert t[("tests",)] == 3
    assert sum(v for k, v in t.items() if k[0] == "verdict") == 9
    w = next(w for w in worlds.values() if w.name == "works in one region only")
    _, t = simulation.run_tests((0, w, 0, 3))
    covers = [v for k, v in t.items() if k[0] == "covers"]
    assert max(covers) == 3 and sum(covers) >= 0.8 * 3 * len(covers)
    assert ("false share, segments", "lin") in t


def test_order_level_z_matches_single_transactions():
    """The benchmark sees only each customer's total; the result must be that of a test on every single fee."""
    rng = np.random.default_rng(0)
    n = 1 + rng.poisson(2.0, 20_000)
    customer, group = np.repeat(np.arange(len(n)), n), np.arange(len(n)) % 2
    fee = rng.gamma(4.0, 1.0, len(customer)) * np.exp(0.5 * rng.standard_normal(len(n)))[customer]
    fee = fee * (1 + 0.02 * group[customer])
    frame = pd.DataFrame({"variant": np.where(group, "v1", "control"), "transactions": n})
    frame["fees"] = np.bincount(customer, fee)
    a, b = (fee[group[customer] == g] for g in (0, 1))
    z = (b.mean() - a.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    assert simulation.order_level_z(frame, "v1") == pytest.approx(z, rel=0.01)


def _count(task):
    index, item, seed, reps = task
    return index, Counter({("tests",): reps, ("seeds",): sum(range(seed, seed + reps)), ("never",): 0})


def _count_again(task):
    return _count(task)


def test_running_in_parts_continues_and_adds_up(tmp_path, monkeypatch):
    file = tmp_path / "parts.jsonl"
    whole = run.in_parts(_count, ["a", "b"], [120, 30], 10, 2, file)
    assert [t[("tests",)] for t in whole] == [120, 30] and ("never",) in whole[0]
    assert whole[0][("seeds",)] == sum(range(10, 130))
    lines = file.read_text().splitlines()
    file.write_text("\n".join(lines[:2]) + "\n")
    assert run.in_parts(_count, ["a", "b"], [120, 30], 10, 2, file) == whole
    assert len(file.read_text().splitlines()) == len(lines)
    monkeypatch.setattr(run, "PART", 100)  # parts of another size do not count as done
    assert run.in_parts(_count, ["a", "b"], [120, 30], 10, 2, file) == whole
    with pytest.raises(SystemExit, match="another step"):  # the same items and seeds, but not the same work
        run.in_parts(_count_again, ["a", "b"], [120, 30], 10, 2, file)
    monkeypatch.setattr(run, "code_version", lambda: "other")
    with pytest.raises(SystemExit, match="other code"):
        run.in_parts(_count, ["a", "b"], [120, 30], 10, 2, file)


def test_planner_plans_match_what_is_simulated():
    import causal_finder as cf

    history = cf.simulate.worlds.ab_test(n=50_000, random_state=1).data
    powers = {p.name: planner.predict(p, history) for p in planner.plans()}
    assert all(0 < v < 1 for v in powers.values())
    assert powers["complaints, harm above the margin"] < 0.025
    assert powers["fees per transaction +4%, 3 variants"] < powers["fees per transaction +4%"]


@pytest.mark.reference
def test_arithmetic_agrees():
    pytest.importorskip("statsmodels")
    pytest.importorskip("tea_tasting")
    from ab_tests import arithmetic

    assert max(d["difference"] for d in arithmetic.compare(0, 1)) < 1e-8


def test_a_missing_number_does_not_agree(monkeypatch):
    monkeypatch.setattr(run.arithmetic, "versions", lambda: "")  # the reference libraries may not be installed
    same = {"what": "x", "reference": "y", "difference": 1e-12}
    assert run.report_arithmetic({"differences": [same]})[1]["marks"][0]["passed"]
    assert not run.report_arithmetic({"differences": [same, same | {"difference": np.nan}]})[1]["marks"][0]["passed"]


@pytest.mark.parametrize("step", ["arithmetic", "simulation", "planner", "hillstrom"])
def test_published_results_follow_from_the_records(step):
    record = json.loads((RESULTS / f"{step}.json").read_text(encoding="utf-8"))
    text = (RESULTS / f"{step}.md").read_text(encoding="utf-8")
    assert record["seed"] == run.SEED
    for m in record["marks"]:
        assert f"| {m['mark']} | {m['question']} | {m['result']} | {'pass' if m['passed'] else '**miss**'} |" in text
    if step in ("simulation", "planner"):
        report = {"simulation": run.report_simulation, "planner": run.report_planner}[step]
        again = report({k: v for k, v in record.items() if k != "marks"})[1]
        assert [(m["mark"], m["passed"], m["result"]) for m in again["marks"]] == [
            (m["mark"], m["passed"], m["result"]) for m in record["marks"]
        ]
        tests = {w["tests"] for w in record.get("worlds", record.get("plans"))}
        assert max(tests) == run.REPS
    assert not re.search(r"\bnan\b", text)
