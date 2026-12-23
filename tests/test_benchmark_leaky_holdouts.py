"""The leaked-holdout benchmark (benchmarks/leaky_holdouts): its shortcuts must not change what the library says."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from leaky_holdouts import engine, simulation  # noqa: E402


def known_arm(response: float, leak: float = 0.1, delivered: float = 0.8) -> engine.Arm:
    """Base rate 5%, contact adds 4 points for the customers who follow the assignment, 4 x response for the leaked."""
    base, effect = 0.05, 0.04
    follows, missed = delivered - leak, 1 - delivered

    def cell(p):
        return np.array([1 - p, p])

    leaked, reached, alone = cell(base + effect * response), cell(base + effect), cell(base)
    campaign = np.array([missed * alone, follows * reached + leak * leaked])
    holdout = np.array([(missed + follows) * alone, leak * leaked])
    return engine.Arm(campaign, holdout, rollout=follows * effect + leak * effect * response)


@pytest.mark.parametrize("stated", [None, {"holdout": {"missed": (0.0, 0.3)}}])
def test_counts_give_the_same_answer_as_the_full_estimator(stated):
    arms = {"rule": known_arm(1.0), "model": known_arm(2.0, leak=0.15)}
    rng = np.random.default_rng(0)
    for n in (3_000, 20_000):
        tests = {a: engine.draw(arms[a], n, 0.2, 1, rng)[0] for a in engine.ARMS}
        engine.check_against_estimator(tests, contact_errors=stated)


def test_the_check_notices_a_different_answer():
    arms = {"rule": known_arm(1.0), "model": known_arm(1.0)}
    tests = {a: engine.draw(arms[a], 5_000, 0.2, 1, np.random.default_rng(0))[0] for a in engine.ARMS}
    right, real = engine.read(tests), engine.read
    wrong = right | {"rollout": tuple(v + 1e-6 for v in right["rollout"])}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(engine, "read", lambda *a: wrong)
        with pytest.raises(AssertionError):
            engine.check_against_estimator(tests)
    assert engine.read is real


@pytest.mark.parametrize("response", [0.0, 1.0, 2.0])
def test_known_arm_and_its_response(response):
    arm = known_arm(response)
    assert arm.response == pytest.approx(response)
    assert arm.itt == pytest.approx(0.7 * 0.04)
    np.testing.assert_allclose(arm.cells(0.2).sum(), 1)


def test_simulated_world_matches_its_truth():
    world = {"part": "main", "model": "responders", "leak": "15% / 5%", "undelivered": "10% / 30%"}
    arms = simulation.population(world | {"who": "random", "response": 1.0}, seed=0)
    assert arms["rule"].holdout[1].sum() == pytest.approx(0.15, abs=0.01)
    assert arms["model"].campaign[1].sum() == pytest.approx(0.7, abs=0.02)
    for a in engine.ARMS:
        assert arms[a].rollout > arms[a].itt
        assert arms[a].response == pytest.approx(1.0, abs=0.15)
    truth, scores, _ = engine.score(arms, 100_000, 0.2, 200, np.random.default_rng(0))
    assert truth == pytest.approx(arms["model"].rollout - arms["rule"].rollout)
    assert scores["rollout"]["covers"] >= 0.93
    assert scores["rollout"]["mean"] == pytest.approx(truth, abs=0.002)


def test_committed_results_are_a_full_run_on_reported_seeds():
    for path in (BENCHMARKS / "results" / "leaky_holdouts").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "marks" not in record:  # a recheck of missed worlds: more tests, and it sets no mark
            assert record["seed"] >= 20_000
            continue
        assert record["reps"] == 2_000 and record["seed"] == 10_000, path.name
        text = path.with_suffix(".md").read_text(encoding="utf-8")
        for m in record["marks"]:
            assert m["result"] in text
            assert m["passed"] or "**miss**" in text
