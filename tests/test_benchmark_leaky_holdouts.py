"""The leaked-holdout benchmark (benchmarks/leaky_holdouts): its shortcuts must not change what the library says."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from leaky_holdouts import engine, public, run, simulation  # noqa: E402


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
    for n in (6_000, 20_000):  # enough events: the counts do not know the few_events rule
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


# ---------------------------------------------------------------------- campaigns built from public data
def test_public_arm_uses_only_rows_whose_real_contact_matches():
    rng = np.random.default_rng(0)
    n = 40_000
    types = public.assign_types(n, 0.2, 0.1, np.ones(n), rng)
    assert [np.mean(types == t) for t in (public.LEAKS, public.NOT_REACHED)] == pytest.approx([0.2, 0.1], abs=0.01)
    treated = rng.integers(0, 2, n)
    # contact adds 0.3 for customers who follow the assignment and 0.5 for those who leak
    effect = np.array([0.3, 0.5, 0.4])
    y = (rng.random(n) < 0.2 + effect[types] * treated).astype(int)
    arm = public.arm_from_rows(y, treated, treated, types)
    assert arm.holdout[1].sum() == pytest.approx(np.mean(types == public.LEAKS))
    assert arm.campaign[0].sum() == pytest.approx(np.mean(types == public.NOT_REACHED))
    # the truth is the difference of row means, by hand
    share = {t: np.mean(types == t) for t in (public.FOLLOWS, public.LEAKS)}
    gain = {t: y[(types == t) & (treated == 1)].mean() - y[(types == t) & (treated == 0)].mean() for t in share}
    assert arm.rollout == pytest.approx(sum(share[t] * gain[t] for t in share))
    assert arm.itt == pytest.approx(share[public.FOLLOWS] * gain[public.FOLLOWS])
    assert arm.response == pytest.approx(gain[public.LEAKS] / gain[public.FOLLOWS])


def test_public_leak_can_be_aimed_and_keeps_its_rate():
    rng = np.random.default_rng(0)
    weight = np.linspace(0.1, 1.9, 50_000)
    leaked = public.assign_types(len(weight), 0.1, 0.0, weight, rng) == public.LEAKS
    assert leaked.mean() == pytest.approx(0.1, abs=0.006)
    assert leaked[25_000:].mean() > 2 * leaked[:25_000].mean()


def test_public_campaign_scores_customers_it_did_not_train_on():
    rng = np.random.default_rng(0)
    n = 30_000
    X, treated = rng.normal(size=(n, 2)), rng.integers(0, 2, n)
    y = (rng.random(n) < 0.2 + 0.4 * treated * (X[:, 0] > 0)).astype(int)  # only x0 > 0 gains
    campaign = public.PublicCampaign("made up", X, y, treated, treated, X[:, 1], seed=0)
    assert len(campaign.y) == pytest.approx(2 * n / 3, rel=0.02)
    for picked in campaign.picked.values():
        assert picked.sum() == len(campaign.y) // 2
    world = {"campaign": "made up", "model": "uplift", "leak": "15% / 5%", "who": "uplift", "undelivered": 0.1}
    public.use([campaign])
    (row,) = public.run_world((0, world, (20_000,), 200, 0))
    assert row["effects"]["model"] - row["effects"]["rule"] == pytest.approx(row["truth"])
    assert row["effects"]["model"] == pytest.approx(0.9 * 0.4, abs=0.03)
    assert row["effects"]["rule"] == pytest.approx(0.9 * 0.2, abs=0.03)
    assert row["readings"]["rollout"]["covers"] >= 0.93 and row["readings"]["rollout"]["adds"] > 0.95


def made_up_criteo(tmp_path, monkeypatch, exposed_controls=False) -> None:
    """A small file with Criteo's columns; the real one is opt-in and never used in tests."""
    from cfbench.real import data, sources

    rng = np.random.default_rng(0)
    n = 40_000
    df = pd.DataFrame(rng.normal(size=(n, 12)).round(3), columns=data.CRITEO_FEATURES)
    df["treatment"] = (np.arange(n) % 20 < 17).astype(int)
    df["conversion"] = 0
    df["exposure"] = ((rng.random(n) < 0.3) & (exposed_controls | (df["treatment"] == 1))).astype(int)
    df["visit"] = (rng.random(n) < 0.05 + 0.3 * df["exposure"]).astype(int)
    (tmp_path / "criteo").mkdir()
    df.to_csv(tmp_path / "criteo" / "criteo-research-uplift-v2.1.csv.gz", index=False)
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "CRITEO_ROWS", n)
    monkeypatch.setattr(data, "CRITEO_VISIT", round(df["visit"].mean(), 6))


def test_criteo_campaign_has_real_non_delivery(tmp_path, monkeypatch):
    made_up_criteo(tmp_path, monkeypatch)
    (campaign,) = public.criteo(0)
    world = {"model": "uplift", "leak": "5% / 15%", "who": "random", "undelivered": 0.0}
    arm = public.build_arms(campaign, world, np.random.default_rng(0))["model"]
    assert arm.campaign[1].sum() == pytest.approx(0.3, abs=0.02)  # few of those assigned were shown an ad
    assert arm.holdout[1].sum() == pytest.approx(0.15 * 0.3, abs=0.01)
    assert arm.rollout == pytest.approx(0.3 * 0.3, abs=0.02)


def test_criteo_loader_and_runner_refuse_misuse(tmp_path, monkeypatch, capsys):
    made_up_criteo(tmp_path, monkeypatch, exposed_controls=True)
    with pytest.raises(ValueError, match="exposed users in the control group"):
        public.criteo(0)
    with pytest.raises(SystemExit):  # no trial runs on the confirmation data
        run.main(["criteo", "--dev"])
    assert "run once" in capsys.readouterr().err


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
