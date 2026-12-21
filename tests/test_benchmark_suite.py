"""The public benchmark suite (benchmarks/suite): frozen tasks, scoring against truth, adapters, leaderboard."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "suite"
sys.path.insert(0, str(SUITE))

from cfbench import SEEDS, SUITE_VERSION  # noqa: E402
from cfbench.leaderboard import paired, to_markdown, verdict  # noqa: E402
from cfbench.runner import run, run_unit, versions  # noqa: E402
from cfbench.scoring import CAMPAIGN_QUANTITIES, score  # noqa: E402
from cfbench.snapshot import FINGERPRINT_FORMAT, files, sha256  # noqa: E402
from cfbench.tasks import TASKS, make  # noqa: E402


@pytest.mark.parametrize("task", list(TASKS))
def test_tasks_still_make_the_frozen_data(task):
    """Two seeds per task against the committed fingerprints: a change to a simulator that alters a task's
    data or truth fails here, and has to become a new suite version."""
    manifest = json.loads((SUITE / f"manifest-{SUITE_VERSION}.json").read_text())
    assert manifest["suite_version"] == SUITE_VERSION
    for seed in SEEDS[:2]:
        got = files(make(task, seed), FINGERPRINT_FORMAT, compress=False)
        assert got, task
        for path, b in got.items():
            assert manifest["fingerprints"][path] == sha256(b), f"{path} changed"


def test_manifest_covers_every_task_and_seed():
    manifest = json.loads((SUITE / f"manifest-{SUITE_VERSION}.json").read_text())
    assert manifest["seeds"] == list(SEEDS)
    assert set(manifest["tasks"]) == set(TASKS)
    data = [p for p in manifest["sha256"] if p.endswith("data.csv.gz")]
    assert len(data) == len(TASKS) * len(SEEDS)
    assert set(manifest["sha256"]) == set(manifest["fingerprints"])


def test_snapshot_files_are_byte_for_byte_reproducible():
    a, b = files(make("ate-weak-overlap", 1000)), files(make("ate-weak-overlap", 1000))
    assert a == b
    assert a["ate-weak-overlap/seed-1000/data.csv.gz"][4:8] == b"\x00\x00\x00\x00"  # gzip mtime is 0


@pytest.mark.parametrize("task", list(TASKS))
def test_task_layout(task):
    td = make(task, 1000)
    f = td.frame
    assert td.task == task and td.family == TASKS[task].family
    if td.family != "discovery":
        assert {"t", "y", *td.covariates} <= set(f.columns)
        assert f[[*td.covariates, "t", "y"]].notna().all().all()
        assert set(np.unique(f["t"])) == set(range(len(td.arms)))
    if td.family in ("cate", "uplift"):
        assert len(td.truth["rows"]) == len(f)
        assert len(set(td.train) & set(td.test)) == 0
        assert len(td.test) == round(0.3 * len(f))
    else:
        assert len(td.train) == len(td.test) == len(f)  # nothing held out
    if td.family == "discovery":
        assert set(td.graph.nodes) == set(f.columns)


def test_scores_of_the_truth_are_perfect():
    td = make("ate-churn-confounded", 1000)
    a = td.truth["ate"]
    s = score({"estimate": a, "ci_low": a - 0.01, "ci_high": a + 0.01}, td)
    assert s["abs_error"] == 0 and s["covered"] == 1 and s["width"] == pytest.approx(0.02)
    s = score({"estimate": a + 0.1, "ci_low": a + 0.05, "ci_high": a + 0.15}, td)
    assert s["error"] == pytest.approx(0.1) and s["covered"] == 0

    td = make("ato-weak-overlap", 1000)
    s = score({"estimate": td.truth["ato"], "ci_low": td.truth["ato"] - 0.01, "ci_high": td.truth["ato"] + 0.01}, td)
    assert s["abs_error"] == 0 and s["covered"] == 1
    assert score({"estimate": td.truth["ate"]}, td)["abs_error"] > 0  # scored against the ATO, not the ATE

    td = make("cate-nbo-multiarm", 1000)
    rows = td.truth["rows"].iloc[td.test]
    true = rows[[f"cate_{a}" for a in td.arms[1:]]].to_numpy()
    s = score({"cate": true}, td)
    assert s["pehe"] == 0 and s["regret"] == pytest.approx(0) and s["spearman"] == pytest.approx(1)
    worse = score({"cate": true + np.random.default_rng(0).normal(0, 0.05, true.shape)}, td)
    assert worse["pehe"] > 0.04 and worse["regret"] > 0

    td = make("uplift-random-campaign", 1000)
    u = td.truth["rows"]["uplift"].to_numpy()[td.test]
    assert score({"uplift": u}, td)["qini_true"] == pytest.approx(1)
    assert score({"uplift": -u}, td)["qini_true"] < -0.5
    rand = [score({"uplift": np.random.default_rng(i).random(len(u))}, td)["qini_true"] for i in range(20)]
    assert abs(np.mean(rand)) < 0.05

    td = make("campaign-2x2-contaminated", 1000)
    rec = {}
    for q in CAMPAIGN_QUANTITIES:
        v = td.truth[q]
        rec.update({f"est_{q}": v, f"lo_{q}": v - 0.01, f"hi_{q}": v + 0.01})
    s = score(rec, td)
    assert all(s[f"abs_error_{q}"] == 0 and s[f"covered_{q}"] == 1 for q in CAMPAIGN_QUANTITIES)

    td = make("discovery-linear-gaussian", 1000)
    s = score({"graph": td.graph}, td)
    assert s["shd"] == 0 and s["adjacency_f1"] == 1


def test_v2_keeps_every_v1_task_unchanged():
    """Suite v2 adds a task; every v1 file is byte-for-byte the same, so v1 results stay comparable."""
    v1 = json.loads((SUITE / "manifest-v1.json").read_text())
    v2 = json.loads((SUITE / "manifest-v2.json").read_text())
    assert v1["sha256"].items() <= v2["sha256"].items()
    assert set(v2["tasks"]) - set(v1["tasks"]) == {"ato-weak-overlap"}


def test_ato_task_truth_matches_the_simulator():
    """The closed-form truth equals Truth.ate(population="overlap") (Monte Carlo propensity) and shares
    the data of ate-weak-overlap."""
    from cfbench.tasks import _weak_overlap_world

    import causal_finder as cf

    td = make("ato-weak-overlap", 1000)
    assert td.frame.equals(make("ate-weak-overlap", 1000).frame)
    ds = _weak_overlap_world(1000)[0]
    mc = ds.truth.ate(cf.ATE("t", "y", population="overlap"))
    assert abs(mc - td.truth["ato"]) < 2e-3
    assert abs(td.truth["ato"] - td.truth["ate"]) > 1e-3  # a different estimand


def test_scoring_rejects_malformed_records():
    td = make("cate-nbo-multiarm", 1000)
    with pytest.raises(ValueError, match="shape"):
        score({"cate": np.zeros((3, 3))}, td)
    td = make("ate-churn-confounded", 1000)
    with pytest.raises(ValueError, match="finite"):
        score({"estimate": float("nan")}, td)


def test_causal_finder_adapters_run_on_every_task():
    for task in TASKS:
        recs = run_unit(task, 1000, ("causal-finder",))
        assert recs, task
        bad = [(r["method"], r.get("error")) for r in recs if r["status"] != "ok"]
        assert not bad, bad
        primary = TASKS[task].primary
        assert all(r[primary] is not None for r in recs)


def test_a_failing_method_is_recorded_not_dropped(monkeypatch):
    from cfbench.adapters import cf

    def boom(td, seed):
        raise RuntimeError("deliberate")

    m = cf.METHODS[0]
    monkeypatch.setattr(cf, "METHODS", [type(m)(m.library, m.name, m.config, m.tasks, boom)])
    doc = run(["ate-churn-confounded"], SEEDS[:2], ["causal-finder"])
    assert [r["status"] for r in doc["results"]] == ["failed", "failed"]
    assert "deliberate" in doc["results"][0]["error"]
    md = to_markdown(doc)
    assert "2 seeds; `RuntimeError: deliberate`" in md


def test_paired_comparison_and_verdicts():
    rows = []
    rng = np.random.default_rng(1)
    for s in range(30):
        base = rng.normal(1, 0.2)
        rows += [
            {"task": "x", "seed": s, "method": "a", "status": "ok", "m": base},
            {"task": "x", "seed": s, "method": "b", "status": "ok", "m": base + 0.3 + rng.normal(0, 0.05)},
            {"task": "x", "seed": s, "method": "c", "status": "ok", "m": base + rng.normal(0, 0.05)},
        ]
    rows.append({"task": "x", "seed": 99, "method": "b", "status": "ok", "m": 0.0})  # unpaired: ignored
    df = pd.DataFrame(rows)
    b = paired(df, "x", "a", "b", "m")
    assert b["n"] == 30 and b["low"] > 0.25 and b["high"] < 0.35
    assert verdict(b, True, "A", "B") == "A better"
    assert verdict(b, False, "A", "B") == "B better"
    assert verdict(paired(df, "x", "a", "c", "m"), True, "A", "C") == "no detectable difference"
    assert verdict(paired(df, "x", "a", "missing", "m"), True, "A", "M") == "not enough paired runs"


def test_leaderboard_renders_every_task():
    doc = run(["uplift-random-campaign", "discovery-linear-nongaussian"], SEEDS[:2], ["causal-finder"])
    md = to_markdown(doc)
    assert "## `uplift-random-campaign`" in md and "## `discovery-linear-nongaussian`" in md
    assert "Paired by seed against **causal-finder DRLearner**" in md
    assert "OMP_NUM_THREADS" in md


def test_versions_always_name_causal_finder():
    # causal-finder makes the data, so a run of reference libraries only still records its version
    v = versions(["econml"])
    assert list(v)[:2] == ["causal-finder", "econml"]
    assert "scikit-learn" in v


@pytest.mark.reference
def test_reference_adapters_give_the_same_numbers_on_a_rerun():
    # a seeded rerun must reproduce every record (CausalML's DR learner draws its folds at random unless seeded)
    for module in ("econml", "causalml", "dowhy"):
        pytest.importorskip(module)
    libs = ("econml", "causalml", "dowhy")

    def records(task):
        return [{k: v for k, v in r.items() if k != "runtime"} for r in run_unit(task, 1001, libs)]

    for task in ("ate-churn-confounded", "cate-nbo-multiarm"):
        assert records(task) == records(task), task


@pytest.mark.reference
def test_reference_adapters_run_on_every_task():
    for module in ("econml", "causalml", "dowhy", "causallearn", "lingam"):
        pytest.importorskip(module)
    from cfbench.adapters import LIBRARIES

    for task in TASKS:
        recs = run_unit(task, 1000, tuple(lib for lib in LIBRARIES if lib != "causal-finder"))
        assert recs, task
        bad = [(r["method"], r.get("error")) for r in recs if r["status"] != "ok"]
        assert not bad, bad
