"""MLflow logging: results, coverage studies and benchmark runs round-trip (needs mlflow; skipped without it).

Each test uses its own SQLite tracking store and artifact folder under tmp_path.
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary

import causal_finder as cf
from causal_finder.agents import Bernoulli, HajekExposure
from causal_finder.discovery import PC, BootstrapEnsemble
from causal_finder.estimation import AIPW
from causal_finder.simulate.generators import linear_gaussian_scm, random_dag
from causal_finder.validate import coverage_study

mlflow = pytest.importorskip("mlflow")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("causal-finder-tests")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    while mlflow.active_run() is not None:
        mlflow.end_run()


def same(a, b):
    """Equal JSON-like values, with NaN equal to NaN."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def run_data(run_id):
    return mlflow.MlflowClient().get_run(run_id).data


@pytest.fixture(scope="module")
def aipw():
    ds = confounded_binary(1_000, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AIPW(n_folds=3, random_state=4).fit(ds.data).estimate(cf.ATE("t", "y"))


def test_effect_result_round_trips(aipw):
    rid = cf.tracking.log_result(aipw, run_name="aipw")
    assert mlflow.active_run() is None  # the run it started is ended
    assert same(cf.tracking.load_result(rid), json.loads(aipw.to_json()))
    d = run_data(rid)
    lo, hi = aipw.ci()
    assert d.metrics["estimate"] == pytest.approx(aipw.estimate)
    assert d.metrics["se"] == pytest.approx(aipw.uncertainty.se)
    assert (d.metrics["ci95_lower"], d.metrics["ci95_upper"]) == (pytest.approx(lo), pytest.approx(hi))
    assert d.metrics["diagnostics.n_fail"] == 0
    assert d.params["method"] == "AIPW" and d.params["query"] == "ATE"
    assert d.params["param.n_folds"] == "3" and d.params["random_state"] == "4"
    assert d.tags["causal_finder.result_type"] == "EffectResult"
    assert d.tags["causal_finder.version"] == cf.__version__
    # numeric diagnostic values, nested ones flattened with dots; names MLflow refuses are cleaned
    assert d.metrics["check.overlap.share_extreme"] == aipw.diagnostics["overlap"].value["share_extreme"]
    assert d.metrics["check.effective_sample_size.ess.1"] == pytest.approx(
        aipw.diagnostics["effective_sample_size"].value["ess"]["1"]
    )
    assert "check.nuisance_fit.outcome_r2_0_" in d.metrics


def test_several_results_share_an_active_run_by_key(aipw):
    dag = random_dag(4, 1.5, random_state=0)
    ds = cf.simulate.simulate(linear_gaussian_scm(dag, random_state=0), 800, random_state=1)
    graph = BootstrapEnsemble(PC(alpha=0.01), n_bootstrap=4, random_state=0).fit(ds.data).estimate()
    with mlflow.start_run() as run:
        a = cf.tracking.log_result(aipw, key="aipw")
        b = cf.tracking.log_result(graph, key="pc")
        assert mlflow.active_run() is not None  # not ended: the caller owns it
    assert a == b == run.info.run_id
    assert same(cf.tracking.load_result(a, "aipw"), json.loads(aipw.to_json()))
    loaded = cf.tracking.load_result(a, "pc")
    assert same(loaded, json.loads(graph.to_json())) and loaded["edge_confidence"]
    d = run_data(a)
    assert "aipw.estimate" in d.metrics and d.params["pc.method"] == "BootstrapEnsemble"
    assert d.tags["pc.causal_finder.result_type"] == "GraphResult"


def test_labelled_estimates_log_one_metric_per_label():
    adj = cf.agents.watts_strogatz(400, 4, 0.1, random_state=0)
    design = Bernoulli(n=400, p=0.5)
    rng = np.random.default_rng(0)
    t = np.asarray(design.draw(1).treatment)
    share = adj @ t / 4
    y = 1.0 * t + 2.0 * share + rng.normal(size=400)
    import pandas as pd

    data = cf.CausalData(pd.DataFrame({"t": t, "y": y}), treatment="t", outcome="y", network=adj)
    res = HajekExposure(design).fit(data).estimate(cf.NetworkEffects("t", "y", saturation=0.5, baseline=0.25))
    rid = cf.tracking.log_result(res)
    d = run_data(rid)
    for label in ("direct", "spillover", "total", "overall"):
        assert d.metrics[f"estimate.{label}"] == pytest.approx(res.estimate[label])
        assert d.metrics[f"se.{label}"] == pytest.approx(res.uncertainty.se[label])
    assert same(cf.tracking.load_result(rid), json.loads(res.to_json()))


def test_logging_into_a_finished_run_by_id(aipw):
    with mlflow.start_run() as run:
        pass
    rid = cf.tracking.log_result(aipw, run_id=run.info.run_id, key="later")
    assert rid == run.info.run_id and mlflow.active_run() is None
    assert "later.estimate" in run_data(rid).metrics
    with mlflow.start_run():
        with pytest.raises(ValueError, match="another MLflow run is active"):
            cf.tracking.log_result(aipw, run_id=rid)


def test_coverage_study_round_trips():
    study = coverage_study(
        lambda s: confounded_binary(400, s),
        lambda: AIPW(outcome_model="linear", propensity_model="linear", n_folds=2, random_state=0),
        cf.ATE("t", "y"),
        n_reps=5,
        seed=2,
        truth="sample",
    )
    rid = cf.tracking.log_coverage_study(study, key="aipw")
    back = cf.tracking.load_coverage_study(rid, "aipw")
    s = study.summary()
    assert back["summary"]["coverage"] == s["coverage"] and back["summary"]["band"] == list(s["band"])
    assert len(back["replicates"]) == 5 and back["query"] == "ATE"
    assert [r["estimate"] for r in back["replicates"]] == pytest.approx(study.frame["estimate"].tolist())
    d = run_data(rid)
    assert d.metrics["aipw.coverage"] == pytest.approx(s["coverage"]) and "aipw.band_lower" in d.metrics


def test_benchmark_files_round_trip():
    path = ROOT / "benchmarks" / "results" / "policy.json"
    rid = cf.tracking.log_benchmark(path, "policy", metrics={"mean_regret_free": 0.91})
    assert cf.tracking.load_benchmark(rid, "policy") == json.loads(path.read_text())
    d = run_data(rid)
    assert d.metrics["policy.mean_regret_free"] == pytest.approx(0.91)
    assert d.tags["causal_finder.benchmark.policy"] == "1"
    rid2 = cf.tracking.log_benchmark({"version": "x", "n": 3, "rows": [{"a": np.float64(1.5)}]}, "toy")
    assert cf.tracking.load_benchmark(rid2, "toy") == {"version": "x", "n": 3, "rows": [{"a": 1.5}]}
    assert run_data(rid2).metrics["toy.n"] == 3


def test_a_result_with_infinite_numbers_is_logged_as_valid_json():
    rng = np.random.default_rng(0)
    z = np.repeat([0, 1], 200)
    f = pd.DataFrame({"z": z, "t": z, "y": z + rng.normal(size=400)})  # everyone complied, so F is infinite
    r = cf.estimation.TwoStageLS("z").fit(cf.CausalData(f, treatment="t", outcome="y")).estimate()
    rid = cf.tracking.log_result(r)
    path = mlflow.artifacts.download_artifacts(f"runs:/{rid}/{cf.tracking.mlflow._artifact(None, 'result')}")
    json.loads(Path(path).read_text(), parse_constant=pytest.fail)
    assert run_data(rid).metrics["check.first_stage.F"] > 1e300
