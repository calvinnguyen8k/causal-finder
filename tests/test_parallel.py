"""Execution backends: same results on every backend for the same seeds.

- parallel_map keeps item order; the context manager restores the previous backend; tasks run their inner
  loops sequentially (no nested parallelism).
- Cross-fitted estimators (AIPW, survival AIPW, FittedSCM), the bootstrap ensemble, refuters and coverage
  studies give identical numbers under sequential and joblib (processes and threads) runs.
- Spark (local mode, needs pyspark and Java): the same numbers again (marked "spark").
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from estimation_worlds import confounded_binary

import causal_finder as cf
from causal_finder.core.parallel import _BACKENDS
from causal_finder.discovery import PC, BootstrapEnsemble
from causal_finder.estimation import AIPW
from causal_finder.estimation.survival import SurvivalAIPW
from causal_finder.simulate.generators import linear_gaussian_scm, random_dag
from causal_finder.simulate.mechanisms import Gaussian, Linear
from causal_finder.validate import coverage_study, placebo_treatment, random_common_cause


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _square(x):
    return x * x


def _inner_backend(_):
    return cf.get_backend().name


# --------------------------------------------------------------------------- the API
@pytest.mark.parametrize("backend", [cf.SequentialBackend(), cf.JoblibBackend(2), cf.JoblibBackend(2, "threads")])
def test_parallel_map_keeps_order(backend):
    items = list(range(23))[::-1]
    assert cf.parallel_map(_square, items, backend) == [x * x for x in items]
    assert cf.parallel_map(_square, [], backend) == []


def test_context_manager_and_set_backend_restore():
    assert cf.get_backend().name == "sequential"
    with cf.parallel_backend("joblib", n_jobs=2) as b:
        assert cf.get_backend() is b and b.n_jobs == 2
        with cf.parallel_backend("sequential"):
            assert cf.get_backend().name == "sequential"
        assert cf.get_backend() is b
    assert cf.get_backend().name == "sequential"
    previous = cf.set_backend("joblib", n_jobs=3)
    try:
        assert previous.name == "sequential" and cf.get_backend().n_jobs == 3
    finally:
        cf.set_backend(previous)
    assert cf.get_backend().name == "sequential"


def test_bad_backends_are_refused():
    with pytest.raises(ValueError, match="backend is one of"):
        cf.parallel_map(_square, [1], "dask")
    with pytest.raises(ValueError, match="prefer"):
        cf.JoblibBackend(prefer="gpu")
    with pytest.raises(ValueError, match="n_jobs"):
        cf.JoblibBackend(n_jobs=0)
    with pytest.raises(TypeError, match="constructor"):
        with cf.parallel_backend(cf.JoblibBackend(), n_jobs=2):
            pass
    assert set(_BACKENDS) == {"sequential", "joblib", "spark"}


@pytest.mark.parametrize("prefer", ["processes", "threads"])
def test_tasks_run_their_inner_loops_sequentially(prefer):
    with cf.parallel_backend("joblib", n_jobs=2, prefer=prefer):
        assert cf.parallel_map(_inner_backend, range(4)) == ["sequential"] * 4


# --------------------------------------------------------------------------- same numbers on every backend
LOCAL = {
    "joblib-processes": lambda: cf.JoblibBackend(n_jobs=2),
    "joblib-threads": lambda: cf.JoblibBackend(n_jobs=2, prefer="threads"),
}


def _aipw():
    ds = confounded_binary(1_500, 3)
    res = AIPW(n_folds=4, n_rep=2, random_state=5).fit(ds.data).estimate(cf.ATE("t", "y"))
    return np.array([res.estimate, res.uncertainty.se])


def _survival():
    ds = cf.simulate.worlds.churn(n=3_000, random_state=2)
    q = cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0, measure="risk")
    res = SurvivalAIPW(random_state=0).fit(ds.data).estimate(q)
    return np.array([res.estimate, res.uncertainty.se])


def _scm():
    scm = cf.simulate.SCM(
        {"z": Linear(), "x": Linear({"z": 1.0}), "y": Linear({"x": 1.5, "z": -1.0}, noise=Gaussian(0.5))}
    )
    ds = cf.simulate.simulate(scm, 800, random_state=1)
    m = cf.counterfactual.FittedSCM(ds.graph, mechanisms="boosting", n_folds=3, random_state=0).fit(ds.data)
    return m.estimate(cf.Counterfactual(do={"x": 1.0}, outcome="y", units=list(range(50)))).estimate.to_numpy()


def _bootstrap():
    dag = random_dag(5, 2.0, random_state=3)
    ds = cf.simulate.simulate(linear_gaussian_scm(dag, random_state=3), 1_000, random_state=4)
    table = BootstrapEnsemble(PC(alpha=0.01), n_bootstrap=8, random_state=0).fit(ds.data).edge_frequencies_
    return table.sort_values(list(table.columns)).reset_index(drop=True)


def _refuters():
    ds = confounded_binary(800, 2)
    est = AIPW(outcome_model="linear", propensity_model="linear", n_folds=2, random_state=0)
    a = placebo_treatment(est, ds.data, n_sims=4, random_state=1).estimates
    b = random_common_cause(est, ds.data, n_sims=3, random_state=2).estimates
    return np.concatenate([a, b])


def _coverage():
    study = coverage_study(
        lambda s: confounded_binary(500, s),
        lambda: AIPW(outcome_model="linear", propensity_model="linear", n_folds=2, random_state=0),
        cf.ATE("t", "y"),
        n_reps=6,
        seed=3,
        truth="sample",
    )
    return study.frame.drop(columns=[c for c in study.frame if c.startswith("seconds") or c == "time"])


WORK = {
    "aipw": _aipw,
    "survival": _survival,
    "fitted_scm": _scm,
    "bootstrap": _bootstrap,
    "refuters": _refuters,
    "coverage": _coverage,
}


def _same(a, b):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-12)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


@pytest.fixture(scope="module")
def sequential_results():
    return {k: f() for k, f in WORK.items()}


@pytest.mark.parametrize("backend", list(LOCAL))
@pytest.mark.parametrize("work", list(WORK))
def test_local_backends_give_the_sequential_results(work, backend, sequential_results):
    with cf.parallel_backend(LOCAL[backend]()):
        _same(WORK[work](), sequential_results[work])


# --------------------------------------------------------------------------- spark
@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")
    session = (
        pyspark.sql.SparkSession.builder.master("local[2]")
        .appName("causal-finder-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    # test helpers are pickled by reference, so the Python workers need this module too
    for name in ("estimation_worlds.py", "test_parallel.py"):
        session.sparkContext.addPyFile(str(Path(__file__).with_name(name)))
    yield session
    session.stop()


@pytest.mark.spark
def test_spark_parallel_map_and_inner_loops(spark):
    b = cf.SparkBackend(spark)
    items = list(range(17))[::-1]
    assert cf.parallel_map(_square, items, b) == [x * x for x in items]
    assert cf.parallel_map(_inner_backend, range(3), b) == ["sequential"] * 3
    assert cf.parallel_map(_square, [], b) == []


@pytest.mark.spark
@pytest.mark.parametrize("work", ["aipw", "bootstrap", "refuters", "coverage"])
def test_spark_gives_the_sequential_results(work, spark, sequential_results):
    with cf.parallel_backend("spark", spark=spark):
        _same(WORK[work](), sequential_results[work])
