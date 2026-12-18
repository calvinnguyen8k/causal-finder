# `causal_finder.tracking`: log results to MLflow and read them back

MLflow is optional:

```bash
pip install "causal-finder[mlflow]"     # mlflow-skinny plus a local SQLite store
```

It is imported only when a function here is called.

| Function | Logs / reads |
|---|---|
| [`log_result`, `load_result`](#log_result-and-load_result) | any result: estimate, interval, diagnostics, assumptions, provenance |
| [`log_coverage_study`, `load_coverage_study`](#log_coverage_study-and-load_coverage_study) | a `cf.validate.CoverageStudy`: summary as metrics, replicates as a table |
| [`log_benchmark`, `load_benchmark`](#log_benchmark-and-load_benchmark) | a benchmark's results (a dict or a JSON file) |

Each `log_*` function uses the active MLflow run, or starts one (with
`run_name=` and `experiment=`) and ends it afterwards; `run_id=` adds to an
existing run. Several results can share a run under different `key`s.

The examples below run in CI (in a temporary folder) when the `mlflow` extra
is installed.

```python
import mlflow

import causal_finder as cf
from causal_finder.estimation import AIPW, DRLearner

mlflow.set_tracking_uri("sqlite:///mlflow.db")     # or your tracking server
print(mlflow.set_experiment("churn-offers"))

ds = cf.simulate.worlds.churn(n=2_000, random_state=0)
q = cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))
```

## log_result and load_result

`log_result` stores `result.to_dict()` as a run artifact and also logs what
MLflow can search and plot:

- **params:** the method, its settings, the seed and the query's fields;
- **metrics:** the estimate, its standard error and 95% interval, each
  numeric diagnostic value, and the number of warnings and failures;
- **tags:** the result type, the worst diagnostic and the library version.

```python
import causal_finder as cf
import mlflow
from causal_finder.estimation import AIPW, DRLearner

with mlflow.start_run(run_name="offer effect"):
    for name, method in {"aipw": AIPW(random_state=0), "dr": DRLearner(random_state=0)}.items():
        cf.tracking.log_result(method.fit(ds.data).estimate(q), key=name)
    run_id = mlflow.active_run().info.run_id

record = cf.tracking.load_result(run_id, key="aipw")    # equal to the result's to_dict()
print(record["estimate"])
```

## log_coverage_study and load_coverage_study

```python
import causal_finder as cf

study = cf.validate.coverage_study(
    make_data=lambda seed: cf.simulate.worlds.churn(n=1_000, randomized=True, random_state=seed),
    make_method=lambda: cf.estimation.DifferenceInMeans(),
    query=q,
    n_reps=10,
)
study_run = cf.tracking.log_coverage_study(study, run_name="dim coverage")
print(cf.tracking.load_coverage_study(study_run)["summary"])       # also "level", "query", "replicates"
```

## log_benchmark and load_benchmark

Logs a JSON-like mapping, or the path of a JSON file such as
`benchmarks/results/policy.json`, as an artifact. Numeric top-level entries
become metrics; pass headline numbers with `metrics=`.

```python
import causal_finder as cf

bench_run = cf.tracking.log_benchmark({"shd": 2.0, "runtime_s": 1.3, "grid": {"n": [500, 2000]}},
                                      name="discovery-small", metrics={"f1": 0.9})
print(cf.tracking.load_benchmark(bench_run, name="discovery-small"))
```

For running many fits in parallel (joblib or Spark) see
[core: parallel execution](../core/README.md#parallel-execution) and
[docs/scale.md](../../docs/scale.md).
