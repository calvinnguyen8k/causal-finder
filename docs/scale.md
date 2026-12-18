# Running at scale: execution backends and MLflow tracking

Most of the time in causal-finder goes into independent fits: cross-fitting
folds, repeated cross-fitting, bootstrap resamples in discovery, refutation
refits and Monte Carlo replicates in coverage studies. All of these loops go
through one function, `cf.parallel_map`, and you choose once where they run.

```python
import causal_finder as cf
from causal_finder.estimation import AIPW
from causal_finder.validate import coverage_study

ds = cf.simulate.worlds.churn(n=5_000, random_state=0)
q = cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))

# the default: a plain loop in this process
res = AIPW(random_state=0).fit(ds.data).estimate(q)

# processes on this machine (joblib ships with scikit-learn)
with cf.parallel_backend("joblib", n_jobs=2):
    same = AIPW(random_state=0).fit(ds.data).estimate(q)
assert same.estimate == res.estimate

# a Spark cluster: the active SparkSession, or a new local one
# with cf.parallel_backend("spark"):
#     study = coverage_study(make_data, make_method, query, n_reps=1_000)
```

| Backend | Options | Use it for |
|---|---|---|
| `"sequential"` | none | the default; small data and debugging |
| `"joblib"` | `n_jobs` (-1 = all cores), `prefer="processes"` or `"threads"` | one machine, tasks that take a second or more |
| `"spark"` | `spark` (a session), `num_slices` | many heavy tasks: benchmarks, coverage studies, refits on large samples |

`cf.set_backend(...)` sets the backend until it is changed (it returns the
previous one); `cf.parallel_backend(...)` sets it inside a `with` block.
A `Backend` instance (`cf.JoblibBackend(4)`, `cf.SparkBackend(spark)`) can be
passed instead of a name.

## Same seeds, same results

A backend changes where the work runs, never the answer. Every random draw
a loop needs (fold assignments, bootstrap resamples, permutations, seeds of
the models) is made before the tasks are handed out, in the same order as a
sequential run. The tasks themselves are deterministic.

tests/test_parallel.py checks this. AIPW with repeated cross-fitting,
survival AIPW, a cross-fitted `FittedSCM`, the bootstrap ensemble, two
refuters and a coverage study give the same numbers (to 1e-10) under
sequential, joblib processes and joblib threads. A local Spark session gives
the same numbers again, in a separate CI job with Java 17.

## Notes

- **Nested loops run sequentially.** A task started by a backend sees the
  sequential backend, so a coverage study on Spark does not start joblib
  pools inside each replicate.
- **When it helps.** Parallel runs pay to start workers and to copy data to
  them. On a 4-core machine a 40-replicate AIPW coverage study (n = 5,000)
  took 18.0 s sequentially and 4.8 s with `n_jobs=4`. One AIPW fit on
  40,000 rows (five folds of fast boosted models) took 1.5 s either way, and
  2.1 s with threads.
- **Spark clusters.** The function and the items are broadcast once per job
  and each item is one Spark task. The executors need causal-finder (and
  anything your models or data functions import) installed. Functions
  defined in a notebook or inside another function are shipped with
  cloudpickle. Install the extra with `pip install "causal-finder[spark]"`;
  Spark 4 needs Java 17 or later.
- **Threads.** `prefer="threads"` avoids copying the data, but only helps
  when the models release the GIL for most of their work.
- **Your own loops.** `cf.parallel_map(fn, items)` runs any loop on the
  current backend. Draw random numbers before calling it, and pass them in
  the items.

## Tracking runs with MLflow

`cf.tracking` logs results, coverage studies and benchmark runs to MLflow
and reads them back. Install the extra with
`pip install "causal-finder[mlflow]"` (the MLflow client, with what it needs
for a local SQLite store; a full `mlflow` install works too).

```python
import mlflow

import causal_finder as cf
from causal_finder.estimation import AIPW, DRLearner

mlflow.set_tracking_uri("sqlite:///mlflow.db")  # or your tracking server
print(mlflow.set_experiment("churn-offers"))

ds = cf.simulate.worlds.churn(n=5_000, random_state=0)
q = cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))

with mlflow.start_run(run_name="offer effect"):
    for name, method in {"aipw": AIPW(random_state=0), "dr": DRLearner(random_state=0)}.items():
        cf.tracking.log_result(method.fit(ds.data).estimate(q), key=name)
    run_id = mlflow.active_run().info.run_id

record = cf.tracking.load_result(run_id, key="aipw")  # equal to result.to_dict()
```

What a result logs:

| MLflow | What |
|---|---|
| params | method, its settings (`param.*`), seed, rows, the query's fields (`query.*`) |
| metrics | `estimate`, `se`, `ci95_lower`, `ci95_upper` (one per label for a table of effects, such as `estimate.spillover`), every numeric diagnostic value (`check.overlap.share_extreme`, ...), `diagnostics.n_warn`, `diagnostics.n_fail`, `runtime_seconds` |
| tags | `causal_finder.result_type`, `causal_finder.worst_check`, `causal_finder.version` |
| artifact | `causal_finder/result[-key].json`: the whole `result.to_dict()` |

With `key`, every name is prefixed, so several results share one run.
Without an active run, `log_result` starts a run and ends it; with `run_id`
it logs into that run.

- `log_coverage_study(study)`: the summary (coverage, band, bias, RMSE, SE
  ratio, ...) as metrics and the replicates as an artifact;
  `load_coverage_study` reads them back.
- `log_benchmark(path_or_mapping, name, metrics=...)`: a benchmark's results,
  such as `benchmarks/results/policy.json`, as an artifact, with headline
  numbers you choose as metrics; `load_benchmark` reads it back.

tests/test_tracking.py checks every round trip against a local SQLite
store: the loaded records equal what was logged. MLflow sends usage
telemetry unless `MLFLOW_DISABLE_TELEMETRY=true` is set; the tests set it.
