# Running at scale: execution backends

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
