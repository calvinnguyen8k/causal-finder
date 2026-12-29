# Benchmarks and evidence

How do we know that the methods give right answers? Three kinds of tests, and all of
their results are public.

1. **Known answers.** Every method is run on simulated data where the truth is known.
2. **Reference libraries.** Where an established library has the same method, both
   get the same data and the results are compared.
3. **Real data.** Public datasets where the answer is known from an experiment.

## Main results

| Claim | Result | Source |
|---|---|---|
| Intervals mean what they say | 95% intervals contained the truth as often as they should in all 19 setups tested | [coverage](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/estimation_coverage.md) |
| Contacted holdouts do not create false winners | a model that adds nothing was called a winner in at most 3.1% of tests, as long as contacted holdouts responded at most twice as strongly as others. One of seven pass marks was missed narrowly | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/simulation.md), [Hillstrom](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/hillstrom.md), [Criteo](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/criteo.md) |
| A/B verdicts rarely approve a harmful or useless variant | a wrong "go" in at most 2.5% of simulated tests. The planner promised up to 1.8 points too much power for ratio metrics | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/simulation.md), [planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/planner.md) |
| Looking every day does not add false winners | a finding without an effect in at most 5.6% of tests, against 18% to 41% for the common habit of looking every day at p < 0.05. The planner missed its mark by up to 2.3 points | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/simulation.md), [planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/planner.md) |
| Average effects match the leading libraries | no detectable difference from EconML or DoWhy on the confounded churn task | [leaderboard](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md) |
| Uplift ranking is strong on simulated offers | Qini against the truth of 0.99, against 0.80 to 0.94 for EconML and CausalML. No detectable difference on the real Hillstrom e-mail test | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md), [real](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/r1/LEADERBOARD.md) |
| Past data can come close to an experiment, but not always | on LaLonde's job-training data, $139 from the experiment's $1,794 with one control group, and $2,150 too high with another in which the groups barely overlap. The overlap check warned both times | [real data](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/r1/LEADERBOARD.md) |

## Read this with care

- The simulated tasks are causal-finder's own worlds, so they show how methods behave *there*. They are
  not proof about your data.
- "No detectable difference" is meant literally. causal-finder does not claim to be more accurate than established
  libraries in general.
- When treated and untreated customers barely overlap, the default AIPW had a larger error (0.085) than
  CausalML's X-learner (0.046) on our task.

## Where to find more

- Each guide has a section on how its methods were tested, for example
  [estimation](../estimation.md#coverage) and [experiments](../experiments.md#validation).
- The [benchmark suite](https://github.com/calvinnguyen8k/causal-finder/tree/main/benchmarks/suite) runs on your
  machine, and its data is archived on
  [Zenodo](https://doi.org/10.5281/zenodo.25481018).
