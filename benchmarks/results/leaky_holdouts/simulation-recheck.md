# Worlds that missed a mark, tested again

causal-finder 0.3.1. Produced by `python benchmarks/leaky_holdouts/run.py simulation-recheck`, added after seeing [simulation.md](simulation.md). **The mark stays missed.** This only asks whether the miss was chance or a fault: 40,000 new tests from the same population of customers, by the same code.

| world | reported coverage | new coverage | reported "adds" | new "adds" |
|---|---|---|---|---|
| sure_things, leak none by random, response 1, undelivered none, 100,000 per arm | 93.2% | 95.14% ± 0.21 | 4.0% | 3.30% |

Without a leak the interval is an ordinary 95% interval. Over all 18 worlds and sizes without a leak, the reported run covered in 95.0% of tests on average.
