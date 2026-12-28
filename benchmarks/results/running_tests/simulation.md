# Running A/B tests with known effects: simulation

causal-finder 0.5.0. Produced by `python benchmarks/running_tests/run.py simulation`. Design and pass marks: docs/design.md, Section 10.14, fixed before this run.

154,000 simulated tests, 10,000 per world with a mark. Every test is a table of customers from `cf.simulate.worlds.ab_test`, whose true effects are known, with 2,000 customers per group unless it says otherwise. They enter over 28 or 56 days, an outcome is final after 7 days, and `ABTest.monitor` looks every day. With drift, all rates and transactions triple from the first to the last day. The worlds share their seeds, so chance moves similar worlds together.

In worlds with three metrics each is judged as if it were the only primary metric at 95%. In the world with two variants and two metrics, any false finding counts.

## Pass marks

| # | question | result |  | where |
|---|---|---|---|---|
| 1 | Are false winners controlled with daily looks? | a false primary finding at any look in at most 5.64% of tests (mark: 5.7%) | pass | 28 looks, drift, 100 branches per group, fees / transactions, offer |
| 2 | Do guardrails stop harm? | a variant exactly at the margin holds at any look in at most 2.55% of tests (mark: 3.0%) | pass | fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect, fees / transactions, offer |
| 3 | Is the decision safe? | a wrong "go" in at most 2.29% of tests (mark: 5%) | pass | fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect, offer |
| 4 | Is "too small" safe? | an effect of exactly the smallest one worth having is given up in at most 2.44% of tests (mark: 3.0%) | pass | fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect, transactions, offer |
| 5 | Do the intervals hold when the test stops? | they contain the true effect in at least 94.36% of tests (mark: 94.3%) | pass | 28 looks, drift, 100 branches per group, fees / transactions, offer |

Marks 5 (also) and 6: [planner](planner.md). Mark 7: [arithmetic](arithmetic.md). Mark 8: [Hillstrom](hillstrom.md).

## No effect

How often a metric without any effect shows a finding at any look. "Ordinary test": the habit of looking every day at p < 0.05.

| world | metric | variant | `monitor` | ordinary test | interval contains 0 at the stop |
|---|---|---|---|---|---|
| 28 looks | converted | offer | 4.6% | 26.0% | 95.4% |
| 28 looks | transactions | offer | 5.2% | 26.9% | 94.8% |
| 28 looks | fees / transactions | offer | 5.2% | 28.8% | 94.8% |
| 28 looks, drift, Lin adjustment | converted | offer | 4.8% | 29.0% | 95.2% |
| 28 looks, drift, Lin adjustment | transactions | offer | 5.2% | 32.9% | 94.8% |
| 28 looks, drift, Lin adjustment | fees / transactions | offer | 5.1% | 33.9% | 94.9% |
| 28 looks, CUPAC adjustment | converted | offer | 4.7% | 26.2% | 95.3% |
| 28 looks, CUPAC adjustment | transactions | offer | 5.2% | 27.6% | 94.8% |
| 28 looks, CUPAC adjustment | fees / transactions | offer | 5.4% | 28.0% | 94.6% |
| 28 looks, no end, drift, CUPAC adjustment | converted | offer | 1.2% | 29.0% | 98.8% |
| 28 looks, no end, drift, CUPAC adjustment | transactions | offer | 1.5% | 33.0% | 98.5% |
| 28 looks, no end, drift, CUPAC adjustment | fees / transactions | offer | 1.2% | 33.8% | 98.8% |
| 56 looks, drift | converted | offer | 4.6% | 32.8% | 95.4% |
| 56 looks, drift | transactions | offer | 5.0% | 39.0% | 95.0% |
| 56 looks, drift | fees / transactions | offer | 5.1% | 40.7% | 94.9% |
| 56 looks, no end, Lin adjustment | converted | offer | 1.5% | 30.4% | 98.5% |
| 56 looks, no end, Lin adjustment | transactions | offer | 1.7% | 33.2% | 98.3% |
| 56 looks, no end, Lin adjustment | fees / transactions | offer | 1.6% | 34.9% | 98.4% |
| 28 looks, no end, 500 customers per group | converted | offer | 1.0% | 23.8% | 99.0% |
| 28 looks, no end, 500 customers per group | transactions | offer | 1.1% | 25.7% | 98.9% |
| 28 looks, no end, 500 customers per group | fees / transactions | offer | 1.2% | 31.8% | 98.8% |
| 28 looks, drift, 100 branches per group | converted | offer | 5.4% | 28.6% | 94.6% |
| 28 looks, drift, 100 branches per group | transactions | offer | 5.0% | 31.8% | 95.0% |
| 28 looks, drift, 100 branches per group | fees / transactions | offer | 5.6% | 31.4% | 94.4% |
| 28 looks, drift, a rate of 1% | converted | offer | 4.0% | 18.4% | 96.0% |
| 28 looks, drift, 2 variants, 2 primary metrics | converted | a | 1.3% | 28.4% | 98.7% |
| 28 looks, drift, 2 variants, 2 primary metrics | converted | b | 1.1% | 28.8% | 98.9% |
| 28 looks, drift, 2 variants, 2 primary metrics | fees / transactions | a | 1.2% | 34.4% | 98.8% |
| 28 looks, drift, 2 variants, 2 primary metrics | fees / transactions | b | 1.3% | 33.6% | 98.7% |
| a variant that does nothing, with a guardrail | converted | offer | 5.0% | 27.5% | 96.8% |

Any false finding with two variants and two metrics: 4.6%.

## Exactly at the limits

How often a variant whose harm is exactly the margin ever passes the guardrail, and how often one whose effect is exactly the `smallest_effect` is ever called "too small".

| world, metric, variant | what | rate |
|---|---|---|
| complaints rise by exactly the margin, conversion by exactly the smallest effect, complained, offer | harm passes | 1.27% |
| the same, no end, complained, offer | harm passes | 0.07% |
| fees fall by exactly the relative margin, conversion rises, drift, Lin adjustment, fees, offer | harm passes | 2.45% |
| fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect, fees / transactions, offer | harm passes | 2.55% |
| complaints rise by exactly the margin, conversion by exactly the smallest effect, converted, offer | given up | 1.98% |
| the same, no end, converted, offer | given up | 0.31% |
| fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect, transactions, offer | given up | 2.44% |

## Decisions

On the last day. Without a planned end a test may still go on.

| world | go | no go | too small | do not use | cannot say | continue |
|---|---|---|---|---|---|---|
| complaints rise by exactly the margin, conversion by exactly the smallest effect | 0.6% | 0.5% | 1.9% | 0.1% | 96.9% | 0.0% |
| the same, no end | 0.0% | 0.1% | 0.3% | 0.1% | 0.0% | 99.5% |
| fees fall by exactly the relative margin, conversion rises, drift, Lin adjustment | 2.1% | 2.1% | 0.0% | 0.1% | 95.7% | 0.0% |
| fees per transaction fall by exactly the margin, transactions rise by exactly the smallest effect | 2.3% | 2.3% | 2.2% | 0.1% | 93.1% | 0.0% |
| a variant that does nothing, with a guardrail | 2.0% | 1.2% | 79.5% | 0.1% | 17.2% | 0.0% |

## Two mistakes

With 2,000 tests each, and no effect.

- **The split changes during the test**, from 5% in the first half to 50% in the second, while the rate triples: a finding in 79.3% of tests, and a difference in 76.1% with a single ordinary look at the end. `monitor` says "do not use" in 100.0%.
- **Outcomes that are not final.** Customers convert up to 14 days after entering, but the test counts them from the first day (`outcome_days=0`), with eight looks: a finding in 7.0% of tests. `monitor` cannot notice this.
