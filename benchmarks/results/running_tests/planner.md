# Does the planner keep its promise for a test with looks?

causal-finder 0.5.0. Produced by `python benchmarks/running_tests/run.py planner`. Design and pass marks: docs/design.md, Section 10.14, fixed before this run.

10,000 tests per plan and variant. Each plan has the true baseline, the spread of 2,000,000 simulated earlier customers, and the size that finds the effect in 80% of tests with a single look at the end. `power(plan, looks=)` then predicts the power with looks, and the average share of the test that is used until it stops.

## Pass marks

| # | question | result |  | where |
|---|---|---|---|---|
| 5 | Do the intervals hold when the test stops? | they contain the true effect in at least 94.86% of tests (mark: 94.3%) | pass | fees per transaction, +4%, no effect |
| 6 | Is the planner right? | power and average length at most 5.9 Monte Carlo errors from the simulation, over 16 numbers (mark: at most 3) | **miss** | furthest: length, complaints, 8% to 6%, control group of 20%, as planned: 76.3% promised, 77.5% simulated |

## Every promise

| plan | looks | variant | what | promised | simulated | off by, Monte Carlo errors |
|---|---|---|---|---|---|---|
| conversion, 10% to 12% | 28 | as planned | power, one look | 80.0% | 79.5% | -1.1 |
| conversion, 10% to 12% | 28 | as planned | power | 78.1% | 77.5% | -1.3 |
| conversion, 10% to 12% | 28 | as planned | length | 75.1% | 75.6% | +2.2 |
| conversion, 10% to 12% | 28 | no effect | length | 98.1% | 98.1% | +0.4 |
| conversion, 10% to 12% | 28 | no effect | length, too small declared | 74.7% | 74.9% | +1.0 |
| complaints, 8% to 6%, control group of 20% | 14 | as planned | power, one look | 80.0% | 81.1% | +2.7 |
| complaints, 8% to 6%, control group of 20% | 14 | as planned | power | 78.3% | 78.5% | +0.5 |
| complaints, 8% to 6%, control group of 20% | 14 | as planned | length | 76.3% | 77.5% | +5.9 |
| complaints, 8% to 6%, control group of 20% | 14 | no effect | length | 98.2% | 98.5% | +3.6 |
| complaints, 8% to 6%, control group of 20% | 14 | no effect | length, too small declared | 80.7% | 81.1% | +2.2 |
| transactions, +5% | 28 | as planned | power, one look | 80.0% | 78.0% | -5.0 |
| transactions, +5% | 28 | as planned | power | 78.1% | 75.8% | -5.5 |
| transactions, +5% | 28 | as planned | length | 75.1% | 76.0% | +4.4 |
| transactions, +5% | 28 | no effect | length | 98.1% | 98.1% | -0.2 |
| transactions, +5% | 28 | no effect | length, too small declared | 74.4% | 74.2% | -0.8 |
| fees per transaction, +4% | 7 | as planned | power, one look | 80.0% | 79.6% | -1.0 |
| fees per transaction, +4% | 7 | as planned | power | 78.8% | 78.5% | -0.6 |
| fees per transaction, +4% | 7 | as planned | length | 78.8% | 78.5% | -1.6 |
| fees per transaction, +4% | 7 | no effect | length | 98.3% | 98.2% | -1.0 |
| fees per transaction, +4% | 7 | no effect | length, too small declared | 78.3% | 77.2% | -5.1 |

"Power, one look" is that of an ordinary test at the planned end, on the same customers: the power lost by looking is the difference. It has no mark here (see [A/B tests](../ab_tests/planner.md)). `power()` plans with one spread for both groups. Where the variant raises every amount, its spread grows too.

## After an early stop the estimate is too high

The average estimate of the winners, divided by the true effect.

| plan | stopped at any look | stopped in the first half | one ordinary look at the end |
|---|---|---|---|
| conversion, 10% to 12% | 1.29 (77.5% of tests) | 1.94 (14.9% of tests) | 1.12 (79.5% of tests) |
| complaints, 8% to 6%, control group of 20% | 1.27 (78.5% of tests) | 1.93 (12.8% of tests) | 1.12 (81.1% of tests) |
| transactions, +5% | 1.31 (75.8% of tests) | 1.96 (15.1% of tests) | 1.14 (78.0% of tests) |
| fees per transaction, +4% | 1.27 (78.5% of tests) | 2.02 (8.9% of tests) | 1.13 (79.6% of tests) |
