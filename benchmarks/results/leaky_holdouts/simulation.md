# Campaign tests with contacted holdouts: simulation

causal-finder 0.3.1, 2,000 tests per world and size, 20% holdouts, yes/no outcome. Produced by `python benchmarks/leaky_holdouts/run.py simulation`. Design and pass marks: docs/design.md, Section 10.12, fixed before this run.

The truth is the **rollout model effect**: how much more the campaign adds on the model's picks than on the rule's, against contacting nobody. All worlds are causal-finder's own simulations.

## Pass marks

| # | question | result |  | where |
|---|---|---|---|---|
| 1 | Is the interval right? | covers in 93.2% or more of tests, over 554 worlds and sizes (mark: at least 93.5%) | **miss** | lowest: sure_things, leak none by random, response 1, undelivered none, 100,000 per arm |
| 2 | Is a useless model declared a winner? | in at most 2.8% of tests, over 238 worlds and sizes (mark: at most 3.5%) | pass | highest: rule_like, leak none by random, response 1, undelivered 10% / 10%, 20,000 per arm |
| 3 | Does it still find a good model? | in 95.6% of tests (mark: at least 80%) | pass | whole campaigns: good model, 5% / 15% leak, 20,000 per arm |
| 5 | Is bad data refused? | in 100.0% of tests with 5% of holdouts moved and 100,000 per arm (mark: at least 95%); in 0.2% of clean tests (mark: at most 1%) | pass | with 20,000 per arm it is refused in 85.5% |

Marks 4, 6 and 7 are checked elsewhere (planner, `tests/test_reference_iv.py`, Criteo).

## Useless models

Worlds where the assumptions hold and the model's true advantage is at most 0.02 points (238 worlds and sizes). A 95% interval should say "adds" in at most 2.5% of tests.

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 94.5% | 99.2% | 2.8% | 0.1% |
| rollout effect, response 1 assumed | 86.1% | 94.8% | 4.5% | 0.9% |
| ITT: (B4 − B3) − (B2 − B1) | 69.5% | 94.7% | 13.4% | 0.7% |
| CACE difference | 66.7% | 93.2% | 4.5% | 2.8% |
| drop contacted holdouts | 0.9% | 91.4% | 95.7% | 2.5% |
| compare by actual contact | 1.2% | 90.8% | 93.7% | 2.3% |
| campaign groups only: B4 − B2 | 0.0% | 80.7% | 100.0% | 0.5% |

## All worlds whose assumptions hold

554 worlds and sizes, any model.

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 93.2% | 99.5% | 100.0% | 0.5% |
| rollout effect, response 1 assumed | 33.0% | 94.7% | 100.0% | 3.0% |
| ITT: (B4 − B3) − (B2 − B1) | 0.1% | 94.6% | 100.0% | 3.2% |
| CACE difference | 0.0% | 93.3% | 100.0% | 3.2% |
| drop contacted holdouts | 0.0% | 91.5% | 100.0% | 3.5% |
| compare by actual contact | 0.0% | 90.8% | 100.0% | 3.4% |
| campaign groups only: B4 − B2 | 0.0% | 0.0% | 100.0% | 0.5% |

## By leak, 100,000 customers per arm

Median over worlds whose assumptions hold; widths in points. A wider rollout interval is the price of a leak.

| model | leak (rule / model) | truth, points | ITT covers | rollout covers | ITT "adds" | rollout "adds" | ITT width | rollout width |
|---|---|---|---|---|---|---|---|---|
| rule_like | none | +0.01 | 95.7% | 95.7% | 2.1% | 2.1% | 1.5 | 1.5 |
| rule_like | 5% / 5% | +0.01 | 94.8% | 99.2% | 2.8% | 0.4% | 1.5 | 2.1 |
| rule_like | 15% / 15% | +0.01 | 95.0% | 100.0% | 2.4% | 0.0% | 1.5 | 3.5 |
| rule_like | 15% / 5% | +0.02 | 89.5% | 99.7% | 11.5% | 0.0% | 1.5 | 2.8 |
| rule_like | 5% / 15% | -0.26 | 89.5% | 99.7% | 0.4% | 0.0% | 1.5 | 2.8 |
| sure_things | none | +0.05 | 94.8% | 94.8% | 2.9% | 2.9% | 1.6 | 1.6 |
| sure_things | 5% / 5% | +0.05 | 95.0% | 99.2% | 3.0% | 0.5% | 1.6 | 2.3 |
| sure_things | 15% / 15% | +0.05 | 94.9% | 100.0% | 3.2% | 0.0% | 1.6 | 3.7 |
| sure_things | 15% / 5% | +0.05 | 90.5% | 99.6% | 11.4% | 0.1% | 1.6 | 3.0 |
| sure_things | 5% / 15% | -0.21 | 90.7% | 99.7% | 0.5% | 0.0% | 1.6 | 3.0 |
| responders | none | +3.77 | 95.2% | 95.2% | 100.0% | 100.0% | 1.4 | 1.4 |
| responders | 5% / 5% | +3.76 | 92.7% | 99.7% | 100.0% | 100.0% | 1.4 | 2.4 |
| responders | 15% / 15% | +3.56 | 71.7% | 100.0% | 100.0% | 100.0% | 1.4 | 4.6 |
| responders | 15% / 5% | +3.76 | 94.2% | 100.0% | 100.0% | 100.0% | 1.4 | 3.1 |
| responders | 5% / 15% | +3.28 | 30.6% | 99.8% | 100.0% | 100.0% | 1.4 | 4.0 |

## Contacted holdouts responded outside the stated range

340 worlds and sizes, most with a true response of 3 against the stated 0 to 2. No pass mark.

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 63.9% | 98.8% | 100.0% | 0.5% |
| rollout effect, response 1 assumed | 0.4% | 92.6% | 100.0% | 3.0% |
| ITT: (B4 − B3) − (B2 − B1) | 0.0% | 86.8% | 100.0% | 3.2% |
| CACE difference | 0.1% | 91.7% | 100.0% | 3.2% |
| drop contacted holdouts | 0.0% | 91.2% | 100.0% | 8.4% |
| compare by actual contact | 0.0% | 89.5% | 100.0% | 10.8% |
| campaign groups only: B4 − B2 | 0.0% | 0.0% | 100.0% | 2.4% |

## Broken assumptions and wrong records

Holdouts leak 15% (rule) and 5% (model), 100,000 customers per arm. No pass mark, except where the stated record range is right. Nothing in the data shows most of these problems.

| model | what is wrong | truth | rollout estimate | rollout covers | says "adds" | ITT covers |
|---|---|---|---|---|---|---|
| rule_like | holdout flag itself adds 1 point | +0.02 | +0.14 | 99.1% | 0.9% | 88.4% |
| rule_like | holdout flag itself costs 1 point | +0.02 | -0.11 | 100.0% | 0.0% | 89.0% |
| rule_like | 5% defiers | +0.02 | +0.00 | 100.0% | 0.0% | 88.6% |
| rule_like | half the contacted holdouts shown in the campaign group | +0.02 | +0.02 | 98.9% | 0.7% | 92.6% |
| rule_like | all contacted holdouts shown in the campaign group | +0.02 | +0.04 | 95.1% | 3.1% | 95.1% |
| rule_like | half the contacts to holdouts missing, not stated | +0.02 | +0.15 | 98.5% | 1.6% | 89.5% |
| rule_like | half missing, 0 to 60% stated | +0.02 | +0.09 | 100.0% | 0.1% | 89.3% |
| rule_like | half missing, 0 to 30% stated | +0.02 | +0.14 | 99.3% | 0.7% | 88.5% |
| rule_like | contact halfway through the window | +0.02 | -0.15 | 100.0% | 0.0% | 92.0% |
| rule_like | contact at the end of the window | +0.02 | -0.34 | 99.7% | 0.0% | 95.8% |
| responders | holdout flag itself adds 1 point | +4.19 | +4.30 | 99.8% | 100.0% | 95.0% |
| responders | holdout flag itself costs 1 point | +4.19 | +4.08 | 100.0% | 100.0% | 94.4% |
| responders | 5% defiers | +3.98 | +3.98 | 100.0% | 100.0% | 93.8% |
| responders | half the contacted holdouts shown in the campaign group | +4.19 | +4.20 | 99.7% | 100.0% | 94.0% |
| responders | all contacted holdouts shown in the campaign group | +4.19 | +4.21 | 96.0% | 100.0% | 96.0% |
| responders | half the contacts to holdouts missing, not stated | +4.19 | +4.23 | 99.8% | 100.0% | 94.0% |
| responders | half missing, 0 to 60% stated | +4.19 | +4.23 | 100.0% | 100.0% | 95.2% |
| responders | half missing, 0 to 30% stated | +4.19 | +4.24 | 99.7% | 100.0% | 93.8% |
| responders | contact halfway through the window | +4.19 | +4.13 | 100.0% | 100.0% | 94.4% |
| responders | contact at the end of the window | +4.19 | +4.07 | 100.0% | 100.0% | 95.5% |

## Whole campaigns through `CampaignEstimator`

Simulated customer by customer, with covariates, verdicts from `res.verdict()`.

| campaign | adds | cannot say | do not use | rollout covers | ITT covers the rollout effect |
|---|---|---|---|---|---|
| clean, 20,000 per arm | 99.9% | 0.1% | 0.1% | 96.0% | 96.0% |
| clean, 100,000 per arm | 99.8% | 0.0% | 0.2% | 94.4% | 94.4% |
| 5% of holdouts moved, 20,000 per arm | 14.4% | 0.0% | 85.5% | 95.8% | 95.8% |
| 5% of holdouts moved, 100,000 per arm | 0.0% | 0.0% | 100.0% | 94.4% | 94.4% |
| good model, 5% / 15% leak, 20,000 per arm | 95.6% | 4.3% | 0.1% | 100.0% | 82.2% |
