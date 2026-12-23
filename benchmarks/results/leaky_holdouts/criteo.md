# Campaign tests with contacted holdouts: Criteo

causal-finder 0.3.1, 2,000 tests per world and size, 20% holdouts. Produced by `python benchmarks/leaky_holdouts/run.py criteo`. Design: docs/design.md, Section 10.12.

Criteo's randomised advertising tests (14 million users; outcome: a visit; licence CC BY-NC-SA 4.0, non-commercial). Users were assigned to advertising or to none at random, but few of those assigned were really shown an ad. That non-delivery is real, and contact here means an ad was shown. A holdout who leaks is treated like an assigned user, so the leak rates below are shares of holdouts treated that way, and far fewer were shown an ad. A third of the users train the models. The rule picks a random half; the models pick the half most likely to visit without advertising, or the half with the highest predicted uplift. No choice was made after looking at these data.

**What is real and what is not.** The customers, their outcomes and their random assignment are real. The rule and model arms, the holdouts and the leak were built by us, so this is not a real leaked campaign. Contacted holdouts have the outcomes of real customers who were contacted. The true effect is known because the rows are the whole population that tests are drawn from.

## Pass marks

| # | question | result |  | where |
|---|---|---|---|---|
| 1 | Is the interval right? | covers in 94.8% or more of tests, over 90 worlds and sizes (mark: at least 93.5%) | pass | lowest: advertising, model picks uplift, leak none by random, 0.0% not reached, 100,000 per arm |
| 2 | Is a useless model declared a winner? | in at most 3.1% of tests, over 30 worlds and sizes (mark: at most 3.5%) | pass | highest: advertising, model picks same as the rule, leak none by random, 0.0% not reached, 1,000,000 per arm |
| 7 | Does it hold on data nobody tuned on? | marks 1 and 2: pass and pass, in the only run made | pass | both marks above |

## Useless models

Worlds where the assumptions hold and the model's true advantage is at most 0.02 points (30 worlds and sizes).

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 94.9% | 99.1% | 3.1% | 0.3% |
| rollout effect, response 1 assumed | 87.0% | 94.9% | 8.9% | 2.3% |
| ITT: (B4 − B3) − (B2 − B1) | 14.2% | 93.6% | 86.5% | 2.4% |
| CACE difference | 86.4% | 94.9% | 9.2% | 2.3% |
| drop contacted holdouts | 93.8% | 94.8% | 4.0% | 2.5% |
| compare by actual contact | 79.9% | 94.6% | 20.1% | 2.7% |
| campaign groups only: B4 − B2 | 94.0% | 95.0% | 3.1% | 2.4% |

## All worlds whose assumptions hold

90 of 90 worlds and sizes. The response the contacted holdouts really had, against the others, ran from 0.9 to 1.5; the stated range is 0 to 2.

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 94.8% | 99.6% | 100.0% | 19.3% |
| rollout effect, response 1 assumed | 74.8% | 94.9% | 100.0% | 32.7% |
| ITT: (B4 − B3) − (B2 − B1) | 0.1% | 93.0% | 100.0% | 39.0% |
| CACE difference | 72.6% | 94.8% | 22.2% | 2.9% |
| drop contacted holdouts | 0.0% | 80.7% | 4.0% | 0.2% |
| compare by actual contact | 0.0% | 81.1% | 20.1% | 0.3% |
| campaign groups only: B4 − B2 | 0.0% | 0.0% | 100.0% | 100.0% |

## By leak, 20,000 customers per arm

Medians over all worlds; widths in points.

| campaign | model picks | leak (rule / model) | truth, points | ITT covers | rollout covers | ITT "adds" | rollout "adds" | ITT width | rollout width |
|---|---|---|---|---|---|---|---|---|---|
| advertising | same as the rule | none | +0.00 | 96.0% | 96.0% | 1.9% | 1.9% | 1.9 | 1.9 |
| advertising | same as the rule | 5% / 5% | +0.00 | 95.2% | 97.5% | 2.5% | 1.2% | 1.9 | 2.4 |
| advertising | same as the rule | 15% / 5% | +0.00 | 93.5% | 98.5% | 5.5% | 0.9% | 2.0 | 3.0 |
| advertising | same as the rule | 5% / 15% | -0.00 | 93.0% | 98.8% | 0.8% | 0.4% | 2.0 | 3.0 |
| advertising | likely responders | none | +0.90 | 95.0% | 95.0% | 33.4% | 33.4% | 2.3 | 2.3 |
| advertising | likely responders | 5% / 5% | +0.90 | 95.2% | 97.7% | 28.5% | 19.1% | 2.3 | 2.9 |
| advertising | likely responders | 15% / 5% | +0.90 | 94.7% | 98.4% | 39.4% | 12.0% | 2.3 | 3.4 |
| advertising | likely responders | 5% / 15% | +0.88 | 90.1% | 99.0% | 13.4% | 8.2% | 2.4 | 3.7 |
| advertising | uplift | none | +0.91 | 95.0% | 95.0% | 37.5% | 37.5% | 2.2 | 2.2 |
| advertising | uplift | 5% / 5% | +0.90 | 94.5% | 97.7% | 32.8% | 21.8% | 2.2 | 2.8 |
| advertising | uplift | 15% / 5% | +0.91 | 94.8% | 98.5% | 43.4% | 12.4% | 2.2 | 3.3 |
| advertising | uplift | 5% / 15% | +0.89 | 88.8% | 99.4% | 11.8% | 7.2% | 2.2 | 3.6 |

## By leak, 100,000 customers per arm

Medians over all worlds; widths in points.

| campaign | model picks | leak (rule / model) | truth, points | ITT covers | rollout covers | ITT "adds" | rollout "adds" | ITT width | rollout width |
|---|---|---|---|---|---|---|---|---|---|
| advertising | same as the rule | none | +0.00 | 95.3% | 95.3% | 2.1% | 2.1% | 0.9 | 0.9 |
| advertising | same as the rule | 5% / 5% | +0.00 | 95.5% | 99.0% | 2.2% | 0.6% | 0.9 | 1.2 |
| advertising | same as the rule | 15% / 5% | +0.00 | 86.8% | 99.9% | 13.3% | 0.2% | 0.9 | 1.6 |
| advertising | same as the rule | 5% / 15% | -0.00 | 86.0% | 99.9% | 0.2% | 0.1% | 0.9 | 1.6 |
| advertising | likely responders | none | +0.90 | 95.7% | 95.7% | 92.3% | 92.3% | 1.0 | 1.0 |
| advertising | likely responders | 5% / 5% | +0.90 | 94.6% | 99.5% | 89.0% | 70.7% | 1.0 | 1.5 |
| advertising | likely responders | 15% / 5% | +0.90 | 93.0% | 99.8% | 96.5% | 45.2% | 1.0 | 1.9 |
| advertising | likely responders | 5% / 15% | +0.88 | 70.0% | 99.9% | 43.4% | 21.0% | 1.1 | 2.2 |
| advertising | uplift | none | +0.91 | 94.8% | 94.8% | 95.0% | 95.0% | 1.0 | 1.0 |
| advertising | uplift | 5% / 5% | +0.90 | 93.6% | 99.4% | 91.3% | 72.3% | 1.0 | 1.5 |
| advertising | uplift | 15% / 5% | +0.91 | 92.5% | 99.8% | 97.8% | 50.4% | 1.0 | 1.8 |
| advertising | uplift | 5% / 15% | +0.89 | 66.8% | 99.9% | 50.1% | 24.4% | 1.0 | 2.1 |

## By leak, 1,000,000 customers per arm

Medians over all worlds; widths in points.

| campaign | model picks | leak (rule / model) | truth, points | ITT covers | rollout covers | ITT "adds" | rollout "adds" | ITT width | rollout width |
|---|---|---|---|---|---|---|---|---|---|
| advertising | same as the rule | none | +0.00 | 94.9% | 94.9% | 3.1% | 3.1% | 0.3 | 0.3 |
| advertising | same as the rule | 5% / 5% | +0.00 | 94.9% | 100.0% | 2.5% | 0.0% | 0.3 | 0.6 |
| advertising | same as the rule | 15% / 5% | +0.00 | 28.3% | 100.0% | 73.3% | 0.0% | 0.3 | 0.9 |
| advertising | same as the rule | 5% / 15% | -0.00 | 18.8% | 100.0% | 0.0% | 0.0% | 0.3 | 0.9 |
| advertising | likely responders | none | +0.90 | 95.0% | 95.0% | 100.0% | 100.0% | 0.3 | 0.3 |
| advertising | likely responders | 5% / 5% | +0.90 | 92.0% | 100.0% | 100.0% | 100.0% | 0.3 | 0.8 |
| advertising | likely responders | 15% / 5% | +0.90 | 72.7% | 100.0% | 100.0% | 100.0% | 0.3 | 1.1 |
| advertising | likely responders | 5% / 15% | +0.88 | 0.4% | 100.0% | 100.0% | 96.2% | 0.3 | 1.3 |
| advertising | uplift | none | +0.91 | 95.3% | 95.3% | 100.0% | 100.0% | 0.3 | 0.3 |
| advertising | uplift | 5% / 5% | +0.90 | 87.2% | 100.0% | 100.0% | 100.0% | 0.3 | 0.8 |
| advertising | uplift | 15% / 5% | +0.91 | 70.9% | 100.0% | 100.0% | 100.0% | 0.3 | 1.1 |
| advertising | uplift | 5% / 15% | +0.89 | 0.1% | 100.0% | 100.0% | 97.4% | 0.3 | 1.3 |
