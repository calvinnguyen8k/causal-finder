# Campaign tests with contacted holdouts: Hillstrom

causal-finder 0.3.1, 2,000 tests per world and size, 20% holdouts. Produced by `python benchmarks/leaky_holdouts/run.py hillstrom`. Design: docs/design.md, Section 10.12.

Hillstrom's e-mail campaign (64,000 customers of a clothing shop, 2008; outcome: a visit within two weeks). A third of the customers train the models. The rule picks the half with the highest past spend; the models pick the half most likely to visit without an e-mail, or the half with the highest predicted uplift.

**What is real and what is not.** The customers, their outcomes and their random assignment are real. The rule and model arms, the holdouts and the leak were built by us, so this is not a real leaked campaign. Contacted holdouts have the outcomes of real customers who were contacted. The true effect is known because the rows are the whole population that tests are drawn from.

## Pass marks

| # | question | result |  | where |
|---|---|---|---|---|
| 1 | Is the interval right? | covers in 94.0% or more of tests, over 220 worlds and sizes (mark: at least 93.5%) | pass | lowest: women's e-mail, model picks likely responders, leak none by random, 0.0% not reached, 20,000 per arm |
| 2 | Is a useless model declared a winner? | in at most 2.9% of tests, over 88 worlds and sizes (mark: at most 3.5%) | pass | highest: women's e-mail, model picks likely responders, leak none by random, 0.0% not reached, 20,000 per arm |

## Useless models

Worlds where the assumptions hold and the model's true advantage is at most 0.02 points (88 worlds and sizes).

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 94.0% | 99.7% | 2.9% | 0.1% |
| rollout effect, response 1 assumed | 72.5% | 94.1% | 19.7% | 1.8% |
| ITT: (B4 − B3) − (B2 − B1) | 14.1% | 91.9% | 80.7% | 0.9% |
| CACE difference | 72.5% | 94.0% | 19.7% | 1.8% |
| drop contacted holdouts | 76.0% | 94.2% | 24.6% | 2.1% |
| compare by actual contact | 1.1% | 92.3% | 86.5% | 2.9% |
| campaign groups only: B4 − B2 | 0.0% | 94.8% | 100.0% | 2.4% |

## All worlds whose assumptions hold

220 of 240 worlds and sizes. The response the contacted holdouts really had, against the others, ran from -0.2 to 2.9; the stated range is 0 to 2.

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 94.0% | 99.9% | 100.0% | 0.1% |
| rollout effect, response 1 assumed | 56.0% | 94.2% | 100.0% | 4.6% |
| ITT: (B4 − B3) − (B2 − B1) | 3.2% | 90.1% | 100.0% | 6.7% |
| CACE difference | 56.0% | 94.0% | 100.0% | 4.8% |
| drop contacted holdouts | 56.4% | 93.8% | 100.0% | 6.2% |
| compare by actual contact | 1.1% | 92.1% | 100.0% | 8.5% |
| campaign groups only: B4 − B2 | 0.0% | 5.2% | 100.0% | 3.9% |

## Contacted holdouts responded outside the stated range

20 worlds and sizes. No pass mark.

| reading | coverage, worst world | coverage, median | says "adds", most | says "adds", median |
|---|---|---|---|---|
| rollout effect, response 0 to 2 | 93.9% | 98.6% | 93.8% | 0.5% |
| rollout effect, response 1 assumed | 58.4% | 92.0% | 100.0% | 3.2% |
| ITT: (B4 − B3) − (B2 − B1) | 22.4% | 91.5% | 100.0% | 5.7% |
| CACE difference | 56.1% | 91.6% | 100.0% | 3.2% |
| drop contacted holdouts | 28.1% | 94.5% | 100.0% | 2.7% |
| compare by actual contact | 4.6% | 82.8% | 100.0% | 2.3% |
| campaign groups only: B4 − B2 | 0.0% | 0.1% | 100.0% | 99.8% |

## By leak, 20,000 customers per arm

Medians over all worlds; widths in points.

| campaign | model picks | leak (rule / model) | truth, points | ITT covers | rollout covers | ITT "adds" | rollout "adds" | ITT width | rollout width |
|---|---|---|---|---|---|---|---|---|---|
| men's e-mail | same as the rule | none | -0.18 | 95.2% | 95.2% | 1.5% | 1.5% | 3.4 | 3.4 |
| men's e-mail | same as the rule | 5% / 5% | -0.02 | 94.6% | 99.4% | 2.5% | 0.2% | 3.5 | 5.3 |
| men's e-mail | same as the rule | 15% / 5% | +0.02 | 86.2% | 99.9% | 13.0% | 0.1% | 3.5 | 7.0 |
| men's e-mail | same as the rule | 5% / 15% | -0.00 | 87.5% | 100.0% | 0.5% | 0.0% | 3.5 | 7.1 |
| men's e-mail | likely responders | none | +0.69 | 94.8% | 94.8% | 13.0% | 13.0% | 3.5 | 3.5 |
| men's e-mail | likely responders | 5% / 5% | +0.83 | 94.1% | 99.4% | 10.2% | 1.9% | 3.6 | 5.4 |
| men's e-mail | likely responders | 15% / 5% | +0.83 | 82.6% | 100.0% | 48.1% | 0.5% | 3.6 | 7.2 |
| men's e-mail | likely responders | 5% / 15% | +0.78 | 74.9% | 99.9% | 0.6% | 0.1% | 3.6 | 7.5 |
| men's e-mail | uplift | none | +0.08 | 95.2% | 95.2% | 3.5% | 3.5% | 3.4 | 3.4 |
| men's e-mail | uplift | 5% / 5% | +0.01 | 94.1% | 99.1% | 0.7% | 0.0% | 3.4 | 5.2 |
| men's e-mail | uplift | 15% / 5% | +0.11 | 83.7% | 100.0% | 18.1% | 0.1% | 3.5 | 7.0 |
| men's e-mail | uplift | 5% / 15% | +0.10 | 78.1% | 100.0% | 0.2% | 0.0% | 3.5 | 7.0 |
| women's e-mail | same as the rule | none | -0.04 | 95.1% | 95.1% | 2.1% | 2.1% | 3.4 | 3.4 |
| women's e-mail | same as the rule | 5% / 5% | -0.00 | 94.7% | 98.3% | 1.6% | 0.5% | 3.4 | 4.4 |
| women's e-mail | same as the rule | 15% / 5% | +0.01 | 90.7% | 99.5% | 8.3% | 0.4% | 3.4 | 5.6 |
| women's e-mail | same as the rule | 5% / 15% | +0.00 | 92.4% | 99.6% | 0.9% | 0.2% | 3.4 | 5.6 |
| women's e-mail | likely responders | none | -0.21 | 94.1% | 94.1% | 2.0% | 2.0% | 3.5 | 3.5 |
| women's e-mail | likely responders | 5% / 5% | -0.07 | 93.7% | 98.4% | 3.2% | 0.8% | 3.5 | 4.5 |
| women's e-mail | likely responders | 15% / 5% | -0.07 | 90.8% | 99.6% | 6.4% | 0.1% | 3.5 | 5.7 |
| women's e-mail | likely responders | 5% / 15% | -0.07 | 90.1% | 99.4% | 0.3% | 0.1% | 3.5 | 5.8 |
| women's e-mail | uplift | none | +2.97 | 95.3% | 95.3% | 94.6% | 94.6% | 3.2 | 3.2 |
| women's e-mail | uplift | 5% / 5% | +2.92 | 94.3% | 99.0% | 91.9% | 75.5% | 3.3 | 4.6 |
| women's e-mail | uplift | 15% / 5% | +2.86 | 93.6% | 99.7% | 96.5% | 40.5% | 3.3 | 5.9 |
| women's e-mail | uplift | 5% / 15% | +2.87 | 78.8% | 100.0% | 62.7% | 38.3% | 3.3 | 6.4 |

## By leak, 100,000 customers per arm

Medians over all worlds; widths in points.

| campaign | model picks | leak (rule / model) | truth, points | ITT covers | rollout covers | ITT "adds" | rollout "adds" | ITT width | rollout width |
|---|---|---|---|---|---|---|---|---|---|
| men's e-mail | same as the rule | none | -0.18 | 95.4% | 95.4% | 1.2% | 1.2% | 1.5 | 1.5 |
| men's e-mail | same as the rule | 5% / 5% | -0.02 | 92.2% | 100.0% | 2.5% | 0.0% | 1.6 | 3.2 |
| men's e-mail | same as the rule | 15% / 5% | +0.02 | 52.8% | 100.0% | 44.6% | 0.0% | 1.6 | 4.8 |
| men's e-mail | same as the rule | 5% / 15% | -0.00 | 59.7% | 100.0% | 0.0% | 0.0% | 1.6 | 4.9 |
| men's e-mail | likely responders | none | +0.69 | 95.1% | 95.1% | 40.7% | 40.7% | 1.6 | 1.6 |
| men's e-mail | likely responders | 5% / 5% | +0.83 | 92.5% | 100.0% | 34.2% | 1.2% | 1.6 | 3.3 |
| men's e-mail | likely responders | 15% / 5% | +0.83 | 35.8% | 100.0% | 99.1% | 0.1% | 1.6 | 5.0 |
| men's e-mail | likely responders | 5% / 15% | +0.78 | 18.5% | 100.0% | 0.2% | 0.0% | 1.6 | 5.2 |
| men's e-mail | uplift | none | +0.08 | 94.7% | 94.7% | 4.0% | 4.0% | 1.5 | 1.5 |
| men's e-mail | uplift | 5% / 5% | +0.01 | 91.4% | 100.0% | 0.2% | 0.0% | 1.5 | 3.2 |
| men's e-mail | uplift | 15% / 5% | +0.11 | 43.5% | 100.0% | 64.0% | 0.0% | 1.5 | 4.9 |
| men's e-mail | uplift | 5% / 15% | +0.10 | 29.6% | 100.0% | 0.0% | 0.0% | 1.6 | 4.9 |
| women's e-mail | same as the rule | none | -0.04 | 95.0% | 95.0% | 1.8% | 1.8% | 1.5 | 1.5 |
| women's e-mail | same as the rule | 5% / 5% | -0.00 | 94.3% | 99.7% | 1.3% | 0.0% | 1.5 | 2.5 |
| women's e-mail | same as the rule | 15% / 5% | +0.01 | 67.3% | 100.0% | 27.7% | 0.0% | 1.5 | 3.5 |
| women's e-mail | same as the rule | 5% / 15% | +0.00 | 79.7% | 100.0% | 0.2% | 0.0% | 1.5 | 3.5 |
| women's e-mail | likely responders | none | -0.21 | 95.0% | 95.0% | 0.9% | 0.9% | 1.6 | 1.6 |
| women's e-mail | likely responders | 5% / 5% | -0.07 | 90.9% | 99.2% | 4.1% | 0.3% | 1.6 | 2.5 |
| women's e-mail | likely responders | 15% / 5% | -0.07 | 73.4% | 100.0% | 18.2% | 0.0% | 1.6 | 3.6 |
| women's e-mail | likely responders | 5% / 15% | -0.07 | 67.2% | 100.0% | 0.0% | 0.0% | 1.6 | 3.6 |
| women's e-mail | uplift | none | +2.97 | 94.6% | 94.6% | 100.0% | 100.0% | 1.5 | 1.5 |
| women's e-mail | uplift | 5% / 5% | +2.92 | 92.5% | 99.8% | 100.0% | 100.0% | 1.5 | 2.7 |
| women's e-mail | uplift | 15% / 5% | +2.86 | 86.1% | 100.0% | 100.0% | 96.5% | 1.5 | 3.8 |
| women's e-mail | uplift | 5% / 15% | +2.87 | 27.1% | 100.0% | 99.9% | 95.8% | 1.5 | 4.3 |
