# Does the planner keep its promise for guardrails and ratios?

causal-finder 0.4.0, 10,000 tests per plan. Produced by `python benchmarks/ab_tests/run.py planner`. Design: docs/design.md, Section 10.13.

Each plan takes its baseline, spread and explained variance from 1,000,000 simulated customers before the test (`CampaignPlan.from_history`). `power()` predicts how often the guardrail holds or the effect is found, and `ABTest` then analyses new customers, many times.

## Pass mark

| # | question | result |  | where |
|---|---|---|---|---|
| 5 | Is the planner right? | simulated rate at most 4.5 Monte Carlo errors from the predicted power, over 12 plans (mark: at most 3) | **miss** | furthest: fees per transaction +4%, adjusted, 78.9% predicted, 77.1% simulated |

## Every plan

| plan | customers per group | predicted | simulated | off by, Monte Carlo errors |
|---|---|---|---|---|
| complaints, harmless | 10,000 | 67.3% | 68.2% | +1.9 |
| complaints, harmless, 3 variants | 10,000 | 68.0% | 68.1% | +0.2 |
| complaints, a little harm | 20,000 | 77.0% | 77.7% | +1.6 |
| complaints, harm above the margin | 10,000 | 0.7% | 0.6% | -0.9 |
| transactions, harmless | 10,000 | 84.9% | 85.0% | +0.5 |
| transactions, harmless, adjusted | 10,000 | 97.4% | 97.2% | -0.9 |
| fees per transaction, harmless | 10,000 | 57.1% | 57.0% | -0.2 |
| fees per transaction, harmless, adjusted | 10,000 | 61.9% | 61.7% | -0.5 |
| fees per transaction +2% | 20,000 | 45.5% | 44.2% | -2.6 |
| fees per transaction +4% | 10,000 | 74.3% | 72.6% | -3.8 |
| fees per transaction +4%, adjusted | 10,000 | 78.9% | 77.1% | -4.5 |
| fees per transaction +4%, 3 variants | 10,000 | 58.6% | 57.1% | -3.1 |

`power()` plans with one spread for both groups. In the plans with a fee effect every fee grows by 2% or 4%, and so does the spread in the variant's group, which makes the real test a little less sensitive than planned. Guardrail plans have no such effect on their metric or little of it.
