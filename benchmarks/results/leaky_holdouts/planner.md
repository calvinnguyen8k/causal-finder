# Does the planner keep its promise?

causal-finder 0.3.1, 2,000 tests per plan, 20% holdouts. Produced by `python benchmarks/leaky_holdouts/run.py planner`. Design: docs/design.md, Section 10.12.

`power(plan, estimand="rollout")` was asked how many customers give a 50%, 80% and 95% chance of confirming a model that is truly better. The plan states base rates, effects and contact rates, not who leaked or how strongly they responded. That many customers were then drawn, many times. Hillstrom's customers are real; the arms, holdouts and leak are ours.

## Pass mark

| # | question | result |  | where |
|---|---|---|---|---|
| 4 | Is the planner right? | simulated share of "adds" at most 2.3 Monte Carlo standard errors from the predicted power, over 24 plans (mark: at most 3) | pass | furthest: simulated, leak 5% / 15%, not reached none, 12,045 per arm |

## Every plan

| campaign | model effect, points | smallest any size can confirm | customers per arm | predicted | says "adds" | off by, SE |
|---|---|---|---|---|---|---|
| simulated, leak none, not reached none | +4.19 | 0 | 2,731 | 50.0% | 49.2% | -0.7 |
| simulated, leak none, not reached none | +4.19 | 0 | 5,579 | 80.0% | 79.8% | -0.2 |
| simulated, leak none, not reached none | +4.19 | 0 | 9,237 | 95.0% | 94.7% | -0.6 |
| simulated, leak 5% / 5%, not reached none | +4.20 | +0.29 | 3,923 | 50.0% | 51.1% | +1.0 |
| simulated, leak 5% / 5%, not reached none | +4.20 | +0.29 | 8,016 | 80.0% | 80.8% | +0.8 |
| simulated, leak 5% / 5%, not reached none | +4.20 | +0.29 | 13,270 | 95.0% | 94.9% | -0.2 |
| simulated, leak 5% / 15%, not reached none | +4.20 | +0.64 | 5,896 | 50.0% | 51.8% | +1.6 |
| simulated, leak 5% / 15%, not reached none | +4.20 | +0.64 | 12,045 | 80.0% | 82.0% | +2.3 |
| simulated, leak 5% / 15%, not reached none | +4.20 | +0.64 | 19,942 | 95.0% | 95.2% | +0.3 |
| simulated, leak 15% / 5%, not reached 10% / 30% | +2.38 | +0.64 | 28,981 | 50.0% | 51.4% | +1.3 |
| simulated, leak 15% / 5%, not reached 10% / 30% | +2.38 | +0.64 | 59,213 | 80.0% | 81.5% | +1.6 |
| simulated, leak 15% / 5%, not reached 10% / 30% | +2.38 | +0.64 | 98,034 | 95.0% | 94.5% | -1.1 |
| women's e-mail, leak none | +2.74 | 0 | 6,979 | 50.0% | 48.7% | -1.2 |
| women's e-mail, leak none | +2.74 | 0 | 14,258 | 80.0% | 80.0% | -0.1 |
| women's e-mail, leak none | +2.74 | 0 | 23,606 | 95.0% | 95.1% | +0.2 |
| women's e-mail, leak 5% / 5% | +2.44 | +0.50 | 19,930 | 50.0% | 50.3% | +0.3 |
| women's e-mail, leak 5% / 5% | +2.44 | +0.50 | 40,720 | 80.0% | 79.7% | -0.3 |
| women's e-mail, leak 5% / 5% | +2.44 | +0.50 | 67,416 | 95.0% | 95.4% | +0.8 |
| women's e-mail, leak 15% / 5% | +2.95 | +0.88 | 21,076 | 50.0% | 49.4% | -0.5 |
| women's e-mail, leak 15% / 5% | +2.95 | +0.88 | 43,063 | 80.0% | 80.6% | +0.7 |
| women's e-mail, leak 15% / 5% | +2.95 | +0.88 | 71,295 | 95.0% | 94.5% | -1.0 |
| women's e-mail, leak 5% / 15% | +2.76 | +1.04 | 23,976 | 50.0% | 51.7% | +1.6 |
| women's e-mail, leak 5% / 15% | +2.76 | +1.04 | 48,988 | 80.0% | 78.8% | -1.3 |
| women's e-mail, leak 5% / 15% | +2.76 | +1.04 | 81,104 | 95.0% | 95.5% | +1.1 |
