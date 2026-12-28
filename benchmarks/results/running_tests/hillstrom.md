# Daily looks on real customers: Hillstrom

causal-finder 0.5.0. Produced by `python benchmarks/running_tests/run.py hillstrom`. Design and pass marks: docs/design.md, Section 10.14, fixed before this run.

The customers of Hillstrom's e-mail test who got no e-mail (21,306), cut at random into two groups, again and again. They enter in a random order over 28 days, because the data do not say when each was assigned. Nobody was treated differently, so every finding is false. Each metric is judged as if it were the only primary one at 95%. This tests false findings only. Hillstrom is development data; earlier versions were tried on it.

## Pass mark

| # | question | result |  | where |
|---|---|---|---|---|
| 8 | Does it hold on real customers? | a false finding at any look in at most 5.06% of 10,000 random splits (mark: 5.7%) | pass | visit |

## Every metric

| metric | a finding with `monitor` | p < 0.05 on any of the 28 days |
|---|---|---|
| spend | 3.93% | 22.5% |
| spend / visit | 3.87% | 23.3% |
| visit | 5.06% | 28.2% |
