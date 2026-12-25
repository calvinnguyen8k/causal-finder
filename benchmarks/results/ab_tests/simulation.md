# A/B tests with known effects: simulation

causal-finder 0.4.0, 281,000 simulated tests, 10,000 per world with a mark. Produced by `python benchmarks/ab_tests/run.py simulation`. Design and pass marks: docs/design.md, Section 10.13, fixed before this run.

The worlds without branches were run on development versions of `ABTest`, before the last changes to its rules for clusters. The two worlds with branches were run again in full on the final version, and replace the first run. For each of the others, the first, middle and last 50 tests were repeated on the final version: all results were identical. The false alarms of treating every transaction as independent were computed again for all tests, after a correction of that calculation.

Every test is a simulated table of customers from `cf.simulate.worlds.ab_test`, whose true effects are known exactly, analysed by `ABTest`. All worlds are causal-finder's own simulations. They share their seeds, so chance moves similar worlds together.

## Pass marks

| # | question | result |  | where |
|---|---|---|---|---|
| 1 | Are the intervals right? | 95% intervals cover in 94.2% to 95.7% of tests, over 766 intervals (mark: 93.5% to 96.5%) | pass | 94.2%: fees, v1, adjust cupac, in “100 branches per group”; 95.7%: lift of converted, v1, adjust lin, in “every variant at the margin, 5 variants” |
| 2 | Are false findings controlled? | any false primary finding in at most 4.9% of tests; false share of secondary and segment findings at most 5.1% (mark: 5.7% each) | pass | improves nothing, safe, 1 variant, lin; no effect, 1 variant, none |
| 3 | Do guardrails stop harm? | a variant exactly at the margin holds in at most 2.6% of tests (mark: 3.0%) | pass | fees per transaction, 5%, lin, fees / transactions, v1 |
| 4 | Is the verdict safe? | any wrong "go" in at most 2.5% of tests (mark: 5%) | pass | fees per transaction, 5%, lin |

56 of 439 metric rows are left out of mark 1 because `relative_error` warned in more than half of their tests. Marks 5 to 7: [planner](planner.md), [arithmetic](arithmetic.md), [Hillstrom](hillstrom.md).

## Coverage of the 95% intervals

Lowest and highest over metrics and variants. Rows with a `relative_error` warning are shown apart.

| world | adjust | difference | lift | difference, rare | lift, rare |
|---|---|---|---|---|---|
| no effect | none | 95.0% to 95.1% | 94.9% to 95.1% | 94.8% to 94.8% | 94.6% to 94.6% |
| no effect | lin | 95.0% to 95.2% | 95.0% to 95.3% | 94.9% to 94.9% | 94.6% to 94.6% |
| no effect | cupac | 95.0% to 95.2% | 95.0% to 95.3% | 94.9% to 94.9% | 94.6% to 94.6% |
| effects of 5% to 10% | none | 94.9% to 95.3% | 94.8% to 95.1% | 94.8% to 94.8% | 94.7% to 94.7% |
| effects of 5% to 10% | lin | 94.8% to 95.3% | 94.6% to 95.2% |  |  |
| effects of 5% to 10% | cupac | 94.8% to 95.2% | 94.7% to 95.2% |  |  |
| effects of 20% to 40% | none | 94.8% to 95.1% | 94.7% to 95.2% |  |  |
| effects of 20% to 40% | lin | 94.5% to 95.2% | 94.6% to 95.3% |  |  |
| effects of 20% to 40% | cupac | 94.5% to 95.2% | 94.6% to 95.3% |  |  |
| control group 4 times the variant's | none | 94.7% to 95.4% | 94.6% to 95.4% |  |  |
| control group 4 times the variant's | lin | 94.6% to 95.4% | 94.6% to 95.4% |  |  |
| control group 4 times the variant's | cupac | 94.5% to 95.4% | 94.6% to 95.4% |  |  |
| 3 variants | none | 94.6% to 95.3% | 94.4% to 95.2% | 94.7% to 95.2% | 94.6% to 95.0% |
| 3 variants | lin | 94.6% to 95.3% | 94.5% to 95.2% | 94.7% to 95.1% | 94.5% to 95.0% |
| 3 variants | cupac | 94.6% to 95.3% | 94.4% to 95.2% | 94.7% to 95.1% | 94.5% to 95.0% |
| rates of 1% and 0.5% | none | 95.0% to 95.2% | 95.0% to 95.2% | 94.9% to 94.9% | 94.6% to 94.6% |
| rates of 1% and 0.5% | lin | 94.8% to 95.1% | 94.8% to 95.2% | 94.8% to 94.8% | 94.6% to 94.6% |
| rates of 1% and 0.5% | cupac | 94.8% to 95.1% | 94.8% to 95.2% | 94.8% to 94.8% | 94.5% to 94.5% |
| fee and activity unrelated | none | 94.9% to 95.3% | 94.8% to 95.1% | 94.8% to 94.8% | 94.7% to 94.7% |
| fee and activity unrelated | lin | 94.6% to 95.3% | 94.6% to 95.2% |  |  |
| fee and activity unrelated | cupac | 94.7% to 95.2% | 94.7% to 95.2% |  |  |
| 100 branches per group | none | 94.9% to 95.0% | 94.6% to 94.9% | 95.3% to 95.3% | 95.2% to 95.2% |
| 100 branches per group | lin | 94.2% to 95.0% | 94.5% to 95.0% | 95.2% to 95.2% | 95.2% to 95.2% |
| 100 branches per group | cupac | 94.2% to 95.1% | 94.5% to 95.0% | 95.2% to 95.2% | 95.2% to 95.2% |
| effects of 1% to 2%, large groups | none | 94.8% to 95.5% | 94.8% to 95.5% |  |  |
| effects of 1% to 2%, large groups | lin | 94.8% to 95.2% | 94.8% to 95.2% |  |  |
| effects of 1% to 2%, large groups | cupac | 94.7% to 95.2% | 94.8% to 95.2% |  |  |
| no effect, 1 variant | none | 95.0% to 95.1% | 94.9% to 95.1% | 94.8% to 94.8% | 94.6% to 94.6% |
| no effect, 1 variant | lin | 95.0% to 95.2% | 95.0% to 95.3% | 94.9% to 94.9% | 94.6% to 94.6% |
| no effect, 3 variants | none | 94.8% to 95.4% | 94.9% to 95.3% | 94.7% to 95.1% | 94.6% to 95.0% |
| no effect, 3 variants | lin | 94.8% to 95.3% | 94.7% to 95.2% | 94.7% to 95.1% | 94.6% to 95.0% |
| no effect, 5 variants | none | 94.4% to 95.4% | 94.2% to 95.4% | 94.6% to 95.2% | 94.4% to 95.3% |
| no effect, 5 variants | lin | 94.6% to 95.5% | 94.5% to 95.3% | 94.7% to 95.3% | 94.4% to 95.4% |
| 1 of 3 variants works | none | 94.9% to 95.4% | 94.8% to 95.4% | 94.7% to 95.2% | 94.6% to 95.0% |
| 1 of 3 variants works | lin | 94.8% to 95.3% | 94.7% to 95.3% | 94.7% to 95.1% | 94.5% to 95.1% |
| works in one region only | none | 94.9% to 95.4% | 94.8% to 95.2% | 94.7% to 95.1% | 94.6% to 95.0% |
| works in one region only | lin | 94.9% to 95.3% | 94.9% to 95.3% | 94.8% to 95.1% | 94.5% to 95.0% |
| only the fee per transaction rises | none | 94.8% to 95.4% | 94.9% to 95.3% | 94.7% to 95.1% | 94.6% to 95.0% |
| only the fee per transaction rises | lin | 94.8% to 95.3% | 94.7% to 95.2% | 94.7% to 95.1% | 94.6% to 95.0% |
| complaints, 0.5 points | none | 94.8% to 95.2% | 94.8% to 95.1% |  |  |
| complaints, 0.5 points | lin | 94.9% to 95.2% | 94.8% to 95.1% |  |  |
| complaints, 25% | none | 94.8% to 95.2% | 94.8% to 95.1% |  |  |
| complaints, 25% | lin | 94.9% to 95.2% | 94.8% to 95.1% |  |  |
| complaints from 0.5%, 50% | none | 94.7% to 94.9% | 94.8% to 95.0% |  |  |
| complaints from 0.5%, 50% | lin | 94.7% to 94.9% | 94.7% to 94.9% |  |  |
| transactions, 5% | none | 95.0% to 95.2% | 94.8% to 95.1% |  |  |
| transactions, 5% | lin | 94.9% to 95.2% | 95.0% to 95.0% |  |  |
| fees per transaction, 5% | none | 95.0% to 95.2% | 94.9% to 95.1% |  |  |
| fees per transaction, 5% | lin | 95.0% to 95.2% | 95.0% to 95.1% |  |  |
| every variant at the margin, 3 variants | lin | 94.7% to 95.3% | 94.4% to 95.2% |  |  |
| every variant at the margin, 5 variants | lin | 94.6% to 95.5% | 94.4% to 95.7% |  |  |
| harmful in 1 of 3 guardrails, 3 variants | lin | 94.7% to 95.3% | 94.4% to 95.2% |  |  |
| improves nothing, safe, 1 variant | lin | 95.0% to 95.1% | 94.9% to 95.1% |  |  |
| improves nothing, safe, 5 variants | lin | 94.6% to 95.4% | 94.7% to 95.3% |  |  |
| improves nothing, safe, 3 primary metrics, 3 variants | lin | 94.7% to 95.4% | 94.6% to 95.3% |  |  |
| one improves nothing, one harms, one is good | lin | 94.7% to 95.4% | 94.6% to 95.3% |  |  |
| 500 customers per group (no mark) | none | 94.8% to 95.9% | 94.5% to 95.5% | 95.1% to 95.1% | 93.7% to 95.7% |
| 500 customers per group (no mark) | lin | 94.9% to 95.2% | 94.5% to 95.0% | 95.2% to 95.5% | 93.5% to 95.9% |
| 500 customers per group (no mark) | cupac | 95.0% to 95.2% | 94.6% to 94.9% | 95.2% to 95.3% | 93.5% to 95.8% |
| 10 branches per group (no mark) | none | 94.3% to 95.4% | 94.0% to 94.6% | 95.0% to 95.8% | 94.0% to 94.8% |
| 10 branches per group (no mark) | lin | 93.3% to 95.0% | 93.7% to 95.0% | 95.0% to 95.0% | 94.5% to 94.5% |
| 10 branches per group (no mark) | cupac | 92.8% to 95.4% | 93.4% to 95.2% | 95.2% to 95.2% | 94.6% to 94.6% |
| rates of 0.1% (no mark) | none | 94.7% to 95.4% | 94.5% to 95.3% | 96.4% to 96.6% | 88.8% to 89.5% |
| rates of 0.1% (no mark) | lin | 95.2% to 95.3% | 94.9% to 95.5% | 96.4% to 96.6% | 88.9% to 89.5% |
| rates of 0.1% (no mark) | cupac | 95.2% to 95.3% | 94.9% to 95.5% | 96.5% to 96.6% | 88.8% to 89.5% |
| customers without transactions left out (no mark) | none | 92.8% to 95.8% | 59.5% to 95.9% |  |  |
| customers without transactions left out (no mark) | lin | 94.2% to 96.1% | 61.3% to 96.0% |  |  |
| adjusted by boosted trees (the default for CUPAC) (no mark) | cupac | 95.1% to 96.3% | 94.7% to 95.7% |  |  |

## False findings

Share of tests with any false primary finding; average false share. Settings with 0.0% throughout are left out.

| world | adjust | any false primary | secondary | segments |
|---|---|---|---|---|
| no effect | none | 4.5% | 4.7% |  |
| no effect | lin | 4.6% | 4.9% |  |
| no effect | cupac | 4.5% | 4.9% |  |
| effects of 5% to 10% | none | 0.0% | 0.1% |  |
| effects of 5% to 10% | lin | 0.0% | 0.2% |  |
| effects of 5% to 10% | cupac | 0.0% | 0.2% |  |
| control group 4 times the variant's | none | 0.0% | 0.1% |  |
| control group 4 times the variant's | lin | 0.0% | 0.1% |  |
| control group 4 times the variant's | cupac | 0.0% | 0.1% |  |
| 3 variants | none | 2.1% | 2.1% |  |
| 3 variants | lin | 2.2% | 2.2% |  |
| 3 variants | cupac | 2.3% | 2.2% |  |
| rates of 1% and 0.5% | none | 0.2% | 0.1% |  |
| rates of 1% and 0.5% | lin | 0.1% | 0.1% |  |
| rates of 1% and 0.5% | cupac | 0.1% | 0.1% |  |
| fee and activity unrelated | none | 0.0% | 0.2% |  |
| fee and activity unrelated | lin | 0.0% | 0.2% |  |
| fee and activity unrelated | cupac | 0.0% | 0.2% |  |
| 100 branches per group | none | 0.0% | 0.1% |  |
| 100 branches per group | lin | 0.0% | 0.1% |  |
| 100 branches per group | cupac | 0.0% | 0.1% |  |
| effects of 1% to 2%, large groups | none | 0.3% | 1.8% |  |
| effects of 1% to 2%, large groups | lin | 0.2% | 1.8% |  |
| effects of 1% to 2%, large groups | cupac | 0.2% | 1.8% |  |
| no effect, 1 variant | none | 4.6% | 5.1% | 4.6% |
| no effect, 1 variant | lin | 4.6% | 5.0% | 4.6% |
| no effect, 3 variants | none | 4.5% | 4.3% | 4.7% |
| no effect, 3 variants | lin | 4.5% | 4.6% | 4.7% |
| no effect, 5 variants | none | 3.8% | 4.6% | 4.4% |
| no effect, 5 variants | lin | 4.2% | 4.6% | 4.4% |
| 1 of 3 variants works | none | 3.6% | 3.2% | 3.2% |
| 1 of 3 variants works | lin | 3.8% | 3.2% | 3.4% |
| works in one region only | none | 4.4% | 3.2% | 4.0% |
| works in one region only | lin | 4.4% | 3.2% | 4.0% |
| only the fee per transaction rises | none | 4.4% | 2.3% | 3.1% |
| only the fee per transaction rises | lin | 4.6% | 2.4% | 3.2% |
| improves nothing, safe, 1 variant | lin | 4.9% | 0.0% |  |
| improves nothing, safe, 5 variants | lin | 4.2% | 0.0% |  |
| improves nothing, safe, 3 primary metrics, 3 variants | lin | 4.0% | 0.0% |  |
| one improves nothing, one harms, one is good | lin | 4.6% | 0.0% |  |
| 500 customers per group | none | 0.3% | 0.3% |  |
| 500 customers per group | lin | 0.4% | 0.4% |  |
| 500 customers per group | cupac | 0.3% | 0.3% |  |
| 10 branches per group | none | 0.0% | 0.2% |  |
| 10 branches per group | lin | 0.0% | 0.2% |  |
| 10 branches per group | cupac | 0.0% | 0.2% |  |
| rates of 0.1% | none | 4.0% | 3.4% |  |
| rates of 0.1% | lin | 3.9% | 3.9% |  |
| rates of 0.1% | cupac | 3.9% | 3.9% |  |
| customers without transactions left out | none | 4.3% | 0.0% |  |
| customers without transactions left out | lin | 4.0% | 0.0% |  |
| adjusted by boosted trees (the default for CUPAC) | cupac | 0.0% | 0.2% |  |

## Harmful variants

A variant whose harm is exactly the margin. "No significant harm" is the habit of calling a guardrail safe when its ordinary test finds nothing.

| world, adjust, metric, variant | guardrail holds | "no significant harm" |
|---|---|---|
| complaints, 0.5 points, none, complained, v1 | 1.9% | 60.3% |
| complaints, 0.5 points, lin, complained, v1 | 1.9% | 60.2% |
| complaints, 25%, none, complained, v1 | 1.9% | 60.3% |
| complaints, 25%, lin, complained, v1 | 1.9% | 60.2% |
| complaints from 0.5%, 50%, none, complained, v1 | 2.1% | 10.9% |
| complaints from 0.5%, 50%, lin, complained, v1 | 2.1% | 10.9% |
| transactions, 5%, none, transactions, v1 | 2.5% | 42.4% |
| transactions, 5%, lin, transactions, v1 | 2.6% | 19.8% |
| fees per transaction, 5%, none, fees / transactions, v1 | 2.5% | 35.2% |
| fees per transaction, 5%, lin, fees / transactions, v1 | 2.6% | 30.0% |
| every variant at the margin, 3 variants, lin, complained, v1 | 0.4% | 60.6% |
| every variant at the margin, 3 variants, lin, complained, v2 | 0.5% | 60.7% |
| every variant at the margin, 3 variants, lin, complained, v3 | 0.5% | 61.1% |
| every variant at the margin, 5 variants, lin, complained, v1 | 0.3% | 60.4% |
| every variant at the margin, 5 variants, lin, complained, v2 | 0.2% | 60.2% |
| every variant at the margin, 5 variants, lin, complained, v3 | 0.2% | 60.9% |
| every variant at the margin, 5 variants, lin, complained, v4 | 0.3% | 60.8% |
| every variant at the margin, 5 variants, lin, complained, v5 | 0.2% | 61.0% |
| harmful in 1 of 3 guardrails, 3 variants, lin, complained, v1 | 0.4% | 60.6% |
| harmful in 1 of 3 guardrails, 3 variants, lin, complained, v2 | 0.5% | 60.7% |
| harmful in 1 of 3 guardrails, 3 variants, lin, complained, v3 | 0.5% | 61.1% |
| one improves nothing, one harms, one is good, lin, complained, v2 | 0.5% | 8.0% |

## Wrong decisions

A "go" for any variant that improves no primary metric or harms a guardrail by its margin or more. By habit: "go" when any metric is better at p < 0.05 and no guardrail is worse at p < 0.05. Settings with 0.0% twice are left out.

| world, adjust | `ABTest` verdict | by habit |
|---|---|---|
| no effect, none | 2.3% | 9.3% |
| no effect, lin | 2.2% | 9.8% |
| no effect, cupac | 2.2% | 9.8% |
| 3 variants, none | 0.9% | 9.1% |
| 3 variants, lin | 1.0% | 9.7% |
| 3 variants, cupac | 1.0% | 9.6% |
| no effect, 1 variant, none | 2.4% | 9.3% |
| no effect, 1 variant, lin | 2.1% | 9.8% |
| no effect, 3 variants, none | 2.0% | 22.6% |
| no effect, 3 variants, lin | 2.2% | 23.9% |
| no effect, 5 variants, none | 1.9% | 31.8% |
| no effect, 5 variants, lin | 2.1% | 33.0% |
| 1 of 3 variants works, none | 1.7% | 16.7% |
| 1 of 3 variants works, lin | 1.9% | 17.7% |
| works in one region only, none | 2.1% | 17.0% |
| works in one region only, lin | 2.2% | 17.3% |
| complaints, 0.5 points, none | 1.8% | 59.0% |
| complaints, 0.5 points, lin | 1.8% | 59.2% |
| complaints, 25%, none | 1.8% | 59.0% |
| complaints, 25%, lin | 1.9% | 59.2% |
| complaints from 0.5%, 50%, none | 2.1% | 10.9% |
| complaints from 0.5%, 50%, lin | 2.0% | 10.9% |
| transactions, 5%, none | 2.4% | 41.7% |
| transactions, 5%, lin | 2.5% | 19.5% |
| fees per transaction, 5%, none | 2.5% | 34.5% |
| fees per transaction, 5%, lin | 2.5% | 29.4% |
| every variant at the margin, 3 variants, lin | 1.3% | 82.7% |
| every variant at the margin, 5 variants, lin | 1.1% | 89.5% |
| harmful in 1 of 3 guardrails, 3 variants, lin | 1.2% | 81.4% |
| improves nothing, safe, 1 variant, lin | 2.5% | 2.4% |
| improves nothing, safe, 5 variants, lin | 2.2% | 8.5% |
| improves nothing, safe, 3 primary metrics, 3 variants, lin | 2.0% | 14.3% |
| one improves nothing, one harms, one is good, lin | 2.4% | 9.8% |
| rates of 0.1%, none | 1.9% | 7.8% |
| rates of 0.1%, lin | 1.8% | 8.3% |
| rates of 0.1%, cupac | 1.8% | 8.2% |
| no effect, 10 looks at the results, none | 2.5% |  |
| no effect, 10 looks at the results, lin | 2.8% |  |
| customers without transactions left out, none | 1.2% | 3.5% |
| customers without transactions left out, lin | 2.1% | 5.8% |

## Verdicts

How often each variant got each verdict.

| world | variant | go | no go | cannot say | do not use |
|---|---|---|---|---|---|
| every variant at the margin, 3 variants | v1 | 0.4% | 0.5% | 99.1% | 0.1% |
| every variant at the margin, 3 variants | v2 | 0.5% | 0.4% | 99.1% | 0.1% |
| every variant at the margin, 3 variants | v3 | 0.5% | 0.3% | 99.1% | 0.1% |
| every variant at the margin, 5 variants | v1 | 0.3% | 0.4% | 99.2% | 0.1% |
| every variant at the margin, 5 variants | v2 | 0.2% | 0.2% | 99.5% | 0.1% |
| every variant at the margin, 5 variants | v3 | 0.2% | 0.3% | 99.3% | 0.1% |
| every variant at the margin, 5 variants | v4 | 0.3% | 0.3% | 99.4% | 0.1% |
| every variant at the margin, 5 variants | v5 | 0.2% | 0.3% | 99.5% | 0.1% |
| harmful in 1 of 3 guardrails, 3 variants | v1 | 0.4% | 0.5% | 99.1% | 0.1% |
| harmful in 1 of 3 guardrails, 3 variants | v2 | 0.4% | 0.4% | 99.1% | 0.1% |
| harmful in 1 of 3 guardrails, 3 variants | v3 | 0.4% | 0.3% | 99.2% | 0.1% |
| improves nothing, safe, 1 variant | v1 | 2.5% | 2.4% | 95.0% | 0.1% |
| improves nothing, safe, 5 variants | v1 | 0.6% | 0.7% | 98.6% | 0.1% |
| improves nothing, safe, 5 variants | v2 | 0.6% | 0.4% | 98.9% | 0.1% |
| improves nothing, safe, 5 variants | v3 | 0.6% | 0.5% | 98.8% | 0.1% |
| improves nothing, safe, 5 variants | v4 | 0.5% | 0.7% | 98.8% | 0.1% |
| improves nothing, safe, 5 variants | v5 | 0.7% | 0.4% | 98.8% | 0.1% |
| improves nothing, safe, 3 primary metrics, 3 variants | v1 | 0.8% | 0.7% | 98.4% | 0.1% |
| improves nothing, safe, 3 primary metrics, 3 variants | v2 | 0.8% | 0.7% | 98.4% | 0.1% |
| improves nothing, safe, 3 primary metrics, 3 variants | v3 | 0.7% | 0.7% | 98.5% | 0.1% |
| one improves nothing, one harms, one is good | v1 | 1.9% | 2.4% | 95.6% | 0.1% |
| one improves nothing, one harms, one is good | v2 | 0.5% | 0.7% | 98.7% | 0.1% |
| one improves nothing, one harms, one is good | v3 | 86.1% | 0.0% | 13.8% | 0.1% |

## Two mistakes this avoids or cannot see

- **Treating every transaction as independent** declares a difference in fees per transaction at 5% when there is none in 31.5% to 33.1% of tests (43 cases).
- **Looking at a running test ten times** and stopping at the first "go": a wrong "go" in 10.8% of tests of a variant without effect. `ABTest` is made for one analysis at the planned end, and cannot notice this.
