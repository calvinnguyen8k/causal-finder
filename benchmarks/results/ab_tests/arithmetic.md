# Does the arithmetic agree with other libraries?

causal-finder 0.4.0, statsmodels 0.15.0, tea-tasting 2.0.0. Produced by `python benchmarks/ab_tests/run.py arithmetic`. Design: docs/design.md, Section 10.13.

## Pass mark

| # | question | result |  | where |
|---|---|---|---|---|
| 6 | Does the arithmetic agree? | largest relative difference 8.0e-12 over 2060 comparisons (mark: 1e-8) | pass | HC2: effects, against statsmodels |

## Every comparison

| what | against | numbers compared | largest relative difference |
|---|---|---|---|
| HC2: effects | statsmodels | 120 | 8.0e-12 |
| HC2: standard errors | statsmodels | 120 | 5.0e-15 |
| Lin with HC2: effects | statsmodels | 120 | 1.1e-12 |
| Lin with HC2: standard errors | statsmodels | 120 | 6.8e-15 |
| ratio: effects | tea-tasting | 40 | 5.4e-14 |
| ratio: interval widths | tea-tasting | 40 | 7.7e-15 |
| holm: adjusted p-values | statsmodels | 500 | 0.0e+00 |
| bh: adjusted p-values | statsmodels | 500 | 2.4e-16 |
| by: adjusted p-values | statsmodels | 500 | 2.3e-16 |

P-values of `ABTest` are not in this table: a finding has to pass both Welch's and Student's t test, which no reference library does in one step. `tests/test_ab.py` compares them with scipy.
