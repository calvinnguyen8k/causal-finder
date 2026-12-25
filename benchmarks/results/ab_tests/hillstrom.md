# A/B tests on real customers: Hillstrom

causal-finder 0.4.0. Produced by `python benchmarks/ab_tests/run.py hillstrom`. Design: docs/design.md, Section 10.13.

Hillstrom's e-mail test: 64,000 customers of a clothing shop, 2008, in three groups at random (no e-mail, a men's or a women's e-mail). Outcomes: a visit and spend within two weeks.

## Pass mark

| # | question | result |  | where |
|---|---|---|---|---|
| 7 | Does it hold on real customers? | a false difference in 4.7% to 5.4% of 10,000 random splits (mark: 4% to 6%) | pass | visit 4.7%, spend 5.4%, spend / visit 5.3% |

Only the customers without an e-mail, cut into two random halves, again and again. Nobody was treated differently, so every difference at 5% is false. This tests false findings only: no real test comes with a known true effect. Hillstrom is development data; earlier versions were tried on it.

## The real test

The three groups as they were. Primary metric: visits. Guardrail: spend per customer may fall by at most 10% of the control's.

| variant | verdict | why |
|---|---|---|
| men's e-mail | go | visit improved; every guardrail holds; spend rests on few events or customers, see the relative_error check |
| women's e-mail | go | visit improved; every guardrail holds; spend rests on few events or customers, see the relative_error check |

| metric | variant | role | difference | 95% interval | finding |
|---|---|---|---|---|---|
| visit | men's e-mail | primary | +0.0766 | +0.0700 to +0.0832 | improved |
| visit | women's e-mail | primary | +0.0452 | +0.0389 to +0.0516 | improved |
| spend | men's e-mail | guardrail | +0.7693 | +0.4847 to +1.0539 | holds |
| spend | women's e-mail | guardrail | +0.4240 | +0.1687 to +0.6794 | holds |
| spend / visit | men's e-mail | secondary | +1.6306 | -0.3046 to +3.5659 | unclear |
| spend / visit | women's e-mail | secondary | +0.9631 | -0.9942 to +2.9204 | unclear |
