# Policies: who should get which offer

A policy gives each customer one arm: one of several offers, or nothing. Its
value is the mean outcome if every customer got the arm the policy gives
them, `V(pi) = E[Y(pi(X))]`. causal-finder learns policies from data under a
budget and per-offer limits, and estimates the value of any fixed policy on
held-out rows with an interval (design.md, Section 4.6 and Phase 5). In
banking this is **next best offer** (NBO) or **next best action** (NBA). The
examples use the synthetic `nba_nbo` world, where `margin` is the value of
any product taken up minus the offer's cost; see
[the banking examples](introduction/example-worlds.md#the-banking-examples-churn-next-best-offer-campaign-tests).

```python
import causal_finder as cf

ds = cf.simulate.worlds.nba_nbo(n=40_000, random_state=1)  # four arms; "none" is the control
data = ds.data.with_roles(outcome="margin")                # value net of the offer's cost
train, test = data.split(0.5, random_state=0)

query = cf.Policy(
    "offer", "margin",
    cost={"credit_card": 15.0, "personal_loan": 25.0, "savings_plus": 5.0},
    budget_per_unit=6.0,                     # spend at most 6 per customer on average
    max_share={"personal_loan": 0.10},       # at most 10% of customers get a loan offer
)
res = cf.futures.DRPolicyLearner(random_state=0).fit(train).estimate(query)
print(res.estimate)                       # share of customers given each arm
print(res.assign(test.frame.iloc[:1000]))            # arms for new customers, by the learned rule
print(res.assign(test.frame.iloc[:5000], exact=True))  # meet the budget and limits exactly on this list

ev = cf.futures.evaluate_policies(test, {"learned": res, "loan for all": "personal_loan"}, cost=query.cost)
print(ev.estimate)                        # value, se, shares and mean cost per policy (and "observed")
print(ev.interval("learned", 0.9))
print(ev.difference("learned", "observed"))   # paired difference with an interval
```

## The query

`cf.Policy(treatment, outcome, arms=None, control=None, cost=None, budget_per_unit=None, max_share=None)`

- The objective is the mean `outcome`. To trade value against cost, use a
  net outcome such as margin. `cost` is only used by the budget.
- Constraints are per unit (average cost per customer, share of customers
  per arm), so a rule learned on one population carries to another of any
  size. A capacity of 5,000 loan offers in a list of 100,000 customers is
  `max_share={"personal_loan": 0.05}`.
- The control arm is always allowed, costs nothing and has no limit, so the
  constraints can always be met.
- `arms=` limits the arms the policy may use.

## Methods

| | `DRPolicyLearner` | `PolicyTree` |
|---|---|---|
| Gains | any CATE learner (default `DRLearner` with a boosted final model) | cross-fitted doubly robust scores |
| Policy | `argmax_k tau_k(x) - lambda cost_k - nu_k` | a depth-1 or depth-2 tree, found by exhaustive search |
| Budget | exact on the fitting rows (linear programme), prices carry the rule to new rows | a price on cost found by bisection; may leave part of the budget unspent |
| Per-arm shares | yes | no (raises; use `DRPolicyLearner`) |
| Reads as | a score per arm | a few if/else rules |

**Assignment under constraints.** With gains `G` (n x K),
`solve_assignment` maximises the mean gain subject to the average budget and
the shares. This is a linear programme (solved with HiGHS through SciPy); its
solution gives every unit one arm except at most one unit per binding
constraint, and those get the control arm, which keeps every constraint met.
The dual prices `lambda` (budget) and `nu_k` (shares) turn the solution into
a rule, `argmax_k G_k(x) - lambda cost_k - nu_k`, that applies to customers
not in the fitting data. On new data the rule meets the constraints in
expectation, not exactly; `assign(..., exact=True)` re-solves on a given list.
Problems above 2 million unit-arm pairs are refused: fit on a sample (the
prices carry over).

**Policy tree.** Each unit's doubly robust score for arm `k` is
`Gamma_k = mu_k(x) + 1{T=k} (Y - mu_k(x)) / e_k(x)`, with outcome and
propensity models cross-fitted, so the mean of `Gamma_{pi(x)}` estimates the
value of any policy `pi` (Athey and Wager, 2021). The tree with the largest
total score is found exhaustively over quantile split points (`n_bins` per
feature, every split point when a feature has fewer distinct values), using
2-D cumulative sums for depth 2. `min_leaf` (a share or a count) keeps leaves
from fitting a handful of units.

## Off-policy evaluation

`evaluate_policies(data, policies, ...)` cross-fits outcome and propensity
models on `data` and averages each policy's doubly robust scores (Dudik,
Langford and Li, 2011). The standard error is `sd(Gamma)/sqrt(n)`, and
`difference(a, b)` pairs the scores unit by unit. A policy can be a
`PolicyResult`, a `PolicyRule`, a function of the data frame, an array of
arms, or one arm for everyone. With `include_observed=True` the arms actually
given are added as `"observed"` (valued by the mean outcome).

For a constant policy the value difference against the control equals the
AIPW estimate of that ATE exactly (same folds and clipping), which the tests
check.

**Never on the training rows.** A policy chooses arms where the estimated
gains are high, including where they were overestimated by chance, so its
value on the rows it was learned from is optimistic. The learners do not
report a value; `evaluate_policies` raises `LeakageError` for rows a
`PolicyResult` was fitted on (matched by row label) unless
`allow_in_sample=True`, and then marks the result in-sample.

## What the checks show

Known truth comes from the NBA world's exact conditional means,
`cf.simulate.worlds.nba_expected_outcomes(X)` (the hidden intent is
integrated out), checked against Monte Carlo from the simulator. The true
optimum solves the same constraints on these means for 300,000 fresh units;
`ds.truth.policy_value(rule, "offer", "margin")` gives a policy's true value
by simulation and agrees with them.

- **Assignment** (tests/test_policy.py): on random problems the solution is
  feasible, never above the exact integer optimum (`scipy.optimize.milp`),
  below it by at most the rounded units, and its prices reproduce it.
- **Tree search**: equals brute force over the same split points at depth
  1 and 2; recovers a known depth-2 tree (root split on the right feature
  within 0.08 of the true threshold). Against EconML's `PolicyTree` on the
  same rewards (tests/test_reference_policy.py): equal welfare at depth 1;
  at depth 2 ours is at least as high in sample, as an exhaustive search
  must be against a greedy one.
- **Value intervals**: with one fixed learned policy and 300 fresh
  evaluation samples of 10,000 rows, the 90% intervals covered the true value
  90.0% (no constraints), 89.3% (budget and share) and 90.7% (loan for all)
  of the time, and the paired difference 90.7%; the reported standard error
  was within 5% of the spread of the estimates. A depth-2 tree policy: 92%
  over 150 samples. The slow test repeats this with 100 samples.
- **Regret**: benchmarks/policy.py, results in
  [benchmarks/results/policy.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/policy.md): 20
  training seeds of 20,000 rows, regret with a 95% interval over seeds. The
  default learner's mean regret was 0.91 of an optimum of 18.68 without
  constraints and 1.16 of 9.74 with the budget and share, meeting the
  budget on new units (true cost 5.88 against 6.0). In this world the
  X-learner gains had the lowest regret (about 0.6) and the DR learner with
  a linear final model did well under the budget (0.5) but worse without it
  (1.3); one world is not enough to change the default. The depth-2 tree
  gives up 1.2 (free) and 2.4 (budget) for being readable, and leaves part
  of the budget unspent (4.9 of 6.0).

## Assumptions and failure modes

- **No unmeasured confounding** given the covariates, and **positivity** for
  every arm a policy may give. Both the learning and the evaluation rely on
  them. With the NBA world's hidden intent switched on
  (`hidden_confounding=1.0`) the estimated value of the learned policy was
  about 11 too high (against a true value near 26) and the intervals never
  covered it, while the regret stayed moderate (see the benchmark): a
  confounded evaluation can look far better than it is.
- **Overlap**: `evaluate_policies` warns when more than 5% of units have a
  propensity below 0.05 for the arm their policy gives them; those values
  lean on the outcome model.
- **Same population**: the rule's budget and shares hold on the fitting rows
  and in expectation on similar populations, not exactly on a different
  list; use `exact=True` for a list.
- **No interference**: one customer's offer does not change another's
  outcome.
- **Gains, not ranks, matter under a budget**: with constraints the policy
  trades gains against cost, so a CATE model that ranks well but is badly
  calibrated can overspend value; check calibration
  (`cf.estimation.cate_calibration`) on held-out rows.
