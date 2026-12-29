# causal-finder

Find causes, measure effects, simulate what's next.

**Did your model create more conversions, or just find customers who would convert anyway?**

In 2,000 simulated campaign tests with contaminated holdouts, a targeting model's
campaign group converted **7.55 percentage points** more often than the rule's.
Yet the model added almost nothing: the true effect of its targeting was **−0.22 points**,
and causal-finder estimated **−0.26 points** on average (ITT, explained below).

[Run the example in Colab](https://colab.research.google.com/github/calvinnguyen8k/causal-finder/blob/main/examples/campaign_targeting_paradox.ipynb)
· [See the benchmark and assumptions](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/campaign_shortcuts.md)
· [Documentation](https://calvinnguyen8k.github.io/causal-finder/)
· [Install](#install)

A Python library for the whole causal workflow: simulate data whose causal
truth is known, discover structure, analyse campaign and A/B tests, estimate
effects (ATE, CATE, ITE, uplift), answer unit-level counterfactuals, and
simulate scenarios and agents, with validation built into every result. The architecture is in
[docs/design.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/design.md).

[![PyPI](https://img.shields.io/pypi/v/causal-finder)](https://pypi.org/project/causal-finder/)
[![Python](https://img.shields.io/pypi/pyversions/causal-finder)](https://pypi.org/project/causal-finder/)
[![tests](https://github.com/calvinnguyen8k/causal-finder/actions/workflows/test.yml/badge.svg)](https://github.com/calvinnguyen8k/causal-finder/actions/workflows/test.yml)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](https://github.com/calvinnguyen8k/causal-finder/blob/main/LICENSE)

**Status:** alpha. Simulation, discovery, campaign and A/B tests, effect estimation,
counterfactuals, scenarios and policy, network effects, validation and
evaluation are all in place, and every method is tested against known truth.
The API may still change between minor versions. See the
[changelog](https://github.com/calvinnguyen8k/causal-finder/blob/main/CHANGELOG.md).

## Why causal-finder

**Measure what your campaign and your targeting model really added, and check
the method against a known answer first.**

Say a rule picks some customers for a campaign and a model picks others, and
each group keeps a random holdout that should not be contacted. The test asks
two questions: did the campaign work, and does the model pick better customers
than the rule?

|  | Holdout | Campaign |
|---|---|---|
| **Picked by the rule** | B1 | B2 |
| **Picked by the model** | B3 | B4 |

The tempting comparison is B4 against B2: whose campaign group converted more?
It can be wrong in both directions. We simulated 2,000 tests of each kind
below, where the true answer is known:

| If the model picks... | True model effect (ITT) | B4 − B2 says | causal-finder says (ITT) |
|---|---|---|---|
| customers the campaign persuades | **+3.3 points** | −0.2 points: a good model looks useless | +3.4 points; the 95% interval contains the truth in 95% of tests |
| customers who would have bought anyway | **−0.2 points** | +7.5 points: a model that adds nothing looks like a winner in every test | −0.3 points; the 95% interval contains the truth in 94% of tests, and 2% of tests call this model a winner |

Points are percentage points of conversion. Some holdouts were contacted by
mistake, as happens in practice. Dropping those customers, another common
shortcut, overstated the good model's effect of contact by 0.8 points. Setup
and full results:
[campaign_shortcuts.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/campaign_shortcuts.md).

Here is one such test, from data to answer:

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

# 40,000 simulated customers; 5% of the rule's holdouts and 15% of the model's were contacted anyway
ds = cf.simulate.worlds.campaign_2x2(
    holdout_share=0.2, contamination={"rule": 0.05, "model": 0.15}, contamination_by="baseline", random_state=0
)
res = CampaignEstimator(ds.design, adjust="lin").fit(ds.data).estimate()

print(res.verdict()["verdict"])  # "adds" for the rule's campaign, for the model's, and for the model over the rule
rows = [
    "model effect (model - rule), rollout",  # decide on this one: +5.2 points (2.4 to 8.1)
    "model effect (model - rule), ITT",  # (B4 - B3) - (B2 - B1), contacted holdouts included: +4.2 points (2.7 to 5.7)
    "campaign groups (model - rule)",  # B4 - B2: -0.1 points, and marked causal=False
]
print(res.table().loc[rows, ["estimate", "ci_low", "ci_high", "causal"]])
print(ds.truth.interaction["rollout"], ds.truth.interaction["itt"])  # the truth: +4.2 and +3.4 points
for check in res.diagnostics.warnings():  # who was contacted by mistake, and what that affects
    print("-", check.message)
```

**Which number decides?** To choose who gets the campaign from now on, read the
**rollout** row: the campaign against contacting nobody. Nobody can know how
strongly the contacted holdouts responded, so its interval covers a range of
answers (from not at all to twice as strongly as the others). The ITT is the
effect of being assigned to the campaign in this test. It is a valid number,
but contacted holdouts make it too small, by more in the group that leaked
more. To use your own data, see the
[campaign README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md).

### What sets it apart

Other libraries cover parts of this, often in more depth. This is what each
one offers out of the box:

| | causal-finder | DoWhy | EconML | CausalML | DoubleML |
|---|---|---|---|---|---|
| Rule-versus-model campaign test with contacted holdouts | **one estimator** | build from parts | build from parts | build from parts | build from parts |
| Power and sample size for that test | **yes** | – | – | – | – |
| Time to churn, with customers still active (censoring) | **yes** | – | – | – | – |
| Who gets which offer | **within a budget and per-offer limits** | – | policy trees and forests | offer costs, no budget | policy trees |
| Direct and spillover effects on a network | **yes** | – | – | – | – |
| What one customer would have done (structural counterfactuals) | yes | yes | – | probability bounds | – |
| Finding the causal graph | built in | through other packages | – | – | – |
| Sensitivity to hidden confounding | yes | yes | yes | yes | yes |
| Causal forests | – | through EconML | yes | yes | – |
| Required dependencies | **4** | 13 | 11 | 18 | 10 |

Checked on 23 December 2026 (still the newest versions on 28 December) in the source code of DoWhy 0.14, EconML 0.17.1,
CausalML 0.18.0 and DoubleML 0.11.5. "–" means we found no built-in
support. "Build from parts" means the library has the instrumental-variable or
regression pieces, and you combine the four groups yourself. If something here
is wrong or out of date, please
[open an issue](https://github.com/calvinnguyen8k/causal-finder/issues).

### The evidence

| Claim | Result | Source |
|---|---|---|
| Campaign effects are right | On 50 contaminated tests, the 95% interval for the model effect covers the truth in 96%. DoWhy gives the same estimates once you assemble the four groups by hand, so the gain is less work and built-in checks, not a different number. | [suite v2](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md) |
| Contacted holdouts don't create false winners | With 2,000 tests in each of 611 settings (461 simulated, 150 built from the real customers of Hillstrom's e-mail test and Criteo's advertising tests), a model that adds nothing was declared a winner in at most 3.1% of tests, as long as contacted holdouts responded at most twice as strongly as other customers. Reading the ITT instead, it was in up to 86%. Of seven pass marks fixed beforehand, six passed and one was missed narrowly: 93.2% coverage in one simulated setting, against 93.5%. Criteo was opened only once, after the code was final. The price is a wider interval, so a test with leaks needs more customers. The leaks were built by us. | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/simulation.md), [Hillstrom](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/hillstrom.md), [Criteo](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/criteo.md), [planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/leaky_holdouts/planner.md) |
| A/B test verdicts rarely approve a harmful or useless variant | In 10,000 simulated tests in each of 27 settings, a wrong "go" came in at most 2.5% of tests. The common habit (any metric significantly better, none significantly worse) was wrong in up to 90%, in the hardest setting: five variants, each exactly at the largest accepted harm. Six of seven pass marks fixed beforehand passed. The planner missed its mark: for ratio metrics it promised up to 1.8 points too much power. | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/simulation.md), [planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/planner.md), [real customers](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/ab_tests/hillstrom.md) |
| Looking at an A/B test every day does not add false winners | With 28 or 56 daily looks and 10,000 simulated tests in each of 11 settings, a metric without an effect showed a finding in at most 5.6% of tests. The common habit of looking every day at p < 0.05 gave 18% to 41%. Between random halves of Hillstrom's real customers: at most 5.1%. Six of eight pass marks fixed beforehand passed. The planner missed its mark, with up to 2.3 points too much power, and one of ten limits differs from its published value in the sixth decimal. | [simulated](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/simulation.md), [planner](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/planner.md), [limits](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/arithmetic.md), [real customers](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/running_tests/hillstrom.md) |
| Intervals mean what they say | Coverage of 95% intervals is within the expected range in all 19 setups tested | [coverage](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/estimation_coverage.md) |
| Uplift ranking is strong on simulated offers | The DR learner's ranking score (Qini against the truth, 1 is perfect) is 0.99, against 0.80 to 0.94 for EconML and CausalML. On the real Hillstrom e-mail test there is no detectable difference. | [suite v2](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md), [real data](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/r1/LEADERBOARD.md) |
| It can come close to a real experiment's answer, but not always | On LaLonde's job-training data with CPS controls, AIPW lands $139 from the experiment's $1,794. With PSID controls, where the groups barely overlap, it is $2,150 too high. The overlap check warns in both cases. | [real data](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/r1/LEADERBOARD.md) |
| Average effects match the leaders | On the confounded churn task, no detectable difference from EconML or DoWhy | [suite v2](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md) |

The campaign, churn and offer results come from causal-finder's own simulated
worlds, not from live campaigns.

### When to use something else

- **You need one mature, widely used estimator.** EconML, DoWhy, CausalML and
  DoubleML have been around longer. causal-finder is alpha.
- **You need a method we don't have:** causal forests (EconML, CausalML),
  neural models (CausalML), difference in differences or regression
  discontinuity (DoubleML), or root-cause analysis (DoWhy).
- **Treated and untreated customers barely overlap and you need the average
  effect.** On that task our default AIPW has a larger error (0.085) than
  CausalML's X-learner (0.046).

## Install

```bash
pip install causal-finder
```

Python 3.11 or newer. The core dependencies are NumPy, SciPy, pandas and
scikit-learn only. Optional extras add more:

```bash
pip install "causal-finder[viz]"     # graph export to networkx (Graph.to_networkx)
pip install "causal-finder[spark]"   # Spark execution backend (needs Java 17+)
pip install "causal-finder[mlflow]"  # MLflow logging of results and benchmarks
```

The package installs as `causal-finder` and imports as `causal_finder`:

```python
import causal_finder as cf

print(cf.__version__)
```

## What's inside

| Area | Methods | Guide |
|---|---|---|
| Campaign tests | Rule-versus-model campaign tests with contacted holdouts (`CampaignEstimator`): ITT, CACE and rollout effects, and a plain verdict; power and sample size before the test | [experiments](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/experiments.md) |
| A/B tests | One control and any number of variants (`ABTest`): rates, means and ratios such as fees per transaction, guardrails with a stated margin, corrections for several metrics and variants, segments, and one verdict per variant; CUPED and CUPAC adjustment; daily looks at a running test that keep the promised error rate (`monitor`); a `report` of the whole test | [A/B tests](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#abtest-one-control-any-variants-several-metrics) |
| Average effects | Difference in means, regression adjustment, IPW, AIPW, double machine learning, IV (2SLS, Wald) | [estimation](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/estimation.md) |
| Time to churn | Kaplan-Meier contrasts, inverse probability of censoring weighting, and a doubly robust estimator | [survival](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/survival.md) |
| Uplift modelling | S, T, X, R and DR meta-learners for any number of offers; Qini, AUUC and uplift at top k%; calibration checks; next best offer per customer | [uplift](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/uplift.md) |
| Policy | Who gets which offer under a budget and per-offer limits; the value of any policy on held-out customers | [policy](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/policy.md) |
| Counterfactuals | Abduction, action and prediction for individual units; probability of causation bounds; intervals for individual effects | [counterfactuals](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/counterfactuals.md) |
| Futures | Scenario simulation over time, backtesting | [futures](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/futures.md) |
| Networks | Direct, spillover, total and overall effects with network-aware variance | [agents](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/agents.md) |
| Discovery | PC, GES, DirectLiNGAM, ICA-LiNGAM, VARLiNGAM, NOTEARS, Granger, bootstrap ensembles | [discovery](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/discovery.md) |
| Identification | Whether a graph lets you measure an effect, and what to adjust for | [core](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/core/README.md#identification) |
| Simulation | Structural causal models with mixed types, time lags, hidden confounders, interventions and network spillover; ready-made next-best-offer, churn, campaign and A/B test worlds with the true effects stored | [simulate](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/simulate/README.md) |
| Validation | Overlap checks, sensitivity analysis, refutation tests, interval coverage studies | [sensitivity](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/sensitivity.md), [validate](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/validate/README.md) |
| Evaluation | SHD, edge precision and recall, bias and RMSE against the truth, PEHE, policy value | [evaluate](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/evaluate/README.md) |
| Scale and tracking | The same results on one core, on all cores (joblib) or on Spark; MLflow logging | [scale](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/scale.md) |

The examples in the guides run as written (CI runs them all), and the guides say
what each method assumes and when it fails.

## Examples

The examples use synthetic banking worlds, because these are the problems the
library was built for. No real customer data is involved, and the true effects
are stored with the data, so you can check every answer. What each world
contains is in the
[simulate README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/simulate/README.md#ready-made-worlds).

- A **campaign test** checks whether a marketing campaign works: from the
  customers picked for it, a random holdout group is not contacted, and the
  two groups are compared. The example is in *Why causal-finder*, above.
- An **A/B test** puts customers at random into a control group and one or
  more variants, and compares them.
- **Churn** is a customer leaving: closing their accounts or moving their
  money elsewhere. Banks try to prevent it with retention offers, such as a
  waived fee.
- **Next best action (NBA)** and **next best offer (NBO)** mean choosing, for
  each customer, the one action (NBA) or product offer (NBO) that does the
  most good compared with doing nothing, or choosing nothing.

To use your own data, put it in
`cf.CausalData(df, treatment=..., outcome=..., covariates=[...])`. Covariates
must be measured before the treatment. `ABTest` needs only `covariates`, because
you name the groups and metrics in the test itself.

### A/B test: which variant should go live?

Two offers are tested against a control. Both raise conversion, but offer B
also doubles complaints. You name what a variant should improve (the primary
metric) and what it must not harm (a guardrail, with the largest harm you
would accept):

```python
import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio, report

# 60,000 simulated customers: both offers raise conversion from 10% to 12%; offer_b takes complaints from 2% to 4%
ds = cf.simulate.worlds.ab_test(
    n=60_000, shares={"control": 0.5, "offer_a": 0.25, "offer_b": 0.25},
    lifts={"offer_a": {"converted": 0.2}, "offer_b": {"converted": 0.2, "complained": 1.0}}, random_state=0,
)
test = ABTest(
    group="variant", control="control",
    primary=[Metric("converted")],
    guardrails=[Metric("complained", better="lower", margin=0.005)],  # at most 0.5 points more complaints
    secondary=[Ratio("fees", "transactions")],  # total fees / total transactions
    planned_shares=ds.planned_shares, adjust="lin",
)
res = test.fit(ds.data).estimate()

print(res.verdict())  # offer_a: go. offer_b: no go, because the complaints guardrail is breached
print(res.table()[["role", "estimate", "ci_low", "ci_high", "finding"]])  # offer_a: +1.8 points (1.2 to 2.4)
print(ds.truth.table)  # the true effects: +2 points of conversion for both
print(report(res))  # the whole test as one readout, in Markdown
```

"Go" means that a primary metric improved, none got worse, every guardrail
holds, and the group sizes and balance show no problem. With several primary
metrics or variants, the findings are corrected for the number of comparisons.
The verdict assumes random assignment, that one customer's offer does not affect
another's outcome, and one analysis at the planned end: looking every day and
stopping when it looks good breaks it. To look every day and stop early, use
[`test.monitor`](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#abtestmonitor-look-every-day-and-stop-early).
To plan such a test, see
[planning an A/B test](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/experiments/README.md#planning-an-ab-test-several-variants-guardrails-and-ratios);
for counts, amounts and ratios the planner can promise about 2 points too much power.

### Churn: does a retention offer keep customers?

Offers were targeted on engagement and balance, so customers who got one differ
from those who did not, and a plain comparison is misleading. AIPW adjusts for
the traits that drove the targeting:

```python
import causal_finder as cf
from causal_finder.estimation import AIPW, SurvivalAIPW

# yes/no: did the customer leave within 6 months?
ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
print(ds.data.frame.groupby("offer")["churned_6m"].mean())  # plain comparison: a fee waiver looks like only -1.4 points
q = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))
est = AIPW(random_state=0).fit(ds.data, graph=ds.graph)  # adjustment set chosen from the graph
res = est.estimate(q)
print(res.estimate, res.ci())  # -3.6 points of churn (-4.8 to -2.4)
print(ds.truth.answer(q))  # the truth: -4.2 points
print(res.diagnostics)  # overlap, clipping, effective sample size, balance, nuisance fit
print(est.sensitivity(q).summary())  # how strong a hidden confounder must be to explain the effect away

# time to churn: customers whose follow-up ended early are censored, not counted as staying
ds = cf.simulate.worlds.churn(n=20_000, dropout=0.04, dropout_by=1.0, random_state=0)
q = cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0, measure="rmst")
res = SurvivalAIPW(random_state=0).fit(ds.data).estimate(q)
print(res.estimate, res.ci())  # months gained in the first 6: 0.15 (0.11 to 0.19)
print(ds.truth.answer(q))  # the truth: 0.12
```

Both assume that no unmeasured trait drives both the offer and churn. The data
cannot prove that. The sensitivity analysis says how strong such a trait would
have to be to explain the first result away.

### Next best offer: who should get which offer?

First an uplift model estimates how much each offer changes each customer's
chance of buying, and is checked on customers it has not seen. Then a policy
picks offers within a budget:

```python
import causal_finder as cf
from causal_finder.estimation import DRLearner, cate_calibration
from causal_finder.evaluate import uplift_report

# a test that gave each customer one of three offers, or none, at random
ds = cf.simulate.worlds.nba_nbo(n=20_000, randomized=True, random_state=1)
train, test = ds.data.split(0.5, random_state=0)
q = cf.Uplift("offer", "converted", arms=("credit_card", "personal_loan", "savings_plus"), control="none")
uplift = DRLearner(final_model="boosting", random_state=0).fit(train).estimate(q)
print(uplift.predict(test).head())  # predicted uplift of each offer against no offer, per customer
print(uplift_report(uplift, test))  # Qini, AUUC, uplift in the top 10%, per offer; refuses training rows
print(cate_calibration(uplift, test, arm="credit_card").summary())  # warns: real differences are 0.8 times those predicted

# who gets what, with at most 6 per customer to spend and loans for at most 10% of customers
train, test = train.with_roles(outcome="margin"), test.with_roles(outcome="margin")  # value minus the offer's cost
q = cf.Policy("offer", "margin", cost={"credit_card": 15, "personal_loan": 25, "savings_plus": 5},
              budget_per_unit=6.0, max_share={"personal_loan": 0.10})
policy = cf.futures.DRPolicyLearner(random_state=0).fit(train).estimate(q)
print(policy.assign(test, exact=True).value_counts())  # one offer, or none, each; meets both limits on this list
ev = cf.futures.evaluate_policies(
    test, {"learned": policy, "savings for all": "savings_plus"}, cost=q.cost, random_state=0
)
print(ev.estimate[["value", "mean_cost"]])  # margin and spend per customer, on held-out customers
print(ev.difference("learned", "savings for all"))  # +6.7 per customer (5.1 to 8.3)
```

Compare policies that cost about the same. The table also shows what the random
offers of the test did (`observed`): they earned 6.0 per customer and cost 11.3,
against 7.3 and 5.5 for the learned policy.

Qini, AUUC and uplift in the top 10% are valid only on randomised data. With
offers targeted in the past, the learner, the calibration check and the policy
values still work if the data hold every trait that drove both the targeting and
the outcome.

## Benchmark suite

[benchmarks/suite](https://github.com/calvinnguyen8k/causal-finder/tree/main/benchmarks/suite)
runs causal-finder, EconML, CausalML, DoWhy, causal-learn and lingam on the
same data and scores them against the known answer:

- **Simulated tasks:** nine named tasks with frozen seeds, compared in pairs
  with 95% intervals ([leaderboard](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md)).
  They are causal-finder's own simulators, so read the results as behaviour on
  these worlds, not on real data.
- **Real data:** LaLonde's job-training data, IHDP, the Hillstrom e-mail test
  and Sachs's protein signalling data, where the answer is known from an
  experiment, a simulated outcome or a reference graph
  ([leaderboard](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/r1/LEADERBOARD.md),
  [findings](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/suite/README.md#real-data-track-r1)).

The simulated datasets are archived on Zenodo under CC-BY-4.0, with a DOI for citing:
[10.5281/zenodo.25481018](https://doi.org/10.5281/zenodo.25481018) (suite v2) and
[10.5281/zenodo.25471833](https://doi.org/10.5281/zenodo.25471833) (suite v1).

## Development

To work on the library itself, install it from a clone of the repository:

```bash
git clone https://github.com/calvinnguyen8k/causal-finder.git
cd causal-finder
pip install -e ".[dev]"
pytest                    # fast suite
pytest -m slow            # large Monte Carlo checks
pytest -m reference       # comparisons with reference libraries ("reference" extra)
```

Changes go in through pull requests; CI runs the tests on Linux, macOS and
Windows.

## Documentation

The [documentation website](https://calvinnguyen8k.github.io/causal-finder/) has an introduction, a tutorial for each question, the
guides, a page for each part of the package, a glossary and the API reference. Its
pages are in [docs/](https://github.com/calvinnguyen8k/causal-finder/tree/main/docs) and every example in them runs in CI. To
build it yourself, from a clone of the repository:

```bash
pip install -e ".[docs]"
mkdocs serve   # http://127.0.0.1:8000
```

The first build takes a few minutes, because it runs every example to show its
output. `DOCS_OUTPUT=off mkdocs serve` skips that.

All worlds are synthetic. No real customer data, schemas or business details
are used anywhere in this project.

## Licence

Apache-2.0. See [LICENSE](https://github.com/calvinnguyen8k/causal-finder/blob/main/LICENSE) and [NOTICE](https://github.com/calvinnguyen8k/causal-finder/blob/main/NOTICE).
