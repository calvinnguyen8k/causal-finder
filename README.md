# causal-finder

**Did your model create more conversions, or just find customers who would convert anyway?**

In 2,000 simulated campaign tests with contaminated holdouts, a targeting model's
campaign group converted **7.55 percentage points** more often than the rule's.
Yet its true incremental assignment-effect advantage was **−0.22 points**;
causal-finder estimated **−0.26 points** on average.

[Run the interactive notebook](https://colab.research.google.com/github/calvinnguyen8k/causal-finder/blob/main/examples/campaign_targeting_paradox.ipynb)
· [See the benchmark and assumptions](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/campaign_shortcuts.md)
· [Install](#install)

Install with `pip install causal-finder` (Python 3.11+).

A Python library for the whole causal workflow: simulate data whose causal
truth is known, discover structure, estimate effects (ATE, CATE, ITE, uplift),
answer unit-level counterfactuals, and simulate scenarios and agents, with
validation built into every result. The architecture is in
[docs/design.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/design.md).

[![PyPI](https://img.shields.io/pypi/v/causal-finder)](https://pypi.org/project/causal-finder/)
[![Python](https://img.shields.io/pypi/pyversions/causal-finder)](https://pypi.org/project/causal-finder/)
[![tests](https://github.com/calvinnguyen8k/causal-finder/actions/workflows/test.yml/badge.svg)](https://github.com/calvinnguyen8k/causal-finder/actions/workflows/test.yml)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](https://github.com/calvinnguyen8k/causal-finder/blob/main/LICENSE)

**Status:** alpha. Simulation, discovery, effect estimation,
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

| If the model picks... | True assignment-effect advantage (ITT) | B4 − B2 says | causal-finder estimates (ITT) |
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

Checked on 23 December 2026 in the source code of DoWhy 0.14, EconML 0.17.1,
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

| Area | Methods |
|---|---|
| Simulation | Structural causal models with mixed types, time lags, hidden confounders, interventions and network spillover; ready-made next-best-offer, churn and campaign worlds with the true effects stored |
| Discovery | PC, GES, DirectLiNGAM, ICA-LiNGAM, VARLiNGAM, NOTEARS, Granger, bootstrap ensembles |
| Average effects | Difference in means, regression adjustment, IPW, AIPW, double machine learning, IV (2SLS, Wald), campaign experiments, survival effects (time to churn) |
| Uplift modelling | S, T, X, R and DR meta-learners for any number of offers; Qini, AUUC and uplift at top k%; calibration checks; next best offer per customer |
| Counterfactuals | Abduction, action and prediction for individual units; probability of causation bounds |
| Futures and policy | Scenario simulation over time, backtesting, policy learning under budgets |
| Networks | Direct, spillover, total and overall effects with network-aware variance |
| Validation | Overlap checks, sensitivity analysis, refutation tests, interval coverage studies |
| Evaluation | SHD, edge precision and recall, bias and RMSE against the truth, PEHE, policy value |

## The banking examples: churn, next best offer, campaign tests

The examples use three synthetic banking worlds, because these are the
problems the library was built for. They are invented: no real customer data,
schemas or business details.

- **Churn** is a customer leaving: closing their accounts or moving their
  money elsewhere. Banks try to prevent it with retention offers, such as a
  waived fee. Churn can be measured as yes/no ("left within 6 months") or as
  the time until the customer leaves.
- **Next best action (NBA)** and **next best offer (NBO)** mean choosing, for
  each customer, the one action (NBA) or product offer (NBO) that does the
  most good compared with doing nothing, or choosing nothing. Causally, it is
  an uplift question (how much does each offer change this customer's
  outcome?) followed by a policy (who gets which offer, within a budget). The
  `nba_nbo` world simulates the offer case.
- A **campaign test** checks whether a marketing campaign works: from the
  customers picked for it, a random holdout group is not contacted, and the
  two groups are compared.

| World | What it represents | Treatment | Outcome | The true effect |
|---|---|---|---|---|
| `churn` | customers who may leave; some get a retention offer, targeted on engagement and balance | `offer`: `none`, `fee_waiver`, `rate_bump` | `churned_6m` (1 if the customer left within 6 months); also time to churn (`churn`: `months_observed`, `churned`) | how the churn rate would change if every customer got the offer instead of none: a fee waiver lowers 6-month churn from about 14% to 10% |
| `nba_nbo` | customers given one of three product offers, or none, by a legacy targeting rule | `offer`: `none`, `credit_card`, `personal_loan`, `savings_plus` | `converted` (1 if the customer took up a new product); `margin` (its value minus the offer's cost) | each offer's uplift against no offer, for each customer and on average (a credit card offer raises conversion from about 7% to 17%), and the value of any rule that picks offers |
| `campaign_2x2` | a campaign where a business rule and a model each pick customers, each with a holdout; some holdouts are contacted anyway | assignment to the campaign (`group`) and actual contact (`contacted`) | `converted` | the campaign effect within each arm, and the model effect: how much more the campaign gains on the model's picks than on the rule's |

Offers in `churn` and `nba_nbo` are targeted, so a naive comparison is
confounded; `randomized=True` gives a randomised test and
`hidden_confounding=` adds an unobserved driver. The true effects come from
each simulated customer's own outcome under every offer, so they are exact
for the sample drawn. More in the
[simulate README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/simulate/README.md#ready-made-worlds).

## Quick look

```python
import causal_finder as cf

# A synthetic churn world: retention offers, churn as yes/no and as time to churn.
ds = cf.simulate.worlds.churn(n=20_000, hidden_confounding=0.5, random_state=0)
print(ds.data)  # observed columns, with roles (treatment, outcome, covariates)
print(ds.truth.admg)  # true graph over observed variables (hidden confounding as <->)

# Exact answers to causal questions, from the stored noise of every customer
print(ds.truth.answer(cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))))
print(ds.truth.answer(cf.SurvivalEffect("offer", "churn", ("rate_bump", "none"), horizon=12, measure="rmst")))
print(ds.truth.answer(cf.ITE("offer", "churned_6m", ("fee_waiver", "none"))))  # per customer

# Identification from a graph
g = cf.DAG(edges=["u -> t", "u -> y", "t -> m", "m -> y"])
print(cf.identify(g, "t", "y", hidden=["u"]))  # front-door through m

# Build your own world
from causal_finder.simulate import SCM, Linear, Threshold, simulate

scm = SCM({"z": Linear(), "t": Threshold({"z": 1.0}), "y": Linear({"t": 2.0, "z": 1.0})})
train, test = simulate(scm, 10_000, random_state=1, treatment="t", outcome="y").split(0.5, random_state=2)
```

## Discovery

```python
import causal_finder as cf
from causal_finder.discovery import PC, GES, DirectLiNGAM, BootstrapEnsemble
from causal_finder.simulate import linear_gaussian_scm, random_dag, simulate

# 8 variables, linear effects, uniform (non-Gaussian) noise; the true graph is stored
scm = linear_gaussian_scm(random_dag(8, random_state=0), noise="uniform", random_state=0)
ds = simulate(scm, 5_000, random_state=0)
print(ds.truth.graph)  # the answer: 8 edges, and x4 is unconnected

res = PC(alpha=0.01).fit(ds.data).estimate()
print(res.estimate)  # the equivalence class: x0 -- x3 and x0 -- x7 can point either way
print(cf.evaluate.score(res, ds.truth))  # shd 0.0: every edge right, scored against the true class

print(DirectLiNGAM().fit(ds.data).estimate().estimate)  # non-Gaussian noise orients every edge: all 8 right

ens = BootstrapEnsemble(GES(), n_bootstrap=50, random_state=0).fit(ds.data)
print(ens.estimate().estimate)  # consensus over 50 resamples: the true class again
print(ens.edge_frequencies_.head(10))  # how often each edge appeared; x4 -> x2 (0.30) is noise
```

PC reads each collider from all separating sets (`collider_rule="majority"`,
the default). With `collider_rule="standard"`, one test fooled by a
near-cancellation (`x2` and `x5` look independent given `x6`) orients
`x1 -> x2` backwards here, and the score shows `shd 1.0`.

PC, GES, a GES/PC hybrid, DirectLiNGAM, ICA-LiNGAM, NOTEARS, VAR-LiNGAM and
Granger, with mixed-type tests and scores, background knowledge and bootstrap
edge stability. What each assumes, how each fails, and the benchmark are in
[docs/discovery.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/discovery.md).

## Effect estimation

```python
import causal_finder as cf
from causal_finder.estimation import AIPW, DML

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
est = AIPW(random_state=0).fit(ds.data, graph=ds.graph)  # adjustment set chosen from the graph
res = est.estimate(cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none")))
print(res.estimate, res.ci())  # about -0.036 (-0.048, -0.024); the truth here is -0.042
print(res.diagnostics)  # overlap, clipping, effective sample size, balance, nuisance fit
print(est.estimate(cf.ATT("offer", "churned_6m", ("rate_bump", "none"))))  # same fit, another question
```

Difference in means, regression adjustment, IPW, AIPW and double machine
learning (interactive and partially linear models), with cross-fitting, any
number of arms, ATE/ATT/ATC, overlap and balance diagnostics, and Monte Carlo
coverage checks (`cf.validate.coverage_study`). Assumptions, failure modes,
coverage results and the comparisons with DoubleML, EconML and DoWhy are in
[docs/estimation.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/estimation.md).

## Uplift modelling

Which customers should get which offer? Uplift models estimate, for each customer,
how much an offer changes the outcome compared with no offer, and the metrics score
that ranking on held-out data.

```python
import causal_finder as cf
from causal_finder.estimation import DRLearner, cate_calibration
from causal_finder.evaluate import uplift_report

ds = cf.simulate.worlds.nba_nbo(n=16_000, random_state=5)
train, test = ds.split(0.5, random_state=0)
q = cf.Uplift("offer", "converted", arms=("credit_card", "personal_loan", "savings_plus"), control="none")
res = DRLearner(final_model="boosting", random_state=0).fit(train.data).estimate(q)

scores = res.predict(test.data)  # predicted uplift of each offer against no offer
best = scores.idxmax(axis=1).where(scores.max(axis=1) > 0, "none")  # next best offer per customer
print(uplift_report(res, test.data))  # Qini, AUUC, uplift in the top 10%, per offer; refuses training rows
print(cate_calibration(res, test.data, arm="credit_card").summary())  # BLP and GATES on held-out data
```

S, T, X, R and DR learners for any number of arms, DR pointwise intervals with
a linear final stage, Qini/AUUC/uplift-at-k, PEHE and policy value against the
truth, and a calibration check (best linear predictor and sorted group effects).
Details, failure modes and the comparisons with CausalML and EconML are in
[docs/uplift.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/uplift.md).

## Sensitivity and refutation

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
est = AIPW(random_state=0).fit(ds.data, graph=ds.graph)
s = est.sensitivity(cf.ATE("offer", "churned_6m", ("fee_waiver", "none")), benchmarks=["engagement"], data=ds.data)
print(s.summary())  # robustness value: how strong a hidden confounder must be to explain the effect away
q = cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))
print(cf.validate.refute(AIPW(random_state=0), ds.data, query=q, graph=ds.graph))  # placebo, random common cause, subsets
```

Omitted-variable bounds for AIPW and DML with any models (Chernozhukov et al.,
2022), Cinelli–Hazlett sensitivity for linear regression, E-values, and four
refuters. Each is checked against known truth and against DoubleML,
PySensemakr or DoWhy; see [docs/sensitivity.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/sensitivity.md).

## Campaign experiments

```python
import causal_finder as cf
from causal_finder.experiments import CampaignEstimator

# rule-selected and model-selected customers, each split into holdout and campaign;
# some holdouts were contacted anyway
ds = cf.simulate.worlds.campaign_2x2(holdout_share=0.2, contamination=0.1, contamination_by="baseline")
res = CampaignEstimator(ds.design, adjust="lin").fit(ds.data).estimate()
print(res.table())  # campaign effect per arm (ITT and CACE), model effect, descriptive rows labelled as such
```

The model effect is the interaction (B4 − B3) − (B2 − B1), not B4 − B2. ITT
stays valid whatever the contamination; the CACE (two-stage least squares
with assignment as the instrument, Anderson–Rubin sets when the first stage
is weak) recovers the effect of contact on compliers. Checks flag
contamination, who was contaminated, contamination gaps between arms, weak
first stages, imbalance and sample ratio mismatch. `TwoStageLS` and `Wald`
are also available on their own. All eight known-truth scenarios of the
design, and the comparisons with linearmodels and DoWhy, are in
[docs/experiments.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/experiments.md).

## Time to churn

```python
import causal_finder as cf
from causal_finder.estimation import SurvivalAIPW

ds = cf.simulate.worlds.churn(n=20_000, dropout=0.04, dropout_by=1.0)  # censoring that depends on engagement
q = cf.SurvivalEffect("offer", "churn", ("fee_waiver", "none"), horizon=6.0, measure="rmst")
print(SurvivalAIPW(random_state=0).fit(ds.data).estimate(q))  # months gained by month 6, censoring handled
```

Kaplan-Meier contrasts, inverse probability of censoring weighting and the
doubly robust estimator, for survival and risk at a horizon and restricted
mean survival time. Customers whose follow-up ended early are censored, not
counted as non-churners. Coverage, failure modes and the comparison with
lifelines are in [docs/survival.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/survival.md).

## Counterfactuals

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)
sub = ds.truth.admg.subgraph(["tenure", "segment", "log_balance", "engagement", "offer", "churned_6m"])
G = cf.DAG(sub.nodes, sub.edges)
f = ds.data.frame
churned = f.index[(f["offer"] == "none") & (f["churned_6m"] == 1)].tolist()
q = cf.Counterfactual(do={"offer": "fee_waiver"}, outcome="churned_6m", units=churned)
print(cf.counterfactual.FittedSCM(G, random_state=0).fit(ds.data).estimate(q).bounds)  # would each have stayed?
```

`FittedSCM` answers "what would this customer have done" by abduction,
action and prediction: exact points for additive-noise continuous variables,
and for yes/no outcomes bounds that hold under any noise model (or a
probability when a noise model is asserted). `PNSBounds` bounds the
probabilities of causation (did the offer cause this customer to stay?), and
`ConformalITE` gives each customer's effect an interval with a coverage
guarantee. Assumptions, checks against the truth and the comparison with
DoWhy are in [docs/counterfactuals.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/counterfactuals.md).

## Scenarios over time

```python
import causal_finder as cf
from causal_finder.simulate.mechanisms import Gaussian, Linear

world = cf.simulate.TemporalSCM({  # a known-truth panel: outreach x drives balance y
    "x": Linear({"x[t-1]": 0.6}, intercept=0.5),
    "y": Linear({"x": 1.0, "y[t-1]": 0.5, "x[t-1]": -0.3}, noise=Gaussian(0.7)),
})
panel = world.simulate(200, 30, random_state=0).frame  # 200 units x 30 months
history = cf.CausalData(panel, unit="unit", time="time")

sim = cf.futures.ScenarioSimulator(world.graph, horizon=8, draws=300, random_state=0).fit(history)
push = sim.estimate(cf.Scenario("Retention push").at(32, x=cf.Ramp(3.0, over=3)))
print(push.contrast(sim.estimate()).mean("y"))  # effect per month, same draws in both scenarios
print(cf.futures.rolling_origin(cf.futures.ScenarioSimulator(world.graph, draws=200), history,
                          origins=[20, 24], horizon=4))  # refits on pre-origin rows only
```

Scenario forecasts from a temporal model fitted to history, or declared with
equations, parameter priors and levers (`cf.futures.TemporalSCM`, ported from
PyCausalSim's futures engine). Every scenario runs on the same parameter
draws and noise, so contrasts are causal and identical scenarios differ by
exactly zero; extrapolation is flagged; backtests refit on what was known at
each origin. See [docs/futures.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/futures.md).

## Next best offer under a budget

```python
import causal_finder as cf

data = cf.simulate.worlds.nba_nbo(n=20_000, random_state=1).data.with_roles(outcome="margin")
train, test = data.split(0.5, random_state=0)
q = cf.Policy("offer", "margin", cost={"credit_card": 15, "personal_loan": 25, "savings_plus": 5},
              budget_per_unit=6.0, max_share={"personal_loan": 0.10})
res = cf.futures.DRPolicyLearner(random_state=0).fit(train).estimate(q)  # who gets which offer, within budget
ev = cf.futures.evaluate_policies(test, {"learned": res}, cost=q.cost)  # doubly robust value on held-out rows
print(ev.difference("learned", "observed"))                                    # against what was actually done
```

Policies give each customer one offer (or none) to maximise the mean
outcome within an average budget and per-offer limits, either from any CATE
learner with exact constrained assignment or as a short, readable policy
tree. Their values are estimated on held-out rows only, with intervals. In
the next-best-offer world the regret against the true optimum and the
coverage of the value intervals are measured; see
[docs/policy.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/policy.md).

## Direct and spillover effects on networks

```python
import causal_finder as cf
import numpy as np
import pandas as pd

adj, community = cf.agents.stochastic_block([40] * 30, p_in=0.2, p_out=0.002, random_state=0)
design = cf.agents.TwoStageSaturation(clusters=community, saturations=(0.0, 0.5))
t = np.asarray(design.draw(random_state=1).treatment)
share = adj @ t / np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1)  # share of treated neighbours
y = 1.0 * t + 2.0 * share + np.random.default_rng(0).normal(size=len(t))  # own effect 1, spillover 2
data = cf.CausalData(pd.DataFrame({"t": t, "y": y}), treatment="t", outcome="y", network=adj)
res = cf.agents.HajekExposure(design).fit(data).estimate(cf.NetworkEffects("t", "y", saturation=0.5))
print(res.table(0.9))  # direct, spillover, total and overall effects, each with an interval
```

When customers influence each other, one randomised experiment can separate
the effect of being treated from the effect of treated neighbours. Designs
(Bernoulli, cluster, two-stage saturation) are frozen once drawn; a
design-based Hájek estimator and an exposure regression give each effect
with standard errors that allow for dependence between neighbours, checked
for coverage against simulated networks. Agent dynamics over time keep the
treatment frozen and give exact effects by rerunning each agent with its own
treatment flipped. See [docs/agents.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/agents.md).

## Running at scale

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

def make_data(seed):  # a fresh simulated sample per replicate
    return cf.simulate.worlds.churn(n=2_000, random_state=seed)


with cf.parallel_backend("joblib", n_jobs=4):  # or "spark" for a cluster
    study = cf.validate.coverage_study(
        make_data, lambda: AIPW(random_state=0), cf.ATE("offer", "churned_6m", ("fee_waiver", "none")), n_reps=40
    )
print(study.summary())  # coverage of the 95% intervals, bias, RMSE, SE ratio
```

Cross-fitting folds, bootstrap resamples, refutation refits and coverage
replicates run on the backend you choose: a plain loop, joblib on one
machine, or Spark. The same seeds give the same numbers on every backend
(checked in CI, Spark included). `cf.tracking.log_result(result)` logs any
result to MLflow (estimate, interval, diagnostics, settings, and the full
record, which loads back unchanged). See [docs/scale.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/docs/scale.md).

## Benchmark suite

[benchmarks/suite](https://github.com/calvinnguyen8k/causal-finder/tree/main/benchmarks/suite)
holds nine named tasks with frozen seeds (ATE, the overlap-weighted effect,
CATE, uplift, a contaminated campaign test, and discovery), run on the same data with causal-finder,
EconML, CausalML, DoWhy, causal-learn and lingam and scored against the known
truth. Comparisons are paired by seed with 95% intervals; see the
[leaderboard](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/v2/LEADERBOARD.md).
The tasks are causal-finder's own simulators, so read the results as
behaviour on these worlds, not on real data.
A separate real-data track, r1, runs the same libraries on LaLonde's
job-training data, IHDP, the Hillstrom e-mail test and Sachs's protein
signalling data, where the answer is known from an experiment, a simulated
outcome or a reference graph; the datasets are downloaded from their sources,
never bundled. See its
[leaderboard](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/results/suite/r1/LEADERBOARD.md)
and the findings in the
[suite's README](https://github.com/calvinnguyen8k/causal-finder/blob/main/benchmarks/suite/README.md#real-data-track-r1).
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

The guides are in [docs/](https://github.com/calvinnguyen8k/causal-finder/tree/main/docs) and every example in them runs in CI. To
browse them with the API reference generated from the docstrings, from a
clone of the repository:

```bash
pip install -e ".[docs]"
mkdocs serve   # http://127.0.0.1:8000
```

All worlds are synthetic. No real customer data, schemas or business details
are used anywhere in this project.

## Licence

Apache-2.0. See [LICENSE](https://github.com/calvinnguyen8k/causal-finder/blob/main/LICENSE) and [NOTICE](https://github.com/calvinnguyen8k/causal-finder/blob/main/NOTICE).
