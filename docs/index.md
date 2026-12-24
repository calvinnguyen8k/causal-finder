# causal-finder

**Find causes, measure effects, simulate what's next.**

causal-finder is a Python library for causal inference with built-in validation. Every
method is checked against simulated worlds where the true graph and the true effects are
known, and, where one exists, against a reference library.

```bash
pip install causal-finder            # numpy, scipy, pandas, scikit-learn
pip install "causal-finder[spark]"   # Spark execution backend
pip install "causal-finder[mlflow]"  # MLflow logging
```

```python
import causal_finder as cf
from causal_finder.estimation import AIPW

ds = cf.simulate.worlds.churn(n=20_000, random_state=0)  # a world with known effects
res = AIPW(random_state=0).fit(ds.data).estimate(cf.ATE("offer", "churned_6m", ("fee_waiver", "none")))
print(res.summary())                           # estimate, interval, diagnostics, assumptions
print(ds.truth.answer(res.query))              # the true effect in this world
```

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
for the sample drawn. The variables of each world are in the
[simulate README](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/simulate/README.md#ready-made-worlds)
and the [API reference](api/simulate.md).

## Guides

| Guide | What it covers |
|---|---|
| [Discovery](discovery.md) | PC, GES, LiNGAM, NOTEARS, Granger, bootstrap ensembles |
| [Estimation](estimation.md) | ATE, ATT, IPW, AIPW, DML, IV |
| [Uplift](uplift.md) | CATE learners, Qini and AUUC, calibration |
| [Experiments](experiments.md) | campaign tests with holdouts and contamination, A/B tests with several metrics |
| [Survival](survival.md) | time to churn under censoring |
| [Sensitivity](sensitivity.md) | hidden confounding bounds and refutation tests |
| [Counterfactuals](counterfactuals.md) | unit-level counterfactuals, probabilities of causation |
| [Futures](futures.md) | scenario simulation and backtesting |
| [Policy](policy.md) | treatment rules under budgets, off-policy evaluation |
| [Agents](agents.md) | direct and spillover effects on networks, agent dynamics |
| [Scale](scale.md) | joblib and Spark backends, MLflow tracking |

Each folder of the package also has a short README with an example for every
method in it, the options that matter, and when the method fails: start at
[causal_finder/README.md](https://github.com/calvinnguyen8k/causal-finder/blob/main/causal_finder/README.md).

The [API reference](api/core.md) is generated from the docstrings. The
[design document](design.md) explains the architecture and the roadmap.

Every example in these guides runs in CI.
