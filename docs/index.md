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

## Guides

| Guide | What it covers |
|---|---|
| [Discovery](discovery.md) | PC, GES, LiNGAM, NOTEARS, Granger, bootstrap ensembles |
| [Estimation](estimation.md) | ATE, ATT, IPW, AIPW, DML, IV |
| [Uplift](uplift.md) | CATE learners, Qini and AUUC, calibration |
| [Experiments](experiments.md) | campaign tests with holdouts and contamination |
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
