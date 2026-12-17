# causal-finder

Find causes, measure effects, simulate what's next.

A Python library for the whole causal workflow: simulate data whose causal
truth is known, discover structure, estimate effects (ATE, CATE, ITE, uplift),
answer unit-level counterfactuals, and simulate scenarios and agents, with
validation built into every result. The architecture is in
[docs/design.md](docs/design.md).

**Status:** pre-alpha. Phase 1 (core types and simulation with known truth) is
in place; discovery and estimation come next (see the roadmap in the design doc).

## Install (development)

```bash
pip install -e ".[dev]"
pytest                    # fast suite
pytest -m slow            # large Monte Carlo checks
pytest -m reference       # comparisons with reference libraries ("reference" extra)
```

Core dependencies are NumPy, SciPy, pandas and scikit-learn only.

## Quick look

```python
import causal_finder as cf

# A synthetic churn world: retention offers, churn as yes/no and as time to churn.
ds = cf.simulate.worlds.churn(n=20_000, hidden_confounding=0.5, random_state=0)
ds.data                      # observed columns, with roles (treatment, outcome, covariates)
ds.truth.admg                # true graph over observed variables (hidden confounding as <->)

# Exact answers to causal questions, from the stored noise of every customer
ds.truth.answer(cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none")))
ds.truth.answer(cf.SurvivalEffect("offer", "churn", ("rate_bump", "none"), horizon=12, measure="rmst"))
ds.truth.answer(cf.ITE("offer", "churned_6m", ("fee_waiver", "none")))     # per customer

# Identification from a graph
g = cf.DAG(edges=["u -> t", "u -> y", "t -> m", "m -> y"])
cf.identify(g, "t", "y", hidden=["u"])     # front-door through m

# Build your own world
from causal_finder.simulate import SCM, Linear, Threshold, simulate
scm = SCM({"z": Linear(), "t": Threshold({"z": 1.0}), "y": Linear({"t": 2.0, "z": 1.0})})
train, test = simulate(scm, 10_000, random_state=1, treatment="t", outcome="y").split(0.5, random_state=2)
```

All worlds are synthetic. No real customer data, schemas or business details
are used anywhere in this project.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
