# The `causal_finder` package

**Find causes, measure effects, simulate what's next.**

```bash
pip install causal-finder
```

```python
import causal_finder as cf
```

Each folder has a README with how to use every method in it: a short example
that runs as written (CI runs them all), the options that matter, what the
method assumes and when it fails.

The examples use synthetic banking worlds. **Churn** is a customer leaving
the bank; the `churn` world asks whether a retention offer stops that.
**Next best action (NBA)** or **next best offer (NBO)** is choosing, for each
customer, the action or offer (or none) that does the most good compared
with doing nothing; the `nba_nbo` world has three product offers. What each
world represents, and what its treatment, outcome and true effect mean, is in
[simulate/README.md](simulate/README.md#ready-made-worlds).

| Folder | What it does | Main entry points |
|---|---|---|
| [`core/`](core/README.md) | data, graphs, identification, queries, results, parallel backends | `cf.CausalData`, `cf.DAG`, `cf.identify`, `cf.ATE`, `cf.parallel_backend` |
| [`simulate/`](simulate/README.md) | worlds with known truth: SCMs, temporal and network models, banking worlds | `cf.simulate.SCM`, `cf.simulate.simulate`, `cf.simulate.worlds.churn` |
| [`discovery/`](discovery/README.md) | learn the causal graph | `PC`, `GES`, `DirectLiNGAM`, `NOTEARS`, `VARLiNGAM`, `Granger` |
| [`estimation/`](estimation/README.md) | average, conditional and survival effects; instrumental variables | `AIPW`, `DML`, `DRLearner`, `SurvivalAIPW`, `TwoStageLS` |
| [`experiments/`](experiments/README.md) | campaign tests with holdouts and contamination; A/B tests with several metrics | `CampaignEstimator`, `ABTest` |
| [`counterfactual/`](counterfactual/README.md) | unit-level counterfactuals, probabilities of causation, ITE intervals | `FittedSCM`, `PNSBounds`, `ConformalITE` |
| [`futures/`](futures/README.md) | scenarios over time, backtests, policies under budgets | `TemporalSCM`, `ScenarioSimulator`, `DRPolicyLearner`, `evaluate_policies` |
| [`agents/`](agents/README.md) | direct and spillover effects on networks; agent dynamics | `HajekExposure`, `TwoStageSaturation`, `NetworkDynamics` |
| [`validate/`](validate/README.md) | sensitivity analysis, refutation, overlap, coverage studies | `e_value`, `refute`, `coverage_study` |
| [`evaluate/`](evaluate/README.md) | score results against the truth; uplift metrics | `score`, `graph_metrics`, `uplift_report` |
| [`tracking/`](tracking/README.md) | log results to MLflow | `log_result`, `load_result` |

## One pattern everywhere

```python
import causal_finder as cf

ds = cf.simulate.worlds.churn(n=4_000, random_state=0)       # data with a known answer
q = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))

res = cf.estimation.AIPW(random_state=0).fit(ds.data, graph=ds.graph).estimate(q)
print(res.estimate, res.ci())          # the answer and its interval
print(res.diagnostics)                 # what was checked (overlap, balance, model fit, ...)
print(res.assumptions)                 # what the answer rests on, and which parts are untestable
print(cf.evaluate.score(res, ds.truth))  # how far from the truth (simulated data only)
```

With your own data, replace the first line with
`data = cf.CausalData(frame, treatment=..., outcome=..., covariates=...)`.

## Where to start

- **"Does this offer reduce churn?"** `estimation.AIPW` on an `ATE` query,
  then `est.sensitivity(...)` and `validate.refute(...)`.
- **"Who should get which offer?"** `estimation.DRLearner` on an `Uplift`
  query, checked with `estimation.cate_calibration` and
  `evaluate.uplift_report` (randomised data only) on held-out rows; then
  `futures.DRPolicyLearner` for a budget.
- **"Did the campaign work, and did the model beat the rule?"**
  `experiments.CampaignEstimator`.
- **"When will customers churn, and does the offer delay it?"**
  `estimation.SurvivalAIPW` on a `SurvivalEffect` query.
- **"What drives what?"** `discovery.PC` or `discovery.DirectLiNGAM`.
- **"What happens over the next year if we do X?"** `futures.ScenarioSimulator`
  or `futures.TemporalSCM`, checked with `futures.rolling_origin`.
- **"Does the campaign spill over to customers' contacts?"**
  `agents.HajekExposure` with a two-stage design.

The longer guides, with benchmarks and reference-library comparisons, are in
[docs/](../docs/index.md).
