# Shortcuts for reading a campaign test

causal-finder 0.3.1, 2,000 simulated tests per world, 20,000 customers per arm, 20% holdouts, 5% (rule) and 15% (model) of holdouts contacted anyway. Produced by `python benchmarks/campaign_shortcuts.py`; see its docstring for the setup.

Points are percentage points of conversion. *Says better / worse* is the share of tests whose 95% interval for the model's advantage over the rule lies above / below zero. The simulated worlds are causal-finder's own; the arithmetic of the readings is not specific to this library.

## The model picks persuadable customers (`model="responders"`)

True model effect: +3.33 points of assignment (ITT), +4.24 of contact (CACE).

| reading | mean estimate | truth | bias (MC SE) | 95% coverage | says better | says worse |
|---|---|---|---|---|---|---|
| `CampaignEstimator`: (B4 − B3) − (B2 − B1) | +3.36 | +3.33 | +0.03 (0.02) | 95.3% | 99.0% | 0.0% |
| campaign groups only: B4 − B2 | -0.15 | +3.33 | -3.48 (0.01) | 0.0% | 1.0% | 4.6% |
| drop contacted holdouts (per-protocol) | +5.07 | +4.24 | +0.83 (0.02) | 82.0% | 100.0% | 0.0% |
| compare by actual contact (as-treated) | +5.23 | +4.24 | +0.99 (0.02) | 77.3% | 100.0% | 0.0% |

## The model picks customers who would convert anyway (`model="sure_things"`)

True model effect: -0.22 points of assignment (ITT), +0.07 of contact (CACE).

| reading | mean estimate | truth | bias (MC SE) | 95% coverage | says better | says worse |
|---|---|---|---|---|---|---|
| `CampaignEstimator`: (B4 − B3) − (B2 − B1) | -0.26 | -0.22 | -0.04 (0.02) | 94.3% | 1.8% | 4.6% |
| campaign groups only: B4 − B2 | +7.55 | -0.22 | +7.77 (0.01) | 0.0% | 100.0% | 0.0% |
| drop contacted holdouts (per-protocol) | +0.27 | +0.07 | +0.20 (0.02) | 93.7% | 5.1% | 1.3% |
| compare by actual contact (as-treated) | +0.31 | +0.07 | +0.24 (0.02) | 93.5% | 5.6% | 1.3% |
