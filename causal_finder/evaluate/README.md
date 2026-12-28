# `causal_finder.evaluate`: score results against the truth

Metrics for graphs, effects, uplift models and policies. Most compare a result
with the known truth of a simulated world (`ds.truth`); the uplift metrics
(Qini, AUUC, uplift at k) also work on real randomised data.

| What you are scoring | Functions |
|---|---|
| Any result against a simulated truth | [`score`](#score), [`score_effect`](#score_effect) |
| A learned graph | [`graph_metrics`](#graph_metrics), [`shd`](#shd) |
| An uplift model on held-out randomised data | [`uplift_report`](#uplift_report), [`qini_coefficient`](#qini_coefficient-auuc-auuc_random-uplift_at_k), [`auuc`](#qini_coefficient-auuc-auuc_random-uplift_at_k), [`auuc_random`](#qini_coefficient-auuc-auuc_random-uplift_at_k), [`uplift_at_k`](#qini_coefficient-auuc-auuc_random-uplift_at_k), [`uplift_curves`](#uplift_curves) |
| Unit-level effects against simulated truth | [`pehe`](#pehe-and-rank_correlation), [`rank_correlation`](#pehe-and-rank_correlation), [`policy_value`](#policy_value) |

**Never evaluate on training data.** `uplift_report` raises `LeakageError` if
the evaluation rows overlap the rows the model was fitted on. Split first.

All the examples below run as written (CI runs them). They use the
synthetic `churn` world (does a retention offer stop customers leaving the
bank?) and, for uplift, the `nba_nbo` next-best-offer world (which product
offer, if any, should each customer get?); see
[simulate/README.md](../simulate/README.md#ready-made-worlds). They share this
setup:

```python
import causal_finder as cf
from causal_finder import evaluate
from causal_finder.discovery import PC
from causal_finder.estimation import AIPW, DRLearner
```

## score

Scores any result against a `Truth`: a graph result gets graph metrics; an
effect gets its error and, with an interval, whether it covered the truth.

```python
import causal_finder as cf
from causal_finder import evaluate
from causal_finder.estimation import AIPW

ds = cf.simulate.worlds.churn(n=4_000, random_state=0)
res = AIPW(random_state=0).fit(ds.data).estimate(cf.ATE("offer", "churned_6m", ("fee_waiver", "none")))
print(evaluate.score(res, ds.truth))     # estimate, truth, error, abs_error, covered, ci_width
```

A graph result that represents a CPDAG is compared with the CPDAG of the true
DAG, so a method is not penalised for edges the data cannot orient.

## score_effect

The same for plain numbers.

```python
from causal_finder import evaluate

print(evaluate.score_effect(-0.035, truth=-0.042, ci=(-0.05, -0.02)))
```

## graph_metrics

Structural Hamming distance plus adjacency and arrowhead precision, recall and F1.

```python
import causal_finder as cf
from causal_finder import evaluate
from causal_finder.discovery import PC

dag = cf.simulate.random_dag(6, random_state=0)
sim = cf.simulate.simulate(cf.simulate.linear_gaussian_scm(dag, random_state=0), 2_000, random_state=0)
learned = PC(alpha=0.01).fit(sim.data).estimate().estimate
print(evaluate.graph_metrics(learned, dag.to_cpdag()))
```

- `adjacency_*`: is there an edge between the pair, whatever its direction.
- `arrowhead_*`: are the arrowheads right.

## shd

Number of node pairs whose edges differ (a missing, extra or wrongly oriented
edge each count 1).

```python
from causal_finder import evaluate

print(evaluate.shd(learned, dag.to_cpdag()))
```

## uplift_report

For each arm against the control, on held-out data: Qini coefficient, AUUC
and its random-targeting value, and the uplift in the top `k` share with a
standard error.

```python
import causal_finder as cf
from causal_finder import evaluate
from causal_finder.estimation import DRLearner

nba = cf.simulate.worlds.nba_nbo(n=8_000, randomized=True, random_state=5)   # offers given at random
train, test = nba.split(0.5, random_state=0)
uq = cf.Uplift("offer", "converted", arms=("credit_card", "personal_loan", "savings_plus"), control="none")
up = DRLearner(random_state=0).fit(train.data).estimate(uq)
print(evaluate.uplift_report(up, test.data, k=0.1))
```

- **Options:** `arms`, `control`, `k`, `higher_is_better` (pass `False` for
  churn, so the largest predicted *reduction* ranks first),
  `allow_in_sample` (only to show how much training rows flatter a model).
- **Fails when:** the evaluation data is observational. These curves compare
  treated and control units within score segments, so they are causal only
  when treatment was randomised there. On observational data use
  `cf.estimation.cate_calibration`.

## qini_coefficient, auuc, auuc_random, uplift_at_k

The pieces of the report, on arrays: `scores` (predicted uplift),
`treated` (0/1) and `outcome`.

```python
from causal_finder import evaluate

cc = test.data.frame["offer"].isin(["credit_card", "none"]).to_numpy()
frame = test.data.frame[cc]
scores = up.predict(test.data)["credit_card"].to_numpy()[cc]
treated = (frame["offer"] == "credit_card").astype(int).to_numpy()
outcome = frame["converted"].to_numpy()

print(evaluate.qini_coefficient(scores, treated, outcome))   # about 0 for random scores
print(evaluate.auuc(scores, treated, outcome))
print(evaluate.auuc_random(treated, outcome))                # what random targeting would give
print(evaluate.uplift_at_k(scores, treated, outcome, k=0.2))  # uplift and its se in the top 20%
```

## uplift_curves

The curves themselves (cumulative counts, lift, gain and Qini), units taken in
order of decreasing score. Equal to CausalML's `get_qini` and `get_cumgain`.

```python
from causal_finder import evaluate

curves = evaluate.uplift_curves(scores, treated, outcome)
print(curves.tail())
```

## pehe and rank_correlation

For simulations, where every unit's true effect is known.

- `pehe`: root mean squared error of unit-level effects.
- `rank_correlation`: Spearman correlation with the true effects; what matters
  for targeting.

```python
from causal_finder import evaluate

true_uplift = test.truth.answer(uq)          # true CATE per customer and offer
pred = up.predict(test.data)
print(evaluate.pehe(pred["credit_card"], true_uplift["credit_card"]))
print(evaluate.rank_correlation(pred["credit_card"], true_uplift["credit_card"]))
```

## policy_value

The true mean outcome if every unit got its recommended arm (simulation only:
needs potential outcomes).

```python
from causal_finder import evaluate

po = test.truth.potential_outcomes("offer", "converted", arms=nba.data.frame["offer"].cat.categories)
best = pred.idxmax(axis=1).where(pred.max(axis=1) > 0, "none")
print(evaluate.policy_value(best, po))                   # targeted
print(evaluate.policy_value(["credit_card"] * len(po), po))   # credit card for everyone
```

For learned policies under budgets and off-policy values on real data, see
[futures](../futures/README.md#policies).
