# How it works

## The path from question to answer

```mermaid
graph LR
  A(["your data<br/>CausalData"]) --> D(["a method<br/>fit"])
  B(["what you know<br/>causal graph"]) --> D
  C(["your question<br/>ATE, Uplift, Policy ..."]) --> E(["estimate"])
  D --> E
  E --> F(["Result<br/>answer, interval,<br/>checks, assumptions"])
  F --> G(["try to break it<br/>validate"])
  classDef focus stroke:#f47230,stroke-width:3px
  class F focus
```

Every method in the library follows the same four steps:

1. **Describe the data.** `cf.CausalData` wraps a pandas table and says which
   column is the action (*treatment*), which is the outcome, and what was known
   before (*covariates*).
2. **State the question.** A query object such as
   `cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))` says exactly what you
   want to know.
3. **Fit a method and ask it the question.** `Method(options).fit(data).estimate(question)`.
4. **Read the result.** Not just a number: the interval, the checks that were
   run, and the assumptions it rests on.

In code:

```python
import causal_finder as cf

# 1. describe the data (here simulated)
ds = cf.simulate.worlds.churn(n=4_000, random_state=0)

# 2. state the question
question = cf.ATE("offer", "churned_6m", contrast=("fee_waiver", "none"))

# 3. fit a method and ask it the question
method = cf.estimation.AIPW(random_state=0).fit(ds.data, graph=ds.graph)
res = method.estimate(question)

# 4. read the result: the answer, its interval, and what was checked
print(res.estimate, res.ci())
print(res.diagnostics)
```

To switch methods, change one line. To ask another question of the same model,
call `estimate` again.

## The parts and how they fit together

```mermaid
graph TD
  S(["simulate<br/>worlds with known answers"]) --> C
  C(["core<br/>data, graphs, questions, results"])
  C --> D(["discovery<br/>what causes what?"])
  C --> X(["experiments<br/>campaign and A/B tests"])
  C --> E(["estimation<br/>how big is the effect?"])
  C --> K(["counterfactual<br/>what if, for one customer?"])
  C --> N(["agents<br/>spillover on networks"])
  D -. "graph" .-> E
  E --> F(["futures<br/>who gets what, what comes next?"])
  X --> V
  E --> V(["validate, evaluate<br/>can I trust it?"])
  K --> V
  N --> V
  F --> V
  V --> T(["tracking<br/>log it"])
```

| Part | What goes in | What it does | What comes out |
|---|---|---|---|
| [`core`](../components/core.md) | a table, what you know | holds data and graphs; decides whether an effect can be measured and what to adjust for | `CausalData`, `DAG`, queries, `Result` |
| [`simulate`](../components/simulate.md) | a description of a world | draws data from known equations, and keeps the true effects | data and its truth |
| [`discovery`](../components/discovery.md) | data | tests which variables are related, and in which direction | a causal graph |
| [`experiments`](../components/experiments.md) | a randomised test | compares groups, handles contacted holdouts, many metrics and daily looks | effects and a verdict |
| [`estimation`](../components/estimation.md) | data and what to adjust for | makes groups comparable, then compares them | average effects, effects per customer, time to churn |
| [`counterfactual`](../components/counterfactual.md) | data and a graph | works out each customer's own circumstances, then replays with another action | an outcome, or bounds, per customer |
| [`futures`](../components/futures.md) | history and a plan, or effects and a budget | simulates forward many times; picks offers under limits | trajectories; who gets what |
| [`agents`](../components/agents.md) | a test on a network | separates the effect on you from the effect of your neighbours | direct and spillover effects |
| [`validate`](../components/validate.md) | a method and its result | changes the data in ways that should, or should not, change the answer | pass or warn |
| [`evaluate`](../components/evaluate.md) | a result and the truth, or a test sample | scores it | errors, Qini, SHD |
| [`tracking`](../components/tracking.md) | a result | logs it to MLflow | a run you can reload |

## What happens inside an estimate

Take the recommended estimator for past data, `AIPW`, as the example:

1. **Choose what to adjust for.** From the graph, or the covariates you name. If
   the graph shows that no choice is valid, it stops with `NotIdentified`
   instead of giving a wrong number.
2. **Learn two models.** One predicts the outcome from the covariates, for each
   offer. The other predicts who got which offer.
3. **Never predict on training rows.** Data is split in five parts. Each part is
   predicted by models that were trained on the other four (*cross-fitting*).
4. **Combine them.** The outcome model fills in what we did not see, and the
   offer model corrects its errors. With enough data, the estimate is right if
   either of the two models is.
5. **Compute the interval**, from how much each customer's contribution varies.
6. **Run the checks**: overlap, balance after weighting, how well the models
   predict.

The [estimation guide](../estimation.md) has the details for every estimator.

## Reading a result

| Part | Read it as |
|---|---|
| `res.estimate` | the answer |
| `res.ci(0.95)` | the range of answers that fit the data, *if the assumptions hold* |
| `res.diagnostics` | what was checked. `pass`: no sign of a problem. `warn`: read the message before using the number |
| `res.assumptions` | what the answer rests on. The ones marked untestable are for you to judge |
| `res.provenance` | method, settings, seed, versions, so that you can repeat it |
| `res.summary()` | the main parts as text |

## How we know the methods work

Each method is run on simulated data where the truth is known, and compared with
an established library where one exists. For example, a 95% interval has to
contain the truth in about 95% of simulated tests. See
[Benchmarks and evidence](../resources/evidence.md).

**Next:** [install it](../getting-started/installation.md) and run your
[first analysis](../getting-started/first-analysis.md).
