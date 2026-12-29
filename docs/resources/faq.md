# Questions and answers

## Choosing a method

### I just want to know whether an offer worked. Where do I start?

If customers got it at random, use [`ABTest`](../tutorials/ab-test.md). If a rule or a person chose them, use
[`AIPW`](../tutorials/first-tutorial.md) with everything that drove the choice as covariates.

### What is the difference between a churn model and an uplift model?

A churn model predicts who will leave. An uplift model predicts who will stay
*because of the offer*. The customers most likely to leave are often not the ones an offer can keep.
See [Next best offer](../tutorials/next-best-offer.md).

### Can I use past data, without a test?

Yes, if everything that drove both the offer and the outcome is in your data. No check can prove that, so
always report how strong a hidden cause would have to be to change the answer
([sensitivity](../sensitivity.md)). A randomised test does not need this assumption.

### Do I need a causal graph?

No. Without one, the covariates you name are adjusted for. With one, the library chooses them, and refuses choices
that would bias the answer. It is worth the ten minutes.

### Which columns should I adjust for?

Those that affect both the action and the outcome, plus those that predict the outcome well. Never one that the
action itself could have changed. `cf.identify(graph, treatment, outcome)` picks a set for you.

## Reading results

### What does a `warn` mean?

A check found something that may make the number unreliable. The result is still computed. Read the message: it says what was found
and often which number to use instead. All checks of the average-effect estimators are listed in the
[estimation guide](../estimation.md#diagnostics).

### The interval does not contain zero. Is the effect proven?

It says that chance alone is an unlikely explanation, *if the assumptions hold*. A hidden confounder can still produce
a narrow interval around a wrong number.

### Two methods give different answers. Which one is right?

Look at the checks first, `overlap` above all. Then ask whether they answer the same question: `ATE` is about everyone,
`ATT` about those who got the action, and `DML(model="plr")` weights customers differently. The
[failure modes](../estimation.md#failure-modes-each-has-a-test) list when each one goes wrong.

### Why do I get bounds instead of a number?

Because the data fits every number in that range equally well. This is common for questions about one customer.
See [One customer: what if?](../tutorials/what-if.md).

## Errors

### `NotIdentified`

Given your graph, no adjustment measures this effect. The message names the open path. You need another column, an
[instrument](../experiments.md#instrumental-variables), or a test.

### `LeakageError`

You tried to score a model on rows it was trained on, which makes every model look good. Split first:
`train, test = data.split(0.5, random_state=0)`.

### `covariate ... has missing values; impute or drop it first`

Fill the gaps, or leave the column out. Rows are never dropped silently, because that can bias the answer.

### `AssumptionWarning`

The same as a `warn` in the result, shown when it happens. Read the message.

## Practical

### It is slow. What can I do?

When you run many estimates, set the environment variable `OMP_NUM_THREADS=1` before you start Python: small
models often run many times faster on one thread. To use all cores or Spark for studies and
bootstraps, see [Scale and tracking](../scale.md).

### How do I get the same numbers every time?

Pass `random_state=0` (any number) to the method.

### Is any real customer data in here?

No. All worlds are invented equations. Benchmarks on real data use public datasets only.

### How do I cite it, report a problem or ask for a method?

Use [GitHub issues](https://github.com/calvinnguyen8k/causal-finder/issues) for problems and requests. The
benchmark data has a DOI: [10.5281/zenodo.25481018](https://doi.org/10.5281/zenodo.25481018).
