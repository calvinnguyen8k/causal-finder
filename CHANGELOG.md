# Changelog

## Unreleased

### Added
- A [documentation website](https://calvinnguyen8k.github.io/causal-finder/): an introduction in plain words, a page on how the parts fit
  together, eight tutorials, a glossary, questions and answers, and a page for every part of
  the package. Every example shows the output of the current code.
  Its build fails if a number in a tutorial no longer matches the result, or if a public name has no
  description or reference entry.

## 0.6.0 (2026-12-28)

Look at a running A/B test every day and stop early, without more false findings.

### Added
- `examples/campaign_targeting_paradox.ipynb`: the campaign test with contacted
  holdouts as a notebook that runs in Colab, linked from the README.
- `ABTest.monitor`: look at a running test every day, without more false
  findings. It says per variant whether to stop and why: go, no go, too small to
  be worth having (`Metric(smallest_effect=)`), do not use, or continue
  (docs/design.md, Section 10.14). `end=None` is for a test without a planned end.
- `power(plan, looks=)`: power, customers needed and average length with that many looks.
- `report()` also takes the result of `ABTest.monitor`.
- `cf.simulate.worlds.ab_test(entry_days=, drift=)`: customers who enter over
  time, with outcomes that change over the days.
- `benchmarks/running_tests`: evidence for `ABTest.monitor`. With daily looks and
  10,000 tests per simulated world, a metric without an effect showed a finding in at
  most 5.6% of tests, against 18% to 41% when looking every day at p < 0.05. Six of eight
  pass marks passed. `power(looks=)` missed its mark (up to 2.3 points too optimistic for
  effects that multiply counts or amounts), and one of ten limits differs from its published
  value in the sixth decimal.

### Fixed
- Uplift guide and the `estimation` and `evaluate` READMEs: the examples scored
  uplift with Qini and AUUC on targeted customers, where these scores are not
  valid. They now use a randomised test.

## 0.5.0 (2026-12-25)

General A/B tests: several variants, metrics and guardrails, ratio metrics with
the right errors, and one verdict by fixed rules. And a check of the methods on
unusual data: extreme units, very few customers or clusters, odd columns. It
found many wrong results, listed under "Fixed".

**Some existing results change.** Intervals of `CampaignEstimator`, and those of
`TwoStageLS` with `cluster=`, are wider with few customers, few clusters or few
conversions in a group. Without clusters, with 200 or more customers and 30 or more
conversions (and non-conversions) in every group, `CampaignEstimator`'s change by
less than 1%. Standard errors of the network estimators are larger, and
effects that the data cannot identify are NaN instead of a number.
`ScenarioSimulator` draws different random numbers for the same seed.

### Added
- `cf.experiments.ABTest`: a general A/B test of one or more variants against a
  control, on several metrics. `Metric` is a mean or a rate, `Ratio` a ratio of
  totals such as fees per transaction, with errors computed per customer (delta
  method). Lin or CUPAC adjustment, cluster-robust errors, and checks for group
  sizes, balance, few clusters, rare metrics and moving denominators.
  Design: docs/design.md, Section 10.13.
- `ABTest` findings allow for the number of effects tested (Holm for primary
  metrics, Benjamini-Hochberg for secondary metrics and segments), and
  `guardrails=` tests that a variant does no more harm than a stated margin.
  `ABResult.verdict()` gives "go", "no go", "cannot say" or "do not use" per
  variant, by fixed rules.
- `power(plan, margin=, better=)`: the chance that a guardrail holds, the
  customers needed and the smallest margin a test can show.
  `CampaignPlan.from_history(ratio=(numerator, denominator))` plans for a ratio.
- `report()` accepts an `ABTest` result and starts with the verdict.
- `cf.validate.adjust`: Holm, Bonferroni, Benjamini-Hochberg and
  Benjamini-Yekutieli adjusted p-values.
- `cf.simulate.worlds.ab_test`: a simulated A/B test with exactly known effects
  on rates, counts, amounts and a ratio, overall and per region.
- `benchmarks/ab_tests`: evidence for `ABTest`. With 10,000 tests per simulated
  world, 95% intervals covered the truth in 94.2% to 95.7%, and a wrong "go" came
  in at most 2.5%. Six of seven pass marks passed. `power()` missed its mark: up
  to 1.8 points too optimistic for ratio metrics with an effect of 4%.
- README: an A/B test example, and one table of all methods with a link to each
  guide. It is shorter: examples for the other methods are in the guides.
  The offer example uses a randomised test and compares policies that cost about
  the same.

### Fixed
- Columns with very large values (a balance in a currency with large numbers, a
  date or an account number) gave wrong results without a clear warning.
  From about 1e8, `CampaignEstimator` with `adjust="lin"` (or `"cupac"` on such
  an outcome) could report an effect of 0 with a standard error of 0;
  `TwoStageLS`, `RegressionAdjustment`, `ExposureRegression`, `Granger`,
  `ScenarioSimulator`, `linear_sensitivity` and LiNGAM pruning were affected in
  the same way. With recent scikit-learn versions the `"linear"` models of
  `AIPW`, `DML` and the CATE learners, and `CampaignPlan.from_history`, ignored
  ordinary covariates next to one a million times larger. The first-stage F and
  the Anderson-Rubin interval depended on the units of the instruments. Results
  no longer depend on a column's units. Other results change only by rounding,
  except that `ScenarioSimulator` draws different random numbers for the same
  seed, and standard errors of `ExposureRegression` for unit-level designs move
  by a few percent (their coverage in 400 simulated experiments is the same).
- Outcomes in small units (a rate of 0.001, say) stopped the default boosting
  models too early, because scikit-learn compares the loss with an absolute
  tolerance. `AIPW`, `DML`, the CATE learners, CUPAC, `ConformalITE`,
  `FittedSCM` and the policy learners now give the same answer in any unit.
- `GES` and `Hybrid` missed or added edges next to a column in very small units.
  `ICALiNGAM` compared coefficients across columns in different units: on 80
  simulated graphs with units between 0.001 and 1,000 it made 4.9 edge errors
  per graph, now 0.03, as with equal units.
- `DRPolicyLearner` and `PolicyTree` gave wrong policies for outcomes in very
  small units, `IPW` wrong standard errors for a covariate far from 0 (such as an
  account number), and `Granger` spurious edges for a series far from 0.
- `solve_assignment` (and so `DRPolicyLearner`) could overspend the budget or miss
  the best plan when gains or costs were far from 1, or very different between
  arms.
  An arm that costs more for one unit than the whole budget of the fitting rows is
  never given by the rule, and `DRPolicyLearner` warns about it.
- `CampaignEstimator` reported a standard error of 0 for a single holdout next to
  customers without conversions. It now uses the spread in the other arms.
- The first-stage F of `TwoStageLS` and `CampaignEstimator` no longer calls an
  instrument strong because of a few customers without residuals, such as a
  level with two customers who were both treated.
  Anderson-Rubin sets that rest on fewer than about 10 customers were too
  narrow: with two, a 95% set held the truth in 61% of 300 simulated datasets,
  now in 96%.
- Balance checks missed a covariate that is constant in each arm but different
  between them, such as a feature only one arm has. The standardised difference
  was 0; it is now infinite, so the check warns.
- `Result.to_json` writes null for infinite and missing numbers, which JSON does
  not have.
- `SurvivalIPW` and `SurvivalAIPW` no longer depend on the time unit. Their
  results move by less than 0.1%.
- `CampaignEstimator` reported a relative lift or a rollout effect of about 1e14
  when no holdout converted or both groups were contacted equally; these are now
  NaN. With perfect compliance it could report a first-stage F of 0. `IPW` with
  overlap weights failed next to a constant or duplicated covariate.
- A customer who alone fixes a coefficient, such as the only holdout of an arm,
  made HC2 standard errors NaN or arbitrary. They now use the residual spread of
  the other customers for that one. `TwoStageLS` returns NaN if everyone was
  treated, and leaves the effect open if the covariates fix the instrument.
- `CampaignEstimator` intervals were too narrow with few holdouts or few
  clusters. With one holdout per arm, the 95% interval of the model effect's
  CACE held the truth in 8% of 300 simulated tests, and with two, the ITT's in
  71%. The CACE now uses HC2 errors like the ITT, and all intervals the t
  distribution with the size of the smallest group. With 200 or more customers
  in every group, intervals change by less than 1%.
- With `cluster=`, the rows that compare arms (selection difference, campaign
  groups, per-protocol, as-treated) and the balance, sample ratio and
  contamination gap checks of `CampaignEstimator` ignored the clusters: with
  branches as clusters, 95% intervals of the comparison rows held the truth in
  about 63% of tests, and balanced groups could be called "do not use". If whole
  clusters were assigned, the planned holdout share may be of clusters or of
  customers, and a holdout group with clearly smaller clusters is a mismatch. A
  new `clusters` check warns below 20 in a group, and one cluster in a group is
  an error.
- Clusters of very unequal size count as fewer, in `CampaignEstimator`, `ABTest`
  and `TwoStageLS`. With one branch of 1,000 customers next to 24 of 20 in each
  group, 95% intervals of the ITT held the truth in 43% of 300 simulated tests,
  now in at least 97%. `TwoStageLS` uses the Anderson-Rubin set by default if few
  clusters decide and there is one instrument with more than two values.
- With `cluster=`, covariates are counted against the clusters by the share of
  their variance between clusters, unless assignment varied mostly within them.
  The others are counted against the rows. Rows with a missing cluster are an
  error in `CampaignEstimator` and `TwoStageLS`: they were taken for one cluster.
  With 6 branches per group and 4 covariates of branches, the ITT's 95% interval
  with `adjust="lin"` held the truth in 48% of 200 simulated tests, now in 99%.
- An arm with one customer in each group tells nothing about its spread. With
  `cov_type="HC1"` or `"HC0"`, `CampaignEstimator` still gave the difference between
  such an arm and another a finite interval, and its rollout interval came back
  with its ends reversed. Both are NaN now, as with the default. `verdict()`, which
  stopped with an error or blamed the contact records for such an arm, says "cannot
  say: too few customers".
- `IPW` and `AIPW` stopped with "Weights sum to zero" when every unit of an arm had
  weight 0, for the overlap-weighted effect, the ATT or the ATC. The message now
  says why and what to do. Messages about integer arms say `arm 1`, not
  `arm np.int64(1)`.
- `refute()` called it a failed refutation when the estimator gave no estimate. That
  is an error now, and refits without an estimate are left out and counted.
- Rare conversions and a small holdout: if too few holdouts converted by luck, or
  none, `CampaignEstimator` took their rate as almost exactly known. With 200
  holdouts, 2,000 campaign customers and a rate of 1%, a campaign without effect
  was called "adds" in 13% of simulated tests. With fewer than 30 conversions in a
  group, errors now use at least the spread of both groups together (now under
  0.1%), and a `few_events` check says so. Real effects are found less often there:
  `small_cells` of `power()` now warns below 30 expected conversions, too. A
  relative lift of -100%, and a difference between two groups without conversions,
  had an error of 0; their errors are now NaN.
- `CampaignResult.mde()` and the report use the t distribution too (new:
  `CampaignResult.dof`): with 3 clusters per group, the effect they gave for 80%
  power was found in 28% of simulated tests.
- `CampaignResult.verdict()` says "do not use" for unbalanced groups only if one
  covariate has both a large and a statistically clear difference.
- Anderson-Rubin sets and Wald intervals of `TwoStageLS` were too narrow with few
  clusters: with 20 clusters and three instruments a 95% set held the truth in
  75% of simulated datasets, now in 95%; with 2 of 62 clusters at one value of a
  binary instrument, the Wald interval in 66%, now in 99%. A new `clusters` check
  warns if fewer than 20 clusters decide the estimate. A
  treatment in very small units no longer makes the set unbounded.
  An unbounded set came back with its ends reversed for a contrast such as (0, 1).
- `power(method="simulate")` counts a campaign effect as found when the estimator's
  own interval excludes zero, and `small_cells` warns when a group has fewer than
  50 customers: the formula, a z-test, is too optimistic there.
- `who_contaminated` no longer calls a chance difference between a few contacted
  holdouts and the others a sign that contact was not random.
- Network effects (`cf.agents`): `ExposureRegression` split an effect it could not
  identify over its columns and gave it a small error, for example when everyone
  was treated, or when whole clusters without outside links were (direct 1.5 and
  spillover 0.5 for a true 2 and 1). Such an effect is now NaN, and a new
  `identification` check fails.
- Standard errors of both network estimators were too small in small or dense
  networks and when few units carry an estimate, down to 0 when every unit has a
  neighbour in common. On nine networks of 40 to 1,000 units, 95% intervals held
  the truth in 74% to 96% of 300 simulated tests, now in 93% to 98%. Where the
  data cannot give an error, it is NaN and the `variance` check says so.
- `HajekExposure` could reuse the exposure probabilities of another design or
  network when one object was fitted again. `FractionTreatedNeighbours` put 3 of
  5 into the bin below the edge 0.6. `NetworkDynamics` took a treatment of 0.7
  for 0, and now also refuses two noise names that would give the same draws.
- Simulated truth with a random `SCM.policy`: the truth drew other values than the
  data, so potential outcomes did not match the outcomes, and the effect on the
  treated ignored who was treated. A policy now draws the same values in both.
- Two models that share a mechanism object, as after `SCM.replace`, could use each
  other's category codes. Each model now has its own copy.
- One number as the coefficient of a categorical parent with levels such as 10, 20
  and 30 silently used 0, 1 and 2; it is an error now. So is `do()` with a value
  other than 0 or 1 for a binary variable.

## 0.4.0 (2026-12-23)

Campaign tests whose holdouts were contacted anyway: what a rollout would
really add, how sure the test is, and how to plan for it.

Existing estimates are unchanged. `CampaignEstimator`'s default table has new
rows, and `report()` has a new verdict table at the top of its answer.

### Added
- `CampaignEstimator` estimates the **rollout effect** when contact is
  recorded: what the campaign adds, as delivered, against contacting nobody.
  When holdouts were contacted anyway, the ITT is too small for that question,
  and by more in the arm that leaked more, so a useless model can look like a
  winner. How strongly contacted holdouts responded is not identified, so the
  interval covers a stated range (`leaked_response`, 0 to 2 times the others'
  response by default). `CampaignResult.rollout` holds the details.
  Design: docs/design.md, Section 10.12.
- `CampaignResult.verdict()`: "adds", "reduces", "cannot say" or "do not use",
  for each arm and for the model, by fixed rules.
- `CampaignEstimator` accepts missing contact records, and `contact_errors=`
  for records known to be incomplete or wrong.
- `campaign_2x2` truth includes the rollout effect, and it can now lose contact
  records (`unrecorded`), show contacted holdouts in the campaign group
  (`moved_holdouts`) and contact holdouts late (`late_contact`).
- `benchmarks/leaky_holdouts/`: 461 simulated worlds of campaign tests with
  contacted holdouts, scored against pass marks fixed in advance.
  Results in `benchmarks/results/leaky_holdouts/simulation.md`. The same test
  on Hillstrom's real e-mail customers, with holdouts and leaks built by us:
  `benchmarks/results/leaky_holdouts/hillstrom.md`; and once, with the code
  frozen, on Criteo's 14 million users (opt-in, non-commercial licence):
  `benchmarks/results/leaky_holdouts/criteo.md`.
- `power(plan, estimand="rollout")` plans a test whose holdouts may be
  contacted: power, MDE and size for the rollout effect, and `mde_floor`, the
  smallest effect that a test of any size could confirm at those leak rates.
- `report()` shows the verdicts, and starts with the rollout effect when
  holdouts were contacted.
- README: *Why causal-finder*, with a rule-versus-model campaign example, a
  comparison with DoWhy, EconML, CausalML and DoubleML, the evidence for each
  claim, and when to use something else.
- `benchmarks/campaign_shortcuts.py`: what common shortcuts for reading a
  campaign test get wrong, on 4,000 simulated tests with known answers.
  Results in `benchmarks/results/campaign_shortcuts.md`.

### Fixed
- `CampaignEstimator` raised `ZeroDivisionError` on a contaminated test with
  neither covariates nor a model score.

### Changed
- `CampaignEstimator`'s default table has extra rows (the rollout effect); the
  existing rows and their values are unchanged.
- The real-data leaderboard (`benchmarks/results/suite/r1/`) uses the
  corrected IPW and AIPW of 0.3.1. LaLonde, IHDP and `hillstrom-uplift` were
  rerun; the other tasks are carried over from 0.3.0 and labelled. The suite's README now explains
  why DoWhy's propensity weighting fails on LaLonde (it clips both arms'
  propensities, as causal-finder did before 0.3.1).

## 0.3.1 (2026-12-22)

A bug fix for the effect on the treated, and a real-data benchmark track.

**Behaviour change:** `IPW` and `AIPW` give different (corrected) numbers for
the ATT and the ATC than 0.3.0 when many propensities are below `clip`. The
ATE and the overlap-weighted effect are unchanged. See *Fixed* below.

### Added
- A real-data track for the benchmark suite, `r1` (design: docs/design.md,
  Section 9.2). It uses public datasets where the right answer is known
  some other way:
  - LaLonde/NSW: ATT against the job-training experiment, with CPS and
    PSID controls, plus "zero" tasks with a true effect of exactly 0;
  - IHDP: CATE and ATE on real covariates with simulated outcomes;
  - Hillstrom: a randomised e-mail campaign scored as observed-outcome
    uplift and as a three-arm NBO policy, and made observational by
    sampling from the experiment, with a hidden-confounder variant;
  - Sachs: protein signalling, scored against two reference graphs.

  `benchmarks/suite/fetch.py` downloads each dataset from its source and
  checks it against a committed SHA-256; nothing is redistributed. Run it
  with `run.py --track r1`. Results and their caveats are in
  `benchmarks/results/suite/r1/`, findings in `benchmarks/suite/README.md`.
  Suites v1 and v2 are unchanged.
- The suite runner saves each finished task and seed and can resume after a
  crash (`run.py --resume`).

### Fixed
- **Behaviour change:** `IPW` and `AIPW` with `population="treated"` (the
  ATT) no longer clip the treated arm's propensity. Only the comparison
  arm's propensity is clipped, from below, since only it inflates a weight;
  `population="control"` is the mirror image, and the ATE is unchanged.
  The old clipping raised every propensity below `clip` to `clip`, which
  gave weight to controls unlike any treated unit. On LaLonde's data with
  CPS controls, where about 90% of controls have a propensity below 0.01,
  IPW's ATT moves from $5,015 below the experimental effect to $420 below.
  With PSID controls (poor overlap) it moves from $164 below to $1,150
  above: there the old clipping happened to offset the overlap bias. AIPW's
  ATT changes by at most $43 on the four LaLonde tasks.
  The `propensity_clipping` check now says which arm was clipped.

## 0.3.0 (2026-12-21)

The overlap-weighted effect for limited overlap, a better PC default, and
benchmark suite v2.

**Behaviour change:** `PC` now uses the majority collider rule by default, so
the same code can return a different graph than in 0.2.0. Pass
`collider_rule="standard"` to keep the old results.

### Changed
- `PC`'s default `collider_rule` is now `"majority"` (was `"standard"`). PC
  results change: on the discovery grid (1,200 data sets,
  `benchmarks/results/pc_collider_rules.md`) mean SHD to the true CPDAG fell
  by 0.80 (95% interval 0.63 to 0.97), and PC now beats causal-learn's
  default PC and matches its maxP rule. Runtime rises about 1.35 times. Pass
  `collider_rule="standard"` for the old behaviour.

### Added
- `benchmarks/pc_collider_rules.py`: PC's three collider rules and
  causal-learn's PC on the discovery grid, paired by data set.
- The overlap-weighted effect (ATO): `cf.ATE(..., population="overlap")`,
  answered by `AIPW` (doubly robust, with a score orthogonal to the
  propensity's role in the weights) and `IPW` (overlap weights, which balance
  covariate means exactly with the logistic default). For when overlap is
  too thin to support the ATE: the weights `e_a e_b / (e_a + e_b)` are
  bounded, so nothing is clipped. A new `overlap_population` check shows who
  the number is about. On a world where 11% of propensities are below 1% or
  above 99%, AIPW's RMSE against the true ATO is 0.051 with 96% coverage
  (AIPW on the ATE: 0.095). The ATE default is unchanged. Design:
  docs/design.md, Section 4.2.1.
- `Truth.propensity(treatment)`: each unit's true arm probabilities given
  the treatment's parents; `Truth.ate` answers the overlap-weighted effect.
- `cf.validate.overlap_weights` and `overlap_population_check`.
- `ATE.estimand`: a readable name (ATE, ATT, ATC or the overlap-weighted
  effect), used by `EffectResult.summary()`.
- Benchmark suite v2: every v1 task unchanged (all 1,000 v1 files
  byte-for-byte the same, `manifest-v2.json`) plus `ato-weak-overlap`, the
  weak-overlap data scored against the overlap-weighted effect, with
  adapters for causal-finder (AIPW, IPW, DML-PLR), EconML (`LinearDML` as a
  constant-effect partially linear model, `LinearDRLearner`) and CausalML
  (DR and X learners averaged with overlap weights). Results in
  `benchmarks/results/suite/v2/`. v1 stays reproducible from 0.2.0 and its
  Zenodo record; v2 has its own Zenodo version (see Documentation).

### Fixed
- Docs: churn, next best action (NBA) and next best offer (NBO) and campaign
  tests were used without being explained. The README, the docs home page,
  the simulate, estimation, futures, experiments, counterfactual, validate
  and evaluate READMEs, the world docstrings and the benchmark suite's task
  table now say what each banking world represents and what its treatment,
  outcome and true effect mean.
- README discovery example: PC oriented one edge backwards on the example's
  graph (`shd 1.0`), and the output had no true graph to compare with. It
  now prints the true graph, explains the collider rule, and shows the
  bootstrap edge table instead of a 37-entry dict.
- Benchmark suite: CausalML's DR learner drew its cross-fitting folds without a
  seed, so its numbers changed on every rerun. The adapter now passes the task
  seed. The committed v1 results were rerun with causal-finder 0.2.0
  (`benchmarks/results/suite/v1/0.2.0+f9aad8f.json`): every other method's
  numbers are unchanged.
- `benchmarks/suite/run.py` no longer fails when `--libraries` leaves out
  causal-finder (the results now always record causal-finder's version, since
  it makes the data).

### Documentation
- The benchmark suite's v1 datasets are on Zenodo (CC-BY-4.0):
  [10.5281/zenodo.25471833](https://doi.org/10.5281/zenodo.25471833). The
  README, the suite's README and the dataset card cite the DOI.
- Suite v2 is on Zenodo as a new version of the same record:
  [10.5281/zenodo.25481018](https://doi.org/10.5281/zenodo.25481018).

## 0.2.0 (2026-12-20)

Planning and reading campaign tests, and a public benchmark suite.

### Added
- Planning a campaign test before it runs (`cf.experiments`): `CampaignPlan`,
  `power()` (power, minimum detectable effect and sample size for each
  campaign effect and the model effect), `power_curve()` for what-ifs,
  `CampaignPlan.from_history()` (base rate, SD and cross-fitted R-squared
  from earlier data), `method="simulate"`, and `CampaignResult.mde()` for the
  sensitivity of a finished test.
- `CampaignEstimator` accepts a single selection arm (a plain A/B test).
- Variance reduction: `CampaignEstimator(adjust="cupac")` (cross-fitted
  machine-learning prediction as the adjustment covariate),
  `missing="indicator"` for customers without a pre-period, a
  `variance_reduction[arm]` check, the `cuped()` transform, and a
  `pre_period=` knob in `simulate.worlds.campaign_2x2`.
- `cf.experiments.report()`: a finished campaign test as one readout
  (Markdown or standalone HTML): design, the answer in a sentence per effect
  that follows the 95% interval, minimum detectable effects and planned
  against achieved standard errors, every check (warnings first),
  assumptions, descriptive rows labelled as not causal, and an optional
  model-ranking section. `CampaignResult.arms` holds the per-arm counts,
  holdout shares and compliance rates.
- A public benchmark suite in `benchmarks/suite/` (not part of the package):
  eight named tasks with 50 frozen seeds, adapters for causal-finder, EconML,
  CausalML, DoWhy, causal-learn and lingam, scoring against the known truth,
  paired comparisons with 95% intervals in a generated leaderboard, and
  dataset snapshots (CSV.gz, CC-BY-4.0) with committed checksums.

### Fixed
- `CausalData` no longer fails on a text column with a single value (for
  example a group column holding only holdouts); such a column is left
  untyped and cannot be a covariate.

### Documentation
- Examples print their results, so they show output when run as a script, not
  only in a notebook. The bootstrap examples set `random_state` so their numbers
  repeat.

## 0.1.1 (2026-12-18)

### Fixed
- `BacktestResult.coverage_p_value()` (used by `summary()` and
  `calibration_note()`) no longer raises `OverflowError` for backtests with
  1,030 to 2,000 scored observations. The exact binomial test now uses
  `scipy.stats.binom.pmf`.

### Documentation
- The README installs from PyPI (`pip install causal-finder` and the `viz`,
  `spark` and `mlflow` extras), lists what is inside, and introduces uplift
  modelling (S, T, X, R and DR learners; Qini, AUUC and uplift at top k%).
- A usage guide (`README.md`) in every package folder, with runnable examples,
  the options that matter, assumptions and failure modes. CI runs every example.
- Every example has its own imports, so any one can be copied and run on its
  own (before, many took `cf` and other names from earlier examples). A test
  keeps it that way.

### Project
- The repository is public. CI workflows run with read-only permissions; the
  PyPI publish jobs keep only the token permission trusted publishing needs.

## 0.1.0 (2026-12-18)

The first release. Every method is tested against simulated worlds with known
truth and, where one exists, against a reference library.

### Simulation
- Structural causal models with mixed variable types, time lags, hidden
  confounders, interventions and network spillover, with the true graph and
  true effects stored (`cf.simulate`).
- Worlds for next best offer, churn (yes/no and time to churn) and campaign
  tests with holdouts and contamination (`cf.simulate.worlds`).

### Discovery
- PC, GES, DirectLiNGAM, ICA-LiNGAM, VARLiNGAM, NOTEARS, Granger and bootstrap
  ensembles, for continuous, categorical, mixed and time-series data.

### Estimation
- Average effects: difference in means, regression adjustment, IPW, AIPW and
  DML with cross-fitting and influence-function intervals.
- Heterogeneous effects and uplift: S, T, X, R and DR learners; Qini, AUUC
  and calibration (BLP, GATES) on held-out data.
- Instrumental variables (2SLS, Wald, Anderson-Rubin intervals), campaign
  experiments (ITT, CACE, contamination), survival effects under censoring
  (Kaplan-Meier, IPW, AIPW).

### Counterfactuals
- Unit-level counterfactuals by abduction, action and prediction
  (`FittedSCM`), bounds on probabilities of causation, conformal intervals for
  individual effects.

### Futures and policy
- Scenario simulation (a temporal SCM engine and a simulator fitted to panel
  data), rolling-origin backtests.
- Treatment rules under budgets and share limits, policy trees, doubly robust
  off-policy evaluation.

### Agents and networks
- Network designs (Bernoulli, cluster, two-stage saturation), exposure
  mappings, Hájek and regression estimators that separate direct, spillover,
  total and overall effects.
- Agent dynamics with the treatment frozen, and exact effects by flipping each
  agent's own treatment.

### Validation and evaluation
- Overlap, balance and effective sample size diagnostics; sensitivity
  analysis (omitted-variable bounds); refutation tests; coverage studies.
- SHD and edge metrics, bias and RMSE against the truth, leakage checks.

### Operations
- Execution backends (sequential, joblib, Spark) with the same results for
  the same seeds; MLflow logging; a documentation site whose examples all run
  in CI.

### Known limitations
- FCI and PCMCI are not included.
- With contagion, the 1-hop network estimators underestimate spillover
  (documented in docs/agents.md).
- Conformal intervals for new units are conservative (about 99% at a 90%
  target).
