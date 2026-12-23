# causal-finder benchmark suite

A fixed, versioned set of named tasks with frozen seeds. causal-finder and the
reference libraries (EconML, CausalML, DoWhy, causal-learn, lingam) run on the
same data and are scored against the known truth. Anyone can rerun it and cite
it. The design is in [docs/design.md, Section 9.1](../../docs/design.md). The
suite is not part of the installed package, and library code never imports it.

The latest results are in
[`benchmarks/results/suite/v2/LEADERBOARD.md`](../results/suite/v2/LEADERBOARD.md). The v1
results stay in [`benchmarks/results/suite/v1/`](../results/suite/v1/LEADERBOARD.md).

A separate **real-data track, r1** (LaLonde, IHDP, Hillstrom, Sachs) scores
the same libraries against an experiment, a simulated outcome on real
covariates, or a literature graph. Its truths are of a different kind, so it
has its own leaderboard: see [Real-data track (r1)](#real-data-track-r1) below
and [`benchmarks/results/suite/r1/LEADERBOARD.md`](../results/suite/r1/LEADERBOARD.md).

## Results (v2, 50 seeds, causal-finder 0.2.0 plus unreleased changes, commit 702bb7e)

All 4,150 runs finished without a failure. On the eight v1 tasks every
number is identical to the v1 run (causal-finder 0.2.0, commit f9aad8f),
except causal-finder's PC, whose default collider rule is now `"majority"`.
Paired differences with 95% intervals are in the leaderboard; the main points:

- **Weak overlap: ATE against the overlap-weighted effect.** On the ATE,
  causal-finder's default AIPW still has a larger absolute error (0.085) than
  its own partially linear DML (0.048), CausalML's X-learner (0.046) and
  EconML's `LinearDML` with the shared learners (0.042): with propensities
  near 0 and 1, the ATE leans on a few heavily weighted units. On the new
  `ato-weak-overlap` task, the same data scored against the overlap-weighted
  effect, causal-finder's AIPW has an absolute error of 0.040 (RMSE 0.046)
  and its 95% intervals cover the truth in every seed. Against it there is
  no detectable difference from its IPW and DML-PLR, EconML's `LinearDML`
  (shared learners) and CausalML's X-learner; it is better than EconML's
  `LinearDRLearner` and CausalML's DR learner averaged with overlap weights.
  The intervals are conservative here (100% coverage) because the truth is
  the sample's ATO, while the intervals target the population's.
- **PC.** With the majority collider rule causal-finder's PC has SHD 2.62
  against causal-learn's 2.96 (same adjacencies). The difference is not
  detectable over these 50 seeds; the larger discovery grid is in
  `benchmarks/results/pc_collider_rules.md`.
- **No detectable difference** on the confounded churn ATE among
  causal-finder, EconML, DoWhy and CausalML's DR learner with a cross-fitted
  propensity; on the campaign task (causal-finder and DoWhy agree exactly
  without adjustment); on DirectLiNGAM (identical to lingam's); and between
  GES implementations (identical).
- **Where causal-finder is ahead.** Its DR learner has the lowest PEHE on the
  multi-arm CATE task (tied with EconML's `LinearDRLearner`) and the best
  uplift ranking (Qini against the truth 0.99, against 0.80 to 0.94 for the
  others). These are its own simulators: see *What this suite can and
  cannot show* below.
- **Defaults matter.** CausalML's DR learner with its own propensity is off
  by 0.17 on the churn ATE (12% coverage); with a cross-fitted, clipped
  propensity it is in line with the others.
- With a hidden confounder every method is biased (coverage 58% to 82%, 12%
  for CausalML's DR learner with its own propensity);
  causal-finder's sensitivity bounds contain the truth in 96% of seeds.

## Tasks, version 2

Version 2 keeps every version 1 task unchanged (all 1,000 v1 files are
byte-for-byte the same) and adds `ato-weak-overlap`.

Five tasks use causal-finder's synthetic banking worlds (invented, with no
real customer data):

- **`churn`**: churn is a customer leaving the bank. The treatment is a
  retention offer meant to prevent it, and the outcome is 1 if the customer
  left within 6 months, so a negative effect means fewer customers leave.
- **`nba_nbo`**: next best offer (NBO), the product-offer case of next best
  action (NBA): choosing, for each customer, the product offer (or none)
  that raises their chance of taking up a product the most. The treatment is
  the offer and the outcome is 1 if the customer took up a product.
- **`campaign_2x2`**: a campaign test. A business rule and a model each pick
  customers; within each, a random holdout group is not contacted. The
  outcome is 1 if the customer took up the product.

The true effects are exact: the simulator knows every customer's outcome
under each treatment. More in the
[simulate README](../../causal_finder/simulate/README.md#ready-made-worlds).

| Task | Data | Estimand | Primary score |
|---|---|---|---|
| `ate-churn-confounded` | `churn` world, fee waiver versus nothing, observational (offers targeted on engagement and balance), 4,000 rows; `t` = 1 if offered a fee waiver, `y` = 1 if churned within 6 months | ATE on the 6-month churn rate: how it would change if everyone got the fee waiver instead of nothing (about -0.04) | absolute error |
| `ate-weak-overlap` | four covariates, propensities near 0 and 1, outcome non-linear in the covariates, 4,000 rows | ATE (about 2) | absolute error |
| `ato-weak-overlap` (v2) | the data of `ate-weak-overlap` | overlap-weighted effect (ATO): the effect averaged with weights `e (1 - e)` | absolute error |
| `ate-hidden-confounder` | `churn(hidden_confounding=0.5)`: an unobserved financial stress drives both the offer and churn | ATE; every backdoor method is biased | absolute error; also whether causal-finder's sensitivity bounds contain the truth |
| `cate-nbo-multiarm` | `nba_nbo` world, four arms (none, credit card, personal loan, savings plus) assigned by a targeting rule, 8,000 rows; `y` = 1 if the customer took up a product | CATE of each offer versus none (each customer's change in conversion), on 30% held-out rows | PEHE (averaged over offers); policy regret |
| `uplift-random-campaign` | `nba_nbo(randomized=True)`, credit card offer versus nothing, assigned at random, about 8,000 rows | uplift ranking on 30% held-out rows: are the customers whom the offer helps most ranked first? | Qini of the true uplift (1 = perfect ranking, 0 = random) |
| `campaign-2x2-contaminated` | `campaign_2x2`, rule versus model, 30% holdouts; 10% of rule and 15% of model holdouts contacted anyway, mostly those likely to convert | ITT (effect of assignment) and CACE (effect of contact on customers whose contact followed assignment) per arm; model effect (how much more the campaign gains on the model's picks) | absolute error of the model effect; coverage of each quantity |
| `discovery-linear-gaussian` | random linear-Gaussian SCM, 10 nodes, expected degree 2, 1,000 rows | CPDAG | structural Hamming distance (SHD) |
| `discovery-linear-nongaussian` | the same with uniform noise | DAG | SHD |

Each task's code is in [`cfbench/tasks.py`](cfbench/tasks.py). All tasks
share one numeric layout: covariates, treatment `t` (0 = control), outcome `y`.
The campaign task also has `arm` and `z` (assigned to the campaign; `t` is
actual contact).

## Protocol

- 50 seeds per task, frozen (1000 to 1049). The data are drawn once per seed
  and every method sees the same numbers.
- CATE and uplift methods are fitted on 70% of the rows and scored on the other
  30%, never on training rows.
- Two configurations where a library allows it: `default` (the library's own
  defaults) and `shared` (the same scikit-learn gradient boosting, with
  causal-finder's fixed `BOOSTING` settings, for every nuisance model; CausalML's
  `shared` also uses a cross-fitted propensity). CausalML has no default
  outcome learner, so it gets the shared one in both configurations. Nothing is
  tuned on the benchmark seeds.
- Comparisons are paired by seed: the mean difference in the primary score
  against causal-finder's baseline method for the task, with a 95% t-interval.
  The leaderboard calls a difference only when that interval excludes zero.
  Otherwise it says "no detectable difference".
- Failures (exceptions, non-finite numbers, wrong shapes) are counted and shown,
  with the first error, not dropped.
- Runtime is wall-clock seconds with one thread per method
  (`OMP_NUM_THREADS=1`). The leaderboard states the hardware.
- Where a method estimates something other than the task's estimand, the
  leaderboard says so in a note. For example, DML's partially linear model
  estimates a variance-weighted average effect.

## Running

```bash
pip install -e .
pip install -r benchmarks/suite/requirements.txt
pip install --no-deps lingam==1.13.0 causalml==0.18.0 forestci==0.9

python benchmarks/suite/run.py --jobs 4                     # everything installed, all 50 seeds
python benchmarks/suite/run.py --tasks ate-weak-overlap --seeds 5 --libraries cf,econml
python benchmarks/suite/run.py --leaderboard-only benchmarks/results/suite/v2/<results>.json
```

Results go to `benchmarks/results/suite/<suite version>/<causal-finder version>+<commit>.json`,
together with the regenerated `LEADERBOARD.md`. The JSON holds every run (task,
seed, method, status, runtime, scores), every library's version and the
hardware. A full run takes about an hour on 4 CPUs.

CI runs a smoke version (2 seeds, every task and library) when
`benchmarks/suite/`, the simulators or this suite's tests change
(`.github/workflows/benchmark-suite.yml`). Full runs are local, and their
results are committed.

## Dataset snapshots

```bash
python benchmarks/suite/build.py --version v2              # writes benchmarks/suite/data/v2/ (about 55 MB)
python benchmarks/suite/build.py --version v2 --archive    # also cfbench-v2.zip, for Zenodo
python benchmarks/suite/build.py --version v2 --check      # regenerate, compare with manifest-v2.json
```

Each task and seed becomes `data.csv.gz`, `truth.json`, and, depending on the
task, `rows.csv.gz` (per-row true effects) or `graph.csv` (true edges). The
folder also gets a `manifest.json` and a dataset card (`README.md`). The data
licence is CC-BY-4.0. The code is Apache-2.0.

The data are not committed (too large for git), but their checksums are, in
[`manifest-v2.json`](manifest-v2.json) (and, for v1,
[`manifest-v1.json`](manifest-v1.json)). It holds the SHA-256 of each file and a
fingerprint (the same content with 6 significant digits). A fast test
regenerates two seeds per task and compares fingerprints, so a change to a
simulator that alters a task fails CI. Such a change has to become a new suite
version, and the old one stays reproducible from its release. Files are byte-for-byte
reproducible on one machine. Between CPUs, numpy's vectorised `exp` and `sin`
can differ in the last bit, which is why the check uses fingerprints.

The v1 archive (`cfbench-v1.zip`, built with causal-finder 0.2.0) is on
Zenodo: [10.5281/zenodo.25471833](https://doi.org/10.5281/zenodo.25471833).
Its files match `manifest-v1.json`. The v2 archive (`cfbench-v2.zip`, built
from commit 1fb3d0d) is a new version of the same Zenodo record:
[10.5281/zenodo.25481018](https://doi.org/10.5281/zenodo.25481018). Its files match `manifest-v2.json`. A new suite
version gets a new Zenodo version, published by the maintainer from their own
account.

## Citing

> causal-finder benchmark suite v2. Zenodo.
> https://doi.org/10.5281/zenodo.25481018

For v1: https://doi.org/10.5281/zenodo.25471833. To cite every version (it
resolves to the latest): https://doi.org/10.5281/zenodo.25471832.

Zenodo's record page exports the citation as BibTeX and other formats. Cite
the causal-finder release you ran as well, since results depend on it.

## Real-data track (r1)

Public datasets whose answer is known some other way. The design, with every
caveat, is in [docs/design.md, Section 9.2](../../docs/design.md).

| Task | Data | Truth | Primary score |
|---|---|---|---|
| `lalonde-att-cps`, `lalonde-att-psid` | NSW job-training programme: 185 treated people with survey controls (CPS-1: 15,992; PSID-1: 2,490) instead of the experiment's own | The experiment's effect on the treated, $1,794 (SE $671) | error in dollars and in units of that SE |
| `lalonde-zero-cps`, `lalonde-zero-psid` | The experiment's 260 controls labelled treated, against the same survey controls | Exactly 0: no one in either group was trained | absolute error; does the interval contain 0 |
| `ihdp-cate`, `ihdp-ate` | IHDP: 747 children, real covariates and assignment, simulated outcome (surface B) | Exact (simulated): per-child effects and their mean | PEHE on the files' test split; absolute ATE error |
| `hillstrom-uplift` | Hillstrom e-mail test: men's e-mail against none, outcome `visit` | Randomised, so observed outcomes on held-out rows score the ranking | Qini coefficient (observed) |
| `hillstrom-nbo` | All three arms (men's, women's, none) | Randomised with probability 1/3 per arm | held-out policy value against the best single arm |
| `hillstrom-confounded` | Men's e-mail against none, made observational by sampling from the experiment on past spend and recency | The experiment's difference in means, 0.0766 (SE 0.0034) | absolute error; coverage |
| `hillstrom-hidden` | As above, with past spend removed from the covariates | As above | absolute error; do the sensitivity bounds contain the truth |
| `sachs-graph` | Sachs protein signalling, CD3/CD28 condition, 853 cells, log scale | A literature graph, scored against two versions (17 and 19 edges) | adjacency F1 |

What "seed" means on a fixed dataset: an 80% subsample (LaLonde, Sachs), a
70/30 split (Hillstrom uplift and NBO), a draw of the observational sample
(confounded Hillstrom tasks), or one of IHDP's simulated outcomes (seeds 1000
to 1049 are realisations 1 to 50). LaLonde and Sachs are also run once on the
full data (seed 0), which is the headline number; it is left out of the
averages. Seeds on one dataset share rows, so the paired intervals for
LaLonde, Hillstrom and Sachs use the corrected resampled t-test of Nadeau and
Bengio (2003), which is wider than the plain one.

IHDP realisations 51 to 100 (seeds 1050 to 1099) are held back. They are run
once the main leaderboard is written, to check that its conclusions hold on
outcomes no one looked at; that run is in
[`LEADERBOARD-held-back.md`](../results/suite/r1/LEADERBOARD-held-back.md).

### Results (r1, 50 seeds, causal-finder 0.3.1, commit 91a71e6)

All 6,813 runs finished without a failure, and the 1,200 runs on the
held-back IHDP realisations as well. The leaderboard is
[`LEADERBOARD.md`](../results/suite/r1/LEADERBOARD.md). LaLonde, IHDP and
`hillstrom-uplift` were rerun on 0.3.1. The rerun was stopped before it
finished `hillstrom-nbo`, `hillstrom-confounded`, `hillstrom-hidden` and
`sachs-graph`, so those four are carried over from the 0.3.0 run (commit
e55036c). They do not estimate an effect on the treated, the only thing 0.3.1
changed, and on the seeds that were rerun (32 for `hillstrom-nbo`, 3 for the
others) every causal-finder result was identical. With one dataset per
task and seeds that share rows, the corrected intervals are wide, so most
comparisons find no detectable difference. The main points:

- **LaLonde with CPS controls: causal-finder lands near the experiment.** On
  the full data its AIPW is $139 below the experimental effect of $1,794 (a
  fifth of the experiment's standard error) and its IPW $420 below; on the
  placebo task, where the truth is exactly 0, they are $108 and $343 off.
  EconML's `LinearDML` and CausalML's X-learner are within about $1,200, and
  DoWhy's regression and matching within about $1,000.
- **Clipping both arms' propensities breaks weighting for the ATT.** An
  earlier run of this track, on causal-finder 0.3.0 (kept as
  `0.3.0+e55036c.json`), found our IPW $5,015 too low with CPS controls. It
  clipped both arms' propensities to [0.01, 0.99], which raised the
  propensity of the roughly 90% of CPS controls below 0.01 and gave weight to
  people unlike any trainee. 0.3.1 clips only the comparison arm's
  propensity. DoWhy's propensity-score weighting is $8,405 too low for the
  same reason: it clips to [0.05, 0.95] by default, and with a clip of 1e-9
  instead the same call is about $300 too low.
- **LaLonde with PSID controls (poor overlap): causal-finder's defaults are
  off.** AIPW with its default outcome model overestimates by $2,150 on the
  full data and by $3,366 on the placebo, and IPW by $1,150 and $1,448; the
  same AIPW with the shared gradient boosting is $867 and $137 off. The
  corrected comparison cannot separate them, but default AIPW's error is
  positive in every one of the 50 subsamples on both tasks, and on the
  placebo IPW's interval contains 0 in only 64% of them. IPW was closer in
  0.3.0 ($164 and $601 off) only because the old clipping happened to offset
  the poor overlap. This matches the weak-overlap finding of the simulated
  suite: under poor overlap the outcome model extrapolates. The `overlap`
  check warns on both tasks.
- **DoWhy's propensity methods are not reproducible across machines.** Their
  default logistic regression, on unscaled covariates, stops at its iteration
  limit before converging, so its LaLonde numbers depend on the processor's
  linear algebra. Between our two runs, with the same package versions, its
  matching estimate with CPS controls moved from $533 to $1,000 below the
  experiment.
- **Library defaults can explode on real data.** EconML's `LinearDRLearner`
  with its defaults is off by millions of dollars on LaLonde (its default
  propensity floor is 1e-6, so a few near-zero propensities dominate) and by
  2.3 on the 0-to-1 Hillstrom ATE.
  CausalML's DR learner with its own propensity is off on IHDP (ATE error
  7.1, against 0.24 for causal-finder's AIPW) and covers the truth in 38% of
  confounded Hillstrom seeds. With the shared, cross-fitted nuisance models
  both are in line with the others.
- **IHDP.** For the effect per child, causal-finder's DR learner with the
  shared learners has the lowest PEHE (2.74; 2.06 on the held-back
  realisations). With its default learners (3.63) it is behind EconML's
  `LinearDRLearner` (3.18), detectably on the first 50 realisations, not on
  the held-back ones, where EconML wins in 72% of realisations. For the ATE,
  DoWhy's propensity-score weighting (0.13) and causal-finder's AIPW with
  the shared learners (0.10) beat causal-finder's default AIPW (0.24), on
  both halves. DML's partially linear model covers the ATE in about 56% of
  realisations because it estimates a variance-weighted effect, not the ATE.
  The X-learners look worse on the mean PEHE, but their median difference
  against the default DR learner is negative (-0.26): they are better on a
  typical realisation and much worse on a few, which drive the mean.
- **Hillstrom uplift and next best offer: no detectable differences.** The
  observed Qini coefficients are all within about 0.002 of each other. No
  personalised policy detectably beats sending the men's e-mail to everyone
  (the best gain is 0.001 visits per customer).
- **Hillstrom with designed confounding.** Every method with sensible
  nuisance models is within about 0.003 to 0.006 of the randomised effect
  (0.077) and covers it. With past spend hidden, every method is biased by
  about +0.007 (two standard errors of the benchmark) and coverage drops to
  62% to 90% (28% for CausalML's DR learner with its own propensity);
  causal-finder's sensitivity bounds, benchmarked on recency,
  contain the truth in every seed. The bias is small because the other
  covariates (past purchases, recency) stand in for past spend.
- **Sachs: no method recovers the signalling graph.** Every method returns 3
  to 7 edges where the reference has 17; adjacency F1 is 0.52 to 0.58 against the
  17-arc graph and 0.41 to 0.45 against the Zenodo reference, for PC, GES and
  DirectLiNGAM alike (causal-finder and the reference libraries agree on the
  adjacencies). Directions are almost all wrong: arrowhead F1 is 0.08 or less,
  and 0.004 for causal-finder's PC with its majority collider rule against
  0.08 for causal-learn's PC. NOTEARS finds 3 edges and is detectably worse.
  This is a finding about the data (feedback loops, non-linear and skewed
  measurements) as much as about the methods.
- **Held-back IHDP realisations.** The conclusions above hold on realisations
  51 to 100 except where noted: the default DR learner's gap to EconML is not
  detectable there, and CausalML's DR learner with shared learners is no
  longer detectably better than causal-finder's default AIPW on the ATE. See
  [`LEADERBOARD-held-back.md`](../results/suite/r1/LEADERBOARD-held-back.md).

Published numbers on these datasets (Dehejia and Wahba 1999 and 2002, Imbens
and Xu 2025, Shalit et al. 2017) are not listed beside ours: they use other
samples, covariates, numbers of realisations and splits, and the published
tables differ between versions of the papers. The loaders check the published
sample facts instead (sample sizes, the experimental effect, arm sizes and
visit rates).

### Running it

```bash
python benchmarks/suite/fetch.py --list                    # sources, licences, citations
python benchmarks/suite/fetch.py                           # downloads about 22 MB, checks SHA-256
python benchmarks/suite/run.py --track r1 --jobs 3 --resume
python benchmarks/suite/run.py --track r1 --tasks ihdp-cate,ihdp-ate --held-back
python benchmarks/suite/build.py --version r1 --check      # rows used per seed, against manifest-r1.json
```

None of these datasets is in this repository or in a causal-finder archive.
`fetch.py` downloads each from its source (Dehejia's NBER page, Shalit's IHDP
files, scikit-uplift's GitHub copy of Hillstrom, Zenodo for Sachs) and stops
if a file does not match its committed checksum. Read each dataset's terms
with `--list` before you use it: Sachs is CC BY 4.0; the others state no
licence. The loaders check the published facts (sample sizes, the
experimental effect, arm sizes and visit rates) and fail if they differ.

A full run takes about 1 hour 45 minutes on 4 CPUs with 3 jobs. Each Hillstrom NBO
unit needs about 2 GB of memory, and each unit runs in a fresh worker process
so that memory is returned between units. `--resume` keeps every finished unit in `<results>.partial.jsonl` and
continues from there after a crash.

`build.py --version r1` writes what is ours to publish (CC-BY-4.0): for each
task and seed, the rows of the source files that were used, the split, the
truth, and for Sachs both reference graphs, plus `sources.json` and a dataset
card. No third-party data are in it.

Criteo is opt-in (`fetch.py --sources criteo`, 311 MB, CC BY-NC-SA 4.0:
non-commercial use only). [`benchmarks/leaky_holdouts`](../leaky_holdouts) uses
it; the uplift task on it is designed but not built yet. Tübingen cause-effect
pairs wait for a non-linear two-variable method.

## Adding a method or a library

Write an adapter in [`cfbench/adapters/`](cfbench/adapters): a function
`run(task_data, seed)` that returns the family's record (see the adapters'
`__init__.py`), listed as a `Method(library, name, config, tasks, run, note)`.
Fit on `task_data.train` rows only for CATE and uplift tasks. A new library
also goes in `LIBRARIES` and `requirements.txt`.

## What this suite can and cannot show

- **Home advantage.** The worlds are causal-finder's own simulators, and its
  methods were tested on them. The tasks and scoring were fixed in the design
  note before any method ran on them, and the generator code is public. A later
  version can add an outside semi-synthetic dataset (for example IHDP or ACIC)
  once its licence is checked.
- Results describe these data-generating processes, not real data.
- Fifty seeds detect large differences only. The paired intervals say how
  large a difference could be hidden.
- Defaults differ in what they estimate. The notes in the leaderboard say
  where.
