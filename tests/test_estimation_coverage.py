"""Monte Carlo coverage of the effect estimators' 95% intervals (marked slow; CI's slow-and-reference job).

Over R replicates the coverage rate must fall in the central 99% range of
Binomial(R, 0.95) / R (93% to 97% for R = 500). Where the truth is known
analytically, the mean bias must also be within 4 Monte Carlo standard
errors of zero.
"""

import pytest
from estimation_worlds import confounded_binary, continuous_treatment, overlap_world, randomized_binary

import causal_finder as cf
from causal_finder.estimation import AIPW, DML, IPW, DifferenceInMeans, RegressionAdjustment
from causal_finder.validate import binomial_band, coverage_study

pytestmark = pytest.mark.slow


def _churn(s):
    return cf.simulate.worlds.churn(4_000, random_state=s)


def _nba(s):
    return cf.simulate.worlds.nba_nbo(4_000, random_state=s)


CHURN_FEE = cf.ATE("offer", "churned_6m", ("fee_waiver", "none"))
# name: (make_data, make_method, query, truth, n_reps)
CASES = {
    # linear confounded world, binary treatment: every model correctly specified
    "confounded-aipw-ate": (
        lambda s: confounded_binary(2_000, s),
        lambda: AIPW(outcome_model="linear", random_state=1),
        cf.ATE("t", "y"),
        2.0,
        500,
    ),
    "confounded-aipw-att": (
        lambda s: confounded_binary(2_000, s),
        lambda: AIPW(outcome_model="linear", random_state=1),
        cf.ATT("t", "y"),
        "superpopulation",
        500,
    ),
    "confounded-aipw-atc": (
        lambda s: confounded_binary(2_000, s),
        lambda: AIPW(outcome_model="linear", random_state=1),
        cf.ATC("t", "y"),
        "superpopulation",
        500,
    ),
    "confounded-ipw-ate": (
        lambda s: confounded_binary(2_000, s),
        lambda: IPW(random_state=1),
        cf.ATE("t", "y"),
        2.0,
        500,
    ),
    "confounded-regression-ate": (
        lambda s: confounded_binary(2_000, s),
        lambda: RegressionAdjustment(),
        cf.ATE("t", "y"),
        2.0,
        500,
    ),
    # non-linear outcome, learned by boosting
    "nonlinear-dml-irm-boosting": (
        lambda s: confounded_binary(2_000, s, nonlinear=True),
        lambda: DML("irm", random_state=1),
        cf.ATE("t", "y"),
        2.0,
        300,
    ),
    # binary outcome with a low base rate (about 11%), three arms
    "churn-aipw-linear-ate": (
        _churn,
        lambda: AIPW(outcome_model="linear", random_state=1),
        CHURN_FEE,
        "superpopulation",
        500,
    ),
    "churn-aipw-linear-att": (
        _churn,
        lambda: AIPW(outcome_model="linear", random_state=1),
        cf.ATT("offer", "churned_6m", ("rate_bump", "none")),
        "superpopulation",
        500,
    ),
    "churn-aipw-boosting-ate": (_churn, lambda: AIPW(random_state=1), CHURN_FEE, "superpopulation", 300),
    # four arms
    "nba-aipw-ate": (
        _nba,
        lambda: AIPW(outcome_model="linear", random_state=1),
        cf.ATE("offer", "converted", ("credit_card", "none")),
        "superpopulation",
        500,
    ),
    "nba-ipw-ate": (
        _nba,
        lambda: IPW(random_state=1),
        cf.ATE("offer", "converted", ("personal_loan", "none")),
        "superpopulation",
        500,
    ),
    # overlap-weighted effect (ATO): weak overlap (11% of propensities below 1% or above 99%), non-linear outcome
    "weak-overlap-aipw-ato": (
        lambda s: overlap_world(4_000, s),
        lambda: AIPW(random_state=1),
        cf.ATE("t", "y", population="overlap"),
        "superpopulation",
        300,
    ),
    "weak-overlap-ipw-ato": (
        lambda s: overlap_world(4_000, s),
        lambda: IPW(random_state=1),
        cf.ATE("t", "y", population="overlap"),
        "superpopulation",
        300,
    ),
    "nba-aipw-ato": (
        _nba,
        lambda: AIPW(outcome_model="linear", random_state=1),
        cf.ATE("offer", "converted", ("credit_card", "none"), population="overlap"),
        "superpopulation",
        300,
    ),
    "nba-ipw-ato": (
        _nba,
        lambda: IPW(random_state=1),
        cf.ATE("offer", "converted", ("personal_loan", "none"), population="overlap"),
        "superpopulation",
        300,
    ),
    # continuous treatment, constant effect
    "continuous-dml-plr-linear": (
        lambda s: continuous_treatment(2_000, s, heterogeneous=False),
        lambda: DML("plr", outcome_model="linear", treatment_model="linear", random_state=1),
        cf.ATE("d", "y", (1, 0)),
        1.8,
        500,
    ),
    "continuous-dml-plr-boosting": (
        lambda s: continuous_treatment(2_000, s, heterogeneous=False),
        lambda: DML("plr", random_state=1),
        cf.ATE("d", "y", (1, 0)),
        1.8,
        300,
    ),
    # randomised experiment
    "randomized-dim": (
        lambda s: randomized_binary(500, s),
        lambda: DifferenceInMeans(),
        cf.ATE("t", "y"),
        1.5,
        500,
    ),
    "randomized-regression": (
        lambda s: randomized_binary(500, s),
        lambda: RegressionAdjustment(),
        cf.ATE("t", "y"),
        1.5,
        500,
    ),
}

# learned nuisances converge slower than parametric ones: their small finite-sample bias (for example
# +0.002 for PLR with boosting at n = 2000, a sixth of a standard error) is not tested against 4 MC SEs
BIAS_CHECKED = {k for k, v in CASES.items() if isinstance(v[3], float) and "boosting" not in k}


@pytest.mark.parametrize("name", list(CASES))
def test_interval_coverage(name):
    make_data, make_method, query, truth, n_reps = CASES[name]
    study = coverage_study(make_data, make_method, query, n_reps=n_reps, seed=7, truth=truth)
    s = study.summary()
    assert s["n_failed"] == 0, study.frame["error"].dropna().iloc[0]
    assert study.within_band, s
    if name in BIAS_CHECKED:
        assert abs(s["bias"]) < 4 * s["bias_se"], s


def test_ipw_att_interval_is_conservative():
    """Documented: for the ATT, IPW treats the propensities as known, so its interval over-covers."""
    study = coverage_study(
        lambda s: confounded_binary(2_000, s), lambda: IPW(random_state=1), cf.ATT("t", "y"), n_reps=300, seed=7
    )
    assert study.coverage >= binomial_band(300)[0]
    assert study.se_ratio > 1.1


def test_dr_learner_pointwise_interval_coverage():
    """The linear DR learner's interval for tau(v) = 2 + x1 covers at the nominal rate at fixed points."""
    import numpy as np
    import pandas as pd

    from causal_finder.estimation import DRLearner

    points = pd.DataFrame({"x1": [-1.5, 0.0, 1.5], "x2": [0.0, 0.5, -0.5], "x3": [0.0, 1.0, 0.0]})
    truth = 2 + points["x1"].to_numpy()
    covered = []
    for seed in np.random.SeedSequence(11).generate_state(400):
        est = DRLearner(outcome_model="linear", random_state=0).fit(confounded_binary(2_000, int(seed)).data)
        iv = est.predict_interval(points)
        covered.append((iv["lo"].to_numpy() <= truth) & (truth <= iv["hi"].to_numpy()))
    rates = np.mean(covered, axis=0)
    lo, hi = binomial_band(400)
    assert ((lo <= rates) & (rates <= hi)).all(), rates


def test_sensitivity_bound_confidence_limits_cover_the_population_bounds():
    """One-sided limits of the general bounds (Chernozhukov et al., 2022) at a fixed confounding strength.

    The population bounds are the true ATE (2) plus and minus the half-width from one sample of
    400,000 rows (that half-width varies by about 0.001 between seeds; the estimate itself by about
    0.005, which is why the known ATE is used). Each of 400 replicates of 5,000 rows should put its
    lower limit below the lower bound, and its upper limit above the upper bound, at about 95%.
    """
    kw = {"cf_y": 0.1, "cf_d": 0.1}
    big = AIPW(outcome_model="linear", random_state=0).fit(confounded_binary(400_000, 1).data)
    row = big.sensitivity(**kw).scenarios.iloc[0]
    half = (row.estimate_upper - row.estimate_lower) / 2
    pop_lower, pop_upper = 2.0 - half, 2.0 + half
    reps = 400
    lo_hit = hi_hit = 0
    for r in range(reps):
        ds = confounded_binary(5_000, 80_000 + r)
        row = AIPW(outcome_model="linear", random_state=r).fit(ds.data).sensitivity(**kw).scenarios.iloc[0]
        lo_hit += row.ci_lower <= pop_lower
        hi_hit += row.ci_upper >= pop_upper
    band = binomial_band(reps)
    assert band[0] <= lo_hit / reps <= band[1], lo_hit / reps
    assert band[0] <= hi_hit / reps <= band[1], hi_hit / reps
