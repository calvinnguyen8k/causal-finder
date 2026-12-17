"""PNSBounds: Tian-Pearl bounds on the probabilities of causation against the stored truth.

- The truth (sample PNS, PN, PS from both potential outcomes) lies inside the confidence interval of the
  identified set, in monotone and non-monotone, confounded and randomised worlds.
- Under asserted monotonicity the bounds collapse to the identified point, which covers the truth.
- Where the reference arm can never produce the outcome, the bounds collapse on their own.
- Monotonicity's testable implications are checked; reversing the contrast and the outcome value gives
  the same PNS.
- Slow: coverage of the identified-set interval over repeated draws.
"""

import warnings

import numpy as np
import pytest
from scipy import special

import causal_finder as cf
from causal_finder.core.exceptions import AssumptionWarning
from causal_finder.simulate.mechanisms import Bernoulli, Custom, Linear, Threshold, Uniform01

MONOTONE = cf.simulate.SCM(
    {
        "z": Linear(),
        "x": Threshold({"z": 0.8}),
        "y": Threshold({"x": 1.5, "z": 0.7}, intercept=-0.5),
    }
)


def _mixed(pa, u):
    # half the units respond to x (helped), a fifth are harmed, the rest follow z only
    p = special.expit(0.7 * pa["z"])
    kind = (u * 10).astype(int)  # u in [0, 1): first digit picks the type, the rest is the noise
    v = u * 10 - kind
    helped = np.where(pa["x"] == 1, v < 0.85, v < p * 0.5)
    harmed = np.where(pa["x"] == 1, v < 0.2, v < 0.7)
    return np.where(kind < 5, helped, np.where(kind < 7, harmed, v < p)).astype(np.int64)


NON_MONOTONE = cf.simulate.SCM(
    {"z": Linear(), "x": Threshold({"z": 0.8}), "y": Custom(_mixed, ["x", "z"], noise=Uniform01(), kind="binary")}
)


def run(ds, query, **kw):
    kw.setdefault("random_state", 0)
    kw.setdefault("outcome_model", "linear")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AssumptionWarning)
        return cf.counterfactual.PNSBounds(**kw).fit(ds.data).estimate(query)


@pytest.mark.parametrize("measure", ["pns", "pn", "ps"])
def test_monotone_world_bounds_and_point(measure):
    ds = cf.simulate.simulate(MONOTONE, 20000, random_state=1, treatment="x", outcome="y", covariates=["z"])
    q = cf.ProbabilityOfCausation("x", "y", measure=measure)
    truth = ds.truth.answer(q)
    res = run(ds, q)
    lo, hi = res.ci(0.95)
    assert lo <= truth <= hi
    assert res.bounds[0] <= res.bounds[1] + 1e-9
    assert res.estimate is None
    mono = run(ds, q, monotone=True)
    assert mono.bounds[0] == mono.bounds[1] == mono.estimate
    assert abs(mono.estimate - res.bounds[0]) < 1e-12  # the point is the lower Tian-Pearl bound here
    lo, hi = mono.ci(0.95)
    assert lo <= truth <= hi
    assert mono.diagnostics["monotonicity_implications"].status == "pass"
    assert any("monotonicity" in a.name for a in mono.assumptions)


@pytest.mark.parametrize("measure", ["pns", "pn", "ps"])
def test_non_monotone_world_truth_inside_bounds(measure):
    ds = cf.simulate.simulate(NON_MONOTONE, 20000, random_state=2, treatment="x", outcome="y", covariates=["z"])
    q = cf.ProbabilityOfCausation("x", "y", measure=measure)
    truth = ds.truth.answer(q)
    res = run(ds, q, outcome_model="boosting")
    lo, hi = res.ci(0.95)
    assert lo <= truth <= hi
    assert res.diagnostics["experimental_observational_consistency"].status == "pass"
    # the monotone point answer is wrong here (harmed units exist); the bounds are what the data support
    if measure == "pns":
        mono = run(ds, q, outcome_model="boosting", monotone=True)
        assert mono.estimate < truth - 0.05


def test_bounds_collapse_when_the_reference_arm_never_has_the_outcome():
    scm = cf.simulate.SCM(
        {
            "x": Bernoulli(0.4),
            "y": Custom(lambda pa, u: (pa["x"] * (u < 0.6)).astype(np.int64), ["x"], noise=Uniform01(), kind="binary"),
        }
    )
    ds = cf.simulate.simulate(scm, 10000, random_state=3, treatment="x", outcome="y")
    q = cf.ProbabilityOfCausation("x", "y")
    res = run(ds, q, covariates=[])
    lo, hi = res.bounds
    assert hi - lo < 0.01
    lo_ci, hi_ci = res.ci()
    assert lo_ci <= ds.truth.answer(q) <= hi_ci
    assert ds.truth.answer(cf.ProbabilityOfCausation("x", "y", measure="pn")) == 1.0
    pn = run(ds, cf.ProbabilityOfCausation("x", "y", measure="pn"), covariates=[])
    assert pn.bounds[0] > 0.99


def test_monotonicity_violation_is_flagged():
    scm = cf.simulate.SCM({"z": Linear(), "x": Threshold({"z": 0.5}), "y": Threshold({"x": -1.5, "z": 0.7})})
    ds = cf.simulate.simulate(scm, 10000, random_state=4, treatment="x", outcome="y", covariates=["z"])
    with pytest.warns(AssumptionWarning, match="monotonicity"):
        res = (
            cf.counterfactual.PNSBounds(monotone=True, outcome_model="linear", random_state=0)
            .fit(ds.data)
            .estimate(cf.ProbabilityOfCausation("x", "y"))
        )
    assert res.diagnostics["monotonicity_implications"].status == "warn"


def test_reversed_contrast_and_outcome_value_give_the_same_pns():
    ds = cf.simulate.simulate(MONOTONE, 5000, random_state=5, treatment="x", outcome="y", covariates=["z"])
    a = run(ds, cf.ProbabilityOfCausation("x", "y", (1, 0), outcome_value=1))
    b = run(ds, cf.ProbabilityOfCausation("x", "y", (0, 1), outcome_value=0))
    np.testing.assert_allclose(a.bounds, b.bounds, atol=1e-12)
    np.testing.assert_allclose(a.ci(), b.ci(), atol=1e-12)
    truth_b = ds.truth.answer(cf.ProbabilityOfCausation("x", "y", (0, 1), outcome_value=0))
    assert truth_b == ds.truth.answer(cf.ProbabilityOfCausation("x", "y"))


def test_truth_definitions():
    with pytest.raises(ValueError, match="scope"):
        cf.ProbabilityOfCausation("x", "y", scope="world")
    ds = cf.simulate.simulate(NON_MONOTONE, 3000, random_state=6, treatment="x", outcome="y")
    po = ds.truth.potential_outcomes("x", "y", (0, 1))
    f = ds.data.frame
    assert ds.truth.answer(cf.ProbabilityOfCausation("x", "y")) == np.mean((po[1] == 1) & (po[0] == 0))
    g = (f["x"] == 1) & (f["y"] == 1)
    assert ds.truth.answer(cf.ProbabilityOfCausation("x", "y", measure="pn")) == np.mean(po[0][g] == 0)
    g = (f["x"] == 0) & (f["y"] == 0)
    assert ds.truth.answer(cf.ProbabilityOfCausation("x", "y", measure="ps")) == np.mean(po[1][g] == 1)


def test_errors():
    ds = cf.simulate.simulate(MONOTONE, 1000, random_state=7, treatment="x", outcome="z")
    with pytest.raises(ValueError, match="binary outcome"):
        cf.counterfactual.PNSBounds(covariates=[]).fit(ds.data)
    ds = cf.simulate.simulate(MONOTONE, 1000, random_state=7, treatment="x", outcome="y", covariates=["z"])
    m = cf.counterfactual.PNSBounds(outcome_model="linear", random_state=0).fit(ds.data)
    with pytest.raises(TypeError, match="ProbabilityOfCausation"):
        m.estimate(cf.ATE("x", "y"))
    with pytest.raises(ValueError, match="outcome_value"):
        m.estimate(cf.ProbabilityOfCausation("x", "y", outcome_value=3))
    with pytest.raises(ValueError, match="measure"):
        cf.ProbabilityOfCausation("x", "y", measure="pq")
    res = m.estimate()
    assert res.query == cf.ProbabilityOfCausation("x", "y", (1, 0))
    assert "bounds (identified set)" in res.summary()
    assert res.to_dict()["uncertainty"]["ci95"][0] is not None


@pytest.mark.slow
@pytest.mark.parametrize("monotone", [True, False])
def test_interval_coverage_of_the_superpopulation_value(monotone):
    # Influence-function intervals target the population value. (Against each sample's own PN they
    # under-cover: the sample PN shares its denominator with the estimate, so its error is not the
    # population error.)
    measures = ("pns", "pn", "ps")
    big = cf.simulate.simulate(MONOTONE, 10, random_state=999, treatment="x", outcome="y")
    truth = {
        m: big.truth.answer(cf.ProbabilityOfCausation("x", "y", measure=m, scope="superpopulation")) for m in measures
    }
    hits = dict.fromkeys(measures, 0)
    reps = 150
    for r in range(reps):
        ds = cf.simulate.simulate(MONOTONE, 3000, random_state=1000 + r, treatment="x", outcome="y", covariates=["z"])
        for measure in measures:
            q = cf.ProbabilityOfCausation("x", "y", measure=measure)
            lo, hi = run(ds, q, monotone=monotone, random_state=r).ci(0.9)
            hits[measure] += lo <= truth[measure] <= hi
    for measure, h in hits.items():
        if monotone:
            assert 0.85 <= h / reps <= 0.96, (measure, h / reps)
        else:
            assert h / reps >= 0.9, (measure, h / reps)  # an interval for a set: conservative for the value
