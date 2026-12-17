"""Instrumental variables: two-stage least squares, the Wald estimator and Anderson-Rubin sets.

Known truth: a confounded treatment with a valid instrument, where least squares is biased and
two-stage least squares recovers the effect; a binary instrument and binary treatment with
heterogeneous effects, where the estimate is the compliers' average effect, not the average effect.
The Anderson-Rubin set is checked point by point against a direct robust test of each value.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.estimation import ARSet, TwoStageLS, Wald, anderson_rubin
from causal_finder.estimation.iv import first_stage, ols, tsls


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def iv_world(n=4000, strength=1.0, effect=2.0, n_instruments=1, seed=0, clusters=None):
    """d = strength * z + u + e, y = effect * d + 2u + x + noise: u confounds, z is valid."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, n_instruments))
    u = rng.standard_normal(n)
    x = rng.standard_normal(n)
    d = strength * Z.sum(axis=1) / np.sqrt(n_instruments) + u + 0.5 * x + rng.standard_normal(n)
    y = effect * d + 2 * u + x + rng.standard_normal(n) * (1 + 0.5 * np.abs(x))
    frame = pd.DataFrame({"d": d, "y": y, "x": x})
    for j in range(n_instruments):
        frame[f"z{j}"] = Z[:, j]
    if clusters is not None:
        frame["g"] = rng.integers(0, clusters, n)
    return frame


def data_of(frame, covariates=("x",)):
    return cf.CausalData(frame, treatment="d", outcome="y", covariates=list(covariates))


def ar_direct(y, d, Z, W, b0, cov_type="HC1"):
    """Robust Wald test that the instruments' coefficients are zero in y - b0 d ~ Z + W."""
    Z = Z.reshape(len(y), -1)
    m = Z.shape[1]
    fit = ols(y - b0 * d, np.column_stack([Z, W]), cov_type)
    g, V = fit["beta"][:m], fit["cov"][:m, :m]
    return float(g @ np.linalg.solve(V, g))


# --------------------------------------------------------------------------- known truth
def test_tsls_recovers_the_effect_where_least_squares_is_biased():
    frame = iv_world(n=20_000, seed=1)
    data = data_of(frame)
    r = TwoStageLS("z0").fit(data).estimate()
    lo, hi = r.ci()
    assert lo < 2.0 < hi
    assert abs(r.estimate - 2.0) < 0.05
    ols_b = ols(frame["y"].to_numpy(), np.column_stack([np.ones(len(frame)), frame[["d", "x"]]]))["beta"][1]
    assert ols_b - 2.0 > 0.4  # confounding by u biases least squares upwards
    assert r.diagnostics["first_stage"].status == "pass"
    assert r.diagnostics["anderson_rubin"].status == "pass"
    assert r.uncertainty.kind == "analytic"


def test_several_instruments_and_categorical_instrument():
    frame = iv_world(n=20_000, n_instruments=3, seed=2)
    r = TwoStageLS(["z0", "z1", "z2"]).fit(data_of(frame)).estimate()
    assert abs(r.estimate - 2.0) < 0.06
    # a three-level categorical instrument, one-hot encoded
    rng = np.random.default_rng(3)
    n = 20_000
    level = rng.integers(0, 3, n)
    u = rng.standard_normal(n)
    d = np.array([0.0, 1.0, 2.5])[level] + u + rng.standard_normal(n)
    y = 1.5 * d + 2 * u + rng.standard_normal(n)
    df = pd.DataFrame({"d": d, "y": y, "lvl": pd.Categorical(np.array(["a", "b", "c"])[level])})
    est = TwoStageLS("lvl").fit(cf.CausalData(df, treatment="d", outcome="y")).estimate()
    assert abs(est.estimate - 1.5) < 0.05
    assert (
        est.diagnostics["first_stage"].value["instruments"] == ["lvl[b]", "lvl[c]"]
        or len(est.diagnostics["first_stage"].value["instruments"]) == 2
    )


def test_binary_instrument_gives_the_compliers_effect_not_the_average_effect():
    rng = np.random.default_rng(4)
    n = 200_000
    z = rng.integers(0, 2, n)
    kind = rng.choice(["complier", "always", "never"], n, p=[0.6, 0.15, 0.25])
    d = np.where(kind == "always", 1, np.where(kind == "never", 0, z))
    x = rng.standard_normal(n)
    effect = np.where(kind == "complier", 1.0, 3.0) + 0.5 * x  # compliers' mean effect 1, everyone's 1.6
    y = 0.5 * x + np.where(kind == "always", 2.0, 0.0) + effect * d + rng.standard_normal(n)
    frame = pd.DataFrame({"z": z, "d": d, "y": y, "x": x})
    data = cf.CausalData(frame, treatment="d", outcome="y", covariates=["x"])
    late = float(effect[kind == "complier"].mean())
    w = Wald("z").fit(data)
    r = w.estimate()
    assert abs(r.estimate - late) < 4 * r.uncertainty.se
    assert abs(r.estimate - float(effect.mean())) > 10 * r.uncertainty.se
    comp = w.components
    assert comp["ratio"] == pytest.approx(r.estimate, rel=1e-10)
    assert comp["itt_treatment"] == pytest.approx(0.6, abs=0.01)
    # covariates make it more precise, not different
    t = TwoStageLS("z", covariates=["x"]).fit(data).estimate()
    assert abs(t.estimate - late) < 4 * t.uncertainty.se
    assert t.uncertainty.se < r.uncertainty.se


def test_wald_equals_tsls_with_only_a_constant():
    frame = iv_world(seed=5)
    frame["zb"] = (frame["z0"] > 0).astype(int)
    data = data_of(frame, covariates=())
    w = Wald("zb").fit(data).estimate()
    t = TwoStageLS("zb", covariates=()).fit(data).estimate()
    assert w.estimate == pytest.approx(t.estimate, rel=1e-12)
    assert w.uncertainty.se == pytest.approx(t.uncertainty.se, rel=1e-12)


def test_contrast_scales_the_estimate():
    frame = iv_world(seed=6)
    data = data_of(frame)
    fit = TwoStageLS("z0").fit(data)
    one = fit.estimate()
    two = fit.estimate(cf.ATE("d", "y", (3, 1)))
    assert two.estimate == pytest.approx(2 * one.estimate)
    assert two.uncertainty.se == pytest.approx(2 * one.uncertainty.se)


# --------------------------------------------------------------------------- Anderson-Rubin
@pytest.mark.parametrize("strength", [1.0, 0.05, 0.01])
def test_anderson_rubin_set_matches_a_direct_test_on_a_grid(strength):
    frame = iv_world(n=2000, strength=strength, seed=7)
    y, d = frame["y"].to_numpy(), frame["d"].to_numpy()
    Z = frame[["z0"]].to_numpy()
    W = np.column_stack([np.ones(len(y)), frame["x"]])
    ar = anderson_rubin(y, d, Z, W, 0.95)
    crit = 3.841458820694124
    grid = np.concatenate([np.linspace(-50, 50, 2001), np.linspace(1, 3, 401)])
    for b0 in grid:
        s = ar_direct(y, d, Z, W, b0)
        if abs(s - crit) > 1e-6:
            assert ar.contains(b0) == (s <= crit), (b0, s, ar)
    assert ar.shape in ("bounded", "union", "unbounded")


def test_anderson_rubin_shapes_follow_the_instrument_strength():
    def shape(strength, seed=8):
        frame = iv_world(n=2000, strength=strength, seed=seed)
        return TwoStageLS("z0").fit(data_of(frame)).anderson_rubin().shape

    assert shape(1.0) == "bounded"
    # with no first stage at all the set is the whole line or two rays, never a bounded interval
    assert shape(0.0) in ("union", "unbounded")


def test_anderson_rubin_with_several_instruments_matches_a_direct_test():
    for seed, strength in [(9, 1.0), (10, 0.03)]:
        frame = iv_world(n=2000, strength=strength, n_instruments=2, seed=seed)
        y, d = frame["y"].to_numpy(), frame["d"].to_numpy()
        Z = frame[["z0", "z1"]].to_numpy()
        W = np.column_stack([np.ones(len(y)), frame["x"]])
        ar = anderson_rubin(y, d, Z, W, 0.95)
        crit = 5.991464547107979
        for b0 in np.concatenate([np.linspace(-40, 40, 1601), np.linspace(1.5, 2.5, 201)]):
            s = ar_direct(y, d, Z, W, b0)
            if abs(s - crit) > 1e-5:
                assert ar.contains(b0) == (s <= crit), (seed, b0, s, ar)


def test_narrow_anderson_rubin_set_with_several_instruments_is_found():
    frame = iv_world(n=200_000, strength=3.0, n_instruments=3, seed=11)
    y, d = frame["y"].to_numpy(), frame["d"].to_numpy()
    Z = frame[["z0", "z1", "z2"]].to_numpy()
    W = np.column_stack([np.ones(len(y)), frame["x"]])
    ar = anderson_rubin(y, d, Z, W, 0.95)
    assert ar.shape == "bounded"
    assert ar.lo < 2.0 < ar.hi and ar.hi - ar.lo < 0.05
    crit = 7.814727903251178
    assert ar_direct(y, d, Z, W, ar.lo) == pytest.approx(crit, rel=1e-6)
    assert ar_direct(y, d, Z, W, ar.hi) == pytest.approx(crit, rel=1e-6)


def test_weak_instrument_switches_to_the_anderson_rubin_interval():
    frame = iv_world(n=1000, strength=0.03, seed=12)
    fit = TwoStageLS("z0").fit(data_of(frame))
    r = fit.estimate()
    assert r.diagnostics["first_stage"].status == "warn"
    assert r.uncertainty.kind == "anderson-rubin"
    assert r.ci(0.9) == fit.anderson_rubin(0.9).as_interval() or not np.isfinite(r.ci(0.9)[0])
    wald = TwoStageLS("z0", interval="wald").fit(data_of(frame)).estimate()
    assert wald.uncertainty.kind == "analytic"
    assert np.isfinite(wald.ci()).all()
    strong = TwoStageLS("z0", interval="anderson-rubin").fit(data_of(iv_world(seed=13))).estimate()
    assert strong.uncertainty.kind == "anderson-rubin"
    lo, hi = strong.ci()
    assert lo < strong.estimate < hi


def test_arset_helpers():
    assert ARSet(1, 2, "bounded", 0.95).contains(1.5)
    assert not ARSet(1, 2, "union", 0.95).contains(1.5)
    assert ARSet(1, 2, "union", 0.95).contains(5)
    assert ARSet(1, 2, "union", 0.95).as_interval() == (-np.inf, np.inf)
    s = ARSet(0, 5, "disjoint", 0.95, ((0, 1), (4, 5)))
    assert s.contains(0.5) and not s.contains(2) and s.as_interval() == (0, 5)
    assert np.isnan(ARSet(np.nan, np.nan, "empty", 0.95).as_interval()[0])


# --------------------------------------------------------------------------- pieces and errors
def test_first_stage_f_equals_the_squared_t_statistic_for_one_instrument():
    frame = iv_world(seed=14)
    d = frame["d"].to_numpy()
    W = np.column_stack([np.ones(len(d)), frame["x"]])
    fs = first_stage(d, frame[["z0"]].to_numpy(), W)
    fit = ols(d, np.column_stack([frame[["z0"]].to_numpy(), W]))
    assert fs["F"] == pytest.approx(fit["beta"][0] ** 2 / fit["cov"][0, 0])


def test_tsls_equals_least_squares_when_the_treatment_is_its_own_instrument():
    frame = iv_world(seed=15)
    y, d = frame["y"].to_numpy(), frame["d"].to_numpy()
    W = np.column_stack([np.ones(len(y)), frame["x"]])
    a = tsls(y, d, d, W)
    b = ols(y, np.column_stack([d, W]))
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-10)
    np.testing.assert_allclose(a["cov"], b["cov"], rtol=1e-8)


def test_cluster_errors_are_larger_with_shared_shocks():
    rng = np.random.default_rng(16)
    n, G = 6000, 60
    g = rng.integers(0, G, n)
    shock = rng.standard_normal(G)[g]
    z = rng.standard_normal(G)[g] + 0.3 * rng.standard_normal(n)  # instrument varies mostly by cluster
    u = rng.standard_normal(n)
    d = z + u + rng.standard_normal(n)
    y = 2 * d + 2 * u + 2 * shock + rng.standard_normal(n)
    df = pd.DataFrame({"z": z, "d": d, "y": y, "g": g})
    data = cf.CausalData(df, treatment="d", outcome="y")
    plain = TwoStageLS("z").fit(data).estimate()
    clus = TwoStageLS("z", cluster="g").fit(data).estimate()
    assert clus.estimate == pytest.approx(plain.estimate)
    assert clus.uncertainty.se > 1.5 * plain.uncertainty.se


def test_errors():
    frame = iv_world(seed=17)
    frame["zb"] = (frame["z0"] > 0).astype(int)
    data = data_of(frame)
    with pytest.raises(ValueError, match="cov_type"):
        TwoStageLS("z0", cov_type="HC2").fit(data)
    assert Wald("zb").fit(data).covs_ == []  # the data's covariates are ignored: the ratio has none
    with pytest.raises(ValueError, match="one binary instrument"):
        Wald("z0").fit(data_of(frame, covariates=()))
    with pytest.raises(ValueError, match="cannot also be"):
        TwoStageLS("x", covariates=["x"]).fit(data)
    with pytest.raises(ValueError, match="cannot also be"):
        TwoStageLS("d").fit(data)
    with pytest.raises(KeyError):
        TwoStageLS("nope").fit(data)
    with pytest.raises(ValueError, match="interval"):
        TwoStageLS("z0", interval="bogus").fit(data)
    with pytest.raises(TypeError):
        TwoStageLS("z0").fit(data).estimate(cf.ATE("d", "y", (1, 0), population="treated"))
    with pytest.raises(ValueError, match="cov_type"):
        anderson_rubin(
            frame["y"].to_numpy(),
            frame["d"].to_numpy(),
            frame[["z0"]].to_numpy(),
            np.ones((len(frame), 1)),
            cov_type="HC2",
        )


# --------------------------------------------------------------------------- coverage (slow)
@pytest.mark.slow
def test_anderson_rubin_covers_with_a_weak_instrument_where_wald_does_not():
    """Weak instrument, strong endogeneity: Wald intervals under-cover, Anderson-Rubin sets do not."""
    reps, n, beta = 500, 500, 1.0
    ar_hits = wald_hits = 0
    for r in range(reps):
        rng = np.random.default_rng(90_000 + r)
        z = rng.standard_normal(n)
        u = rng.standard_normal(n)
        d = 0.05 * z + u + 0.3 * rng.standard_normal(n)  # concentration parameter about 1
        y = beta * d + u + 0.2 * rng.standard_normal(n)  # errors correlated about 0.95
        W = np.ones((n, 1))
        fit = tsls(y, d, z, W)
        b, se = fit["beta"][0], np.sqrt(fit["cov"][0, 0])
        wald_hits += abs(b - beta) <= 1.959964 * se
        ar_hits += anderson_rubin(y, d, z, W, 0.95).contains(beta)
    ar_cov, wald_cov = ar_hits / reps, wald_hits / reps
    assert 0.92 <= ar_cov <= 0.98, ar_cov
    assert wald_cov < 0.85, wald_cov
