import numpy as np
import pytest

import causal_finder as cf


@pytest.fixture(scope="module")
def churn():
    return cf.simulate.worlds.churn(n=20_000, random_state=11)


def test_churn_world_shape_and_roles(churn):
    d = churn.data
    assert d.treatment == "offer" and d.outcome == "churned_6m"
    assert {"stress", "churn_time"}.isdisjoint(d.columns)
    assert d.kind("churn").value == "time_to_event"
    f = d.frame
    assert 0.05 < f.churned_6m.mean() < 0.3
    assert (f.months_observed <= 24.0).all()
    # administrative censoring is after the horizon, so the yes/no view is complete
    assert f.churned_6m.notna().all()


def test_both_churn_views_agree(churn):
    """Risk difference by the horizon from the time-to-event truth equals the yes/no ATE."""
    for offer in ("fee_waiver", "rate_bump"):
        risk = churn.truth.answer(cf.SurvivalEffect("offer", "churn", (offer, "none"), horizon=6.0, measure="risk"))
        ate = churn.truth.answer(cf.ATE("offer", "churned_6m", (offer, "none")))
        assert risk == pytest.approx(ate)
        assert ate < 0  # offers reduce churn
        surv = churn.truth.answer(cf.SurvivalEffect("offer", "churn", (offer, "none"), horizon=6.0))
        assert surv == pytest.approx(-risk)
        rmst = churn.truth.answer(cf.SurvivalEffect("offer", "churn", (offer, "none"), horizon=12.0, measure="rmst"))
        assert rmst > 0


def test_offer_effects_are_heterogeneous(churn):
    ite_fw = churn.truth.answer(
        cf.CATE("offer", "churned_6m", ("fee_waiver", "none"), by=["tenure", "segment", "log_balance", "engagement"])
    )
    lb = churn.full.log_balance.to_numpy()
    # the fee waiver helps low-balance customers more (a larger churn reduction)
    assert ite_fw[lb < 1.5].mean() < ite_fw[lb > 3.0].mean()


def test_ignoring_censoring_is_biased(churn):
    """Treating customers censored before 12 months as non-churners understates 12-month churn."""
    f = churn.full
    true_risk = (f.churn_time <= 12).mean()
    naive = ((f.months_observed <= 12) & (f.churned == 1)).mean()
    assert naive < true_risk - 0.01


def test_dropout_makes_the_yes_no_view_missing():
    ds = cf.simulate.worlds.churn(n=5_000, dropout=0.08, random_state=12)
    f = ds.data.frame
    assert ds.data.outcome == "churned_6m_obs" and f.churned_6m_obs.isna().any()
    assert "churned_6m" not in f.columns
    assert ds.truth.answer(cf.ATE("offer", "churned_6m", ("rate_bump", "none"))) < 0


def test_hidden_confounding_switch():
    clean = cf.simulate.worlds.churn(n=100, random_state=0)
    conf = cf.simulate.worlds.churn(n=100, hidden_confounding=1.0, random_state=0)
    assert not clean.truth.admg.has_edge("offer", "churned_6m", "<->")
    assert conf.truth.admg.has_edge("offer", "churned_6m", "<->")


def test_randomised_churn_naive_difference_is_unbiased():
    ds = cf.simulate.worlds.churn(n=60_000, randomized=True, random_state=13)
    f = ds.data.frame
    naive = f[f.offer == "rate_bump"].churned_6m.mean() - f[f.offer == "none"].churned_6m.mean()
    truth = ds.truth.answer(cf.ATE("offer", "churned_6m", ("rate_bump", "none")))
    se = np.sqrt(0.25 / (len(f) / 3) * 2)
    assert abs(naive - truth) < 4 * se


def test_nba_world():
    ds = cf.simulate.worlds.nba_nbo(n=30_000, random_state=14)
    f = ds.data.frame
    assert set(f.offer.cat.categories) == {"none", "credit_card", "personal_loan", "savings_plus"}
    up = ds.truth.answer(
        cf.Uplift(
            "offer",
            "converted",
            arms=("credit_card", "personal_loan", "savings_plus"),
            control="none",
            by=("age", "log_income", "digital", "products_held"),
        )
    )
    best = up.idxmax(axis=1)
    # the best offer differs between customers
    assert best.value_counts(normalize=True).max() < 0.9
    # targeting is confounded: the naive comparison differs from the truth
    naive = f[f.offer == "credit_card"].converted.mean() - f[f.offer == "none"].converted.mean()
    truth = ds.truth.answer(cf.ATE("offer", "converted", ("credit_card", "none")))
    assert abs(naive - truth) > 0.01
