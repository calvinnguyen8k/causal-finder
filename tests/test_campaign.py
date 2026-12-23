"""Campaign experiments (selection arm x holdout/campaign, with actual contact) against known truth.

The eight scenarios of docs/design.md, Section 10.7, on the ``campaign_2x2`` world, whose truth is
computed from each customer's potential outcomes:

1. no contamination: ITT = CACE = truth;
2. random contamination: the ITT is diluted, the CACE recovers the compliers' effect, and the
   "who was contaminated" check passes;
3. contamination targeted at high-baseline customers: per-protocol is biased (and matches its own
   biased limit), the check warns, ITT and CACE are still right;
4. a "sure things" model: the model effect (interaction) is about zero although the model's
   customers convert far more; the descriptive rows are labelled non-causal;
5. a contamination gap between arms: the ITT model effect is still right; both gap checks warn;
6. an exclusion violation: the CACE estimates the Wald limit, not the compliers' effect;
7. a weak first stage (slow): the table's interval is Anderson-Rubin and covers at the nominal rate;
8. a sample ratio mismatch is detected.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, CampaignResult, FactorialCampaign
from causal_finder.simulate.worlds import campaign_2x2


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def run(seed=1, estimator=None, **kw):
    kw.setdefault("holdout_share", 0.5)
    ds = campaign_2x2(random_state=seed, **kw)
    est = estimator or {}
    res = CampaignEstimator(ds.design, **est).fit(ds.data).estimate()
    return ds, res, res.table()


def near(row, truth, k=4.0):
    return abs(row["estimate"] - truth) <= k * row["se"]


# --------------------------------------------------------------------------- the eight scenarios
def test_1_no_contamination_itt_equals_cace_equals_truth():
    ds, res, tab = run(seed=11)
    assert isinstance(res, CampaignResult)
    for arm in ("rule", "model"):
        itt, cace = tab.loc[f"campaign effect ({arm}), ITT"], tab.loc[f"campaign effect ({arm}), CACE"]
        truth = ds.truth.per_arm.loc[arm]
        assert truth["itt"] == pytest.approx(truth["cace"], abs=1e-12)
        assert near(itt, truth["itt"])
        assert cace["estimate"] == pytest.approx(itt["estimate"], abs=1e-10)  # contact = assignment
        assert res.diagnostics[f"contamination[{arm}]"].status == "pass"
        assert res.diagnostics[f"who_contaminated[{arm}]"].status == "not_run"
    model = tab.loc["model effect (model - rule), ITT"]
    assert near(model, ds.truth.interaction["itt"])
    assert model["estimate"] > 3 * model["se"]  # the responders model adds uplift


def test_2_random_contamination_dilutes_the_itt_and_the_cace_recovers_the_effect():
    ds, res, tab = run(seed=12, contamination=0.15)
    for arm in ("rule", "model"):
        truth = ds.truth.per_arm.loc[arm]
        assert truth["itt"] < 0.9 * truth["cace"]
        itt, cace = tab.loc[f"campaign effect ({arm}), ITT"], tab.loc[f"campaign effect ({arm}), CACE"]
        assert near(itt, truth["itt"]) and near(cace, truth["cace"])
        assert cace["estimate"] > itt["estimate"]
        assert res.diagnostics[f"contamination[{arm}]"].status == "warn"
        assert res.diagnostics[f"contamination[{arm}]"].value["rate"] == pytest.approx(truth["contamination"], abs=0.01)
        assert res.diagnostics[f"who_contaminated[{arm}]"].status == "pass"
        assert res.diagnostics[f"first_stage[{arm}]"].status == "pass"
    assert near(tab.loc["model effect (model - rule), CACE"], ds.truth.interaction["cace"])


def test_3_targeted_contamination_biases_per_protocol_but_not_itt_or_cace():
    ds, res, tab = run(seed=13, contamination=0.3, contamination_by="baseline", estimator={"naive": True})
    for arm in ("rule", "model"):
        truth = ds.truth.per_arm.loc[arm]
        pp = tab.loc[f"per-protocol ({arm})"]
        assert not pp["causal"] and pp["estimand"] == "naive"
        assert near(pp, truth["per_protocol"])
        assert abs(truth["per_protocol"] - truth["cace"]) > 4 * pp["se"]  # the bias is real
        assert not near(pp, truth["cace"])
        assert near(tab.loc[f"as-treated ({arm})"], truth["as_treated"])
        assert near(tab.loc[f"campaign effect ({arm}), ITT"], truth["itt"])
        assert near(tab.loc[f"campaign effect ({arm}), CACE"], truth["cace"])
        assert res.diagnostics[f"who_contaminated[{arm}]"].status == "warn"


def test_4_sure_things_model_has_no_model_effect_and_descriptive_rows_are_not_causal():
    ds, res, tab = run(seed=14, model="sure_things", rule="random")
    inter = ds.truth.interaction
    assert abs(inter["itt"]) < 0.01
    assert inter["selection_difference"] > 0.05  # the model picks customers who convert anyway
    model = tab.loc["model effect (model - rule), ITT"]
    assert near(model, inter["itt"])
    assert abs(model["estimate"]) < 4 * model["se"] + 0.01
    sel = tab.loc["selection difference (model - rule), holdouts"]
    camp = tab.loc["campaign groups (model - rule)"]
    assert not sel["causal"] and not camp["causal"]
    assert sel["estimand"] == camp["estimand"] == "descriptive"
    assert near(sel, inter["selection_difference"])
    assert near(camp, inter["campaign_group_difference"])
    assert camp["estimate"] > 10 * model["se"]  # B4 - B2 would wrongly credit the model


def test_5_contamination_gap_between_arms():
    ds, res, tab = run(seed=15, contamination={"rule": 0.0, "model": 0.15})
    inter = ds.truth.interaction
    assert near(tab.loc["model effect (model - rule), ITT"], inter["itt"])
    assert near(tab.loc["model effect (model - rule), CACE"], inter["cace"])
    assert res.diagnostics["contamination_gap[model - rule]"].status == "warn"
    assert res.diagnostics["cace_interaction[model - rule]"].status == "warn"
    assert res.diagnostics["contamination[rule]"].status == "pass"


def test_6_exclusion_violation_moves_the_cace_to_the_wald_limit():
    ds, res, tab = run(seed=16, contamination=0.2, exclusion=-0.03)
    for arm in ("rule", "model"):
        truth = ds.truth.per_arm.loc[arm]
        cace = tab.loc[f"campaign effect ({arm}), CACE"]
        assert abs(truth["wald_limit"] - truth["cace"]) > 0.02
        assert near(cace, truth["wald_limit"])
        assert not near(cace, truth["cace"])
        assert near(tab.loc[f"campaign effect ({arm}), ITT"], truth["itt"])  # the ITT is still right
    names = [a.name for a in res.assumptions]
    assert any(n.startswith("exclusion") for n in names)


@pytest.mark.slow
def test_7_weak_first_stage_uses_anderson_rubin_and_covers():
    reps, hits, ar_hits, weak = 300, 0, 0, 0
    for r in range(reps):
        ds = campaign_2x2(
            n_base=20_000,
            volume=2000,
            holdout_share=0.5,
            contamination=0.49,
            non_delivery=0.49,
            contamination_by="baseline",
            non_delivery_by="low_engagement",
            random_state=70_000 + r,
        )
        est = CampaignEstimator(ds.design).fit(ds.data)
        res = est.estimate()
        row = res.table().loc["campaign effect (rule), CACE"]
        truth = ds.truth.per_arm.loc["rule", "cace"]
        info = est.per_arm_["rule"]
        if info["first_stage_F"] < 10:
            weak += 1
            assert res.diagnostics["first_stage[rule]"].status == "warn"
            assert "Anderson-Rubin" in row["note"]
            assert (row["ci_low"], row["ci_high"]) == info["ar"].as_interval()
        hits += row["ci_low"] <= truth <= row["ci_high"]
        ar_hits += info["ar"].contains(truth)
    assert weak > reps // 2
    assert 0.92 <= ar_hits / reps <= 0.98, ar_hits / reps
    assert hits / reps >= 0.92, hits / reps


def test_8_sample_ratio_mismatch_is_detected():
    _, res, _ = run(seed=17, actual_holdout_share=0.47)
    assert res.diagnostics["sample_ratio[rule]"].status == "warn"
    assert res.diagnostics["sample_ratio[model]"].status == "warn"
    _, ok, _ = run(seed=17)
    assert ok.diagnostics["sample_ratio[rule]"].status == "pass"
    assert ok.diagnostics["holdout_balance[rule]"].status == "pass"


# --------------------------------------------------------------------------- options
def test_lin_adjustment_is_more_precise_and_still_right():
    ds, _, plain = run(seed=18, contamination=0.1, outcome="continuous")
    _, _, lin = run(seed=18, contamination=0.1, outcome="continuous", estimator={"adjust": "lin"})
    for arm in ("rule", "model"):
        truth = ds.truth.per_arm.loc[arm]
        a, b = plain.loc[f"campaign effect ({arm}), ITT"], lin.loc[f"campaign effect ({arm}), ITT"]
        assert near(b, truth["itt"]) and near(lin.loc[f"campaign effect ({arm}), CACE"], truth["cace"])
        assert b["se"] < a["se"]
    assert "relative lift (rule), ITT" not in lin.index  # continuous outcome


def test_relative_lift_and_incremental_total():
    ds, res, tab = run(seed=19)
    for arm in ("rule", "model"):
        truth = ds.truth.per_arm.loc[arm]
        itt = tab.loc[f"campaign effect ({arm}), ITT"]
        total = tab.loc[f"incremental total ({arm}), ITT"]
        assert total["estimate"] == pytest.approx(itt["estimate"] * truth["n_campaign"])
        assert near(total, truth["incremental_total"])
        lift = tab.loc[f"relative lift ({arm}), ITT"]
        assert near(lift, truth["itt"] / truth["holdout_mean"])


def test_cluster_errors_and_itt_only():
    ds = campaign_2x2(holdout_share=0.5, contamination=0.1, random_state=20)
    frame = ds.data.frame.assign(branch=np.arange(len(ds.data.frame)) % 40)
    data = cf.CausalData(frame, treatment="contacted", outcome="converted", covariates=list(ds.data.covariates))
    a = CampaignEstimator(ds.design).fit(data).estimate().table()
    b = CampaignEstimator(ds.design, cluster="branch").fit(data).estimate().table()
    assert b["estimate"].to_numpy() == pytest.approx(a["estimate"].to_numpy())
    assert not np.allclose(b["se"], a["se"])
    itt_only = CampaignEstimator(ds.design, estimands=("itt",)).fit(data).estimate().table()
    assert not any("CACE" in q for q in itt_only.index)
    no_contact = FactorialCampaign(selection="selection_arm", assigned="group", reference_arm="rule")
    t = CampaignEstimator(no_contact, estimands=("itt",)).fit(data).estimate()
    assert "contamination[rule]" not in t.diagnostics
    with pytest.raises(ValueError, match="contacted"):
        CampaignEstimator(no_contact).fit(data)


def test_overlapping_arms_are_flagged():
    _, res, _ = run(seed=21, arms="overlap")
    assert res.diagnostics["arm_overlap"].status == "warn"
    _, res2, _ = run(seed=21)
    assert "arm_overlap" not in res2.diagnostics


def test_reference_arm_defaults_to_sorted_order_and_can_be_set():
    ds = campaign_2x2(holdout_share=0.5, random_state=22)
    d0 = FactorialCampaign(selection="selection_arm", assigned="group", contacted="contacted")
    tab = CampaignEstimator(d0).fit(ds.data).estimate().table()
    assert "model effect (rule - model), ITT" in tab.index
    tab2 = CampaignEstimator(ds.design).fit(ds.data).estimate().table()
    assert tab.loc["model effect (rule - model), ITT", "estimate"] == pytest.approx(
        -tab2.loc["model effect (model - rule), ITT", "estimate"]
    )


def test_timing_check():
    ds = campaign_2x2(holdout_share=0.5, random_state=23)
    f = ds.data.frame.copy()
    f["assigned_at"] = pd.Timestamp("2026-01-10") + pd.to_timedelta(np.arange(len(f)) % 2, unit="D")
    f["contacted_at"] = pd.Timestamp("2026-01-15")
    f["window_end"] = pd.Timestamp("2026-02-10") + pd.to_timedelta(np.arange(len(f)) % 2, unit="D")
    f.loc[f.index[:5], "contacted_at"] = pd.Timestamp("2026-01-01")
    f.loc[f.index[:5], "contacted"] = 1
    data = cf.CausalData(f, treatment="contacted", outcome="converted", covariates=list(ds.data.covariates))
    design = FactorialCampaign(
        selection="selection_arm",
        assigned="group",
        contacted="contacted",
        reference_arm="rule",
        assigned_at="assigned_at",
        contacted_at="contacted_at",
        window_end="window_end",
    )
    res = CampaignEstimator(design).fit(data).estimate()
    chk = res.diagnostics["timing"]
    assert chk.status == "warn" and chk.value["before_assignment"] == 5


def test_contaminated_test_without_covariates_or_score():
    ds = campaign_2x2(n_base=20_000, volume=3_000, contamination=0.2, random_state=0)
    design = FactorialCampaign("selection_arm", "group", "contacted", reference_arm="rule")
    data = cf.CausalData(ds.data.frame, treatment="contacted", outcome="converted")
    res = CampaignEstimator(design).fit(data).estimate()
    assert res.diagnostics["who_contaminated[rule]"].status == "not_run"


def test_errors():
    ds = campaign_2x2(holdout_share=0.5, random_state=24)
    with pytest.raises(ValueError, match="estimands"):
        CampaignEstimator(ds.design, estimands=("cace",)).fit(ds.data)
    with pytest.raises(ValueError, match="adjust"):
        CampaignEstimator(ds.design, adjust="ipw").fit(ds.data)
    f = ds.data.frame
    missing = cf.CausalData(f.drop(columns="group"), treatment="contacted", outcome="converted")
    with pytest.raises(KeyError):
        CampaignEstimator(ds.design).fit(missing)
    bad = cf.CausalData(
        f.assign(group=f["group"].replace("holdout", "hold")), treatment="contacted", outcome="converted"
    )
    with pytest.raises(ValueError, match="hold"):
        CampaignEstimator(ds.design).fit(bad)
    no_holdout = f[~((f["selection_arm"] == "rule") & (f["group"] == "holdout"))]
    with pytest.raises(ValueError, match="no holdout"):
        CampaignEstimator(ds.design).fit(
            cf.CausalData(no_holdout, treatment="contacted", outcome="converted")
        ).estimate()
    with pytest.raises(TypeError):
        CampaignEstimator(ds.design).fit(ds.data).estimate(cf.ATE("contacted", "converted", (1, 0)))


# --------------------------------------------------------------------------- the world
def test_world_truth_is_internally_consistent():
    ds = campaign_2x2(holdout_share=0.3, contamination=0.1, non_delivery=0.2, random_state=25)
    full, pa = ds.full, ds.truth.per_arm
    for arm in ("rule", "model"):
        g = full[full["selection_arm"] == arm]
        assert pa.loc[arm, "itt_contact"] == pytest.approx(
            1 - pa.loc[arm, "contamination"] - pa.loc[arm, "non_delivery"]
        )
        assert pa.loc[arm, "complier_share"] == pytest.approx(pa.loc[arm, "itt_contact"])  # no defiers
        # with exclusion and monotonicity, ITT = complier share x CACE
        assert pa.loc[arm, "itt"] == pytest.approx(pa.loc[arm, "complier_share"] * pa.loc[arm, "cace"], rel=1e-10)
        assert pa.loc[arm, "wald_limit"] == pytest.approx(pa.loc[arm, "cace"], rel=1e-10)
        # observed contact follows assignment and type
        assert (g.loc[g["compliance"] == "never_taker", "contacted"] == 0).all()
        assert (g.loc[g["compliance"] == "always_taker", "contacted"] == 1).all()
    assert len(ds) == len(ds.data.frame) == 40_000
    assert {"compliance", "uplift", "baseline"} <= set(full.columns)
    assert not {"compliance", "uplift", "baseline"} & set(ds.data.frame.columns)


def test_world_defiers_cancel_compliers_in_the_first_stage():
    ds = campaign_2x2(holdout_share=0.5, contamination=0.1, defiers=0.1, random_state=26)
    pa = ds.truth.per_arm
    # the first stage counts compliers minus defiers; with defiers the ratio is not the compliers'
    # effect in general (here defiers are drawn at random, so their effects happen to match)
    assert (pa["itt_contact"] < pa["complier_share"] - 0.08).all()
    assert (ds.full["compliance"] == "defier").mean() == pytest.approx(0.1, abs=0.01)


def test_world_rejects_bad_options():
    with pytest.raises(ValueError):
        campaign_2x2(arms="mixed")
    with pytest.raises(ValueError):
        campaign_2x2(model="oracle")
    with pytest.raises(ValueError):
        campaign_2x2(outcome="count")
    with pytest.raises(ValueError):
        campaign_2x2(n_base=10_000, volume=20_000)


# --------------------------------------------------------------------------- coverage (slow)
@pytest.mark.slow
def test_itt_and_model_effect_intervals_cover_the_truth():
    reps = 300
    hits = {"rule": 0, "model": 0, "inter": 0, "cace": 0}
    for r in range(reps):
        ds = campaign_2x2(n_base=40_000, volume=4000, holdout_share=0.2, contamination=0.1, random_state=60_000 + r)
        tab = CampaignEstimator(ds.design).fit(ds.data).estimate().table()
        for arm in ("rule", "model"):
            row = tab.loc[f"campaign effect ({arm}), ITT"]
            hits[arm] += row["ci_low"] <= ds.truth.per_arm.loc[arm, "itt"] <= row["ci_high"]
        row = tab.loc["model effect (model - rule), ITT"]
        hits["inter"] += row["ci_low"] <= ds.truth.interaction["itt"] <= row["ci_high"]
        row = tab.loc["campaign effect (model), CACE"]
        hits["cace"] += row["ci_low"] <= ds.truth.per_arm.loc["model", "cace"] <= row["ci_high"]
    for k, v in hits.items():
        assert 0.92 <= v / reps <= 0.985, (k, v / reps)


def test_joint_fit_equals_separate_fits_per_arm_without_clusters():
    """The stacked regression reproduces each arm's own difference in means and HC2 error exactly, and the
    model effect's error is the two arms' errors combined (independent arms)."""
    from causal_finder.estimation.iv import ols, tsls

    ds, res, tab = run(seed=27, contamination=0.1)
    f = ds.data.frame
    for arm in ("rule", "model"):
        g = f[f["selection_arm"] == arm]
        z = (g["group"] == "campaign").to_numpy(float)
        y = g["converted"].to_numpy(float)
        fit = ols(y, np.column_stack([np.ones(len(y)), z]), "HC2")
        row = tab.loc[f"campaign effect ({arm}), ITT"]
        assert row["estimate"] == pytest.approx(fit["beta"][1], rel=1e-10)
        assert row["se"] == pytest.approx(np.sqrt(fit["cov"][1, 1]), rel=1e-10)
        # Neyman variance: HC2 in a two-group regression is s1^2/n1 + s0^2/n0
        neyman = np.sqrt(y[z == 1].var(ddof=1) / (z == 1).sum() + y[z == 0].var(ddof=1) / (z == 0).sum())
        assert row["se"] == pytest.approx(neyman, rel=1e-10)
        iv = tsls(y, g["contacted"].to_numpy(float), z, np.ones((len(y), 1)))
        assert tab.loc[f"campaign effect ({arm}), CACE", "estimate"] == pytest.approx(iv["beta"][0], rel=1e-10)
        assert tab.loc[f"campaign effect ({arm}), CACE", "se"] == pytest.approx(np.sqrt(iv["cov"][0, 0]), rel=2e-4)
    se = np.hypot(tab.loc["campaign effect (rule), ITT", "se"], tab.loc["campaign effect (model), ITT", "se"])
    assert tab.loc["model effect (model - rule), ITT", "se"] == pytest.approx(se, rel=1e-10)


def test_clusters_spanning_arms_enter_the_model_effect_error():
    """A customer in the rule arm in one wave and the model arm in another: a shared customer effect makes
    the arms' estimates correlated, which the joint fit carries into the model effect's error."""
    rng = np.random.default_rng(28)
    n_cust = 4000
    person = rng.standard_normal(n_cust)
    rows = []
    for wave, arm_of in enumerate([("rule", "model"), ("model", "rule")]):
        first = rng.random(n_cust) < 0.5
        arm = np.where(first, arm_of[0], arm_of[1])
        z = rng.random(n_cust) < 0.5
        lift = np.where(arm == "model", 0.5, 0.3) * z
        y = 3 * person * z + lift + rng.standard_normal(n_cust)  # customer-level response to contact
        rows.append(pd.DataFrame({"cust": np.arange(n_cust), "wave": wave, "arm": arm, "z": z, "y": y}))
    df = pd.concat(rows, ignore_index=True)
    df["group"] = np.where(df["z"], "campaign", "holdout")
    df["contacted"] = df["z"].astype(int)
    data = cf.CausalData(df[["arm", "group", "contacted", "y", "cust"]], treatment="contacted", outcome="y")
    design = FactorialCampaign(selection="arm", assigned="group", contacted="contacted", reference_arm="rule")
    plain = CampaignEstimator(design, cov_type="HC1").fit(data).estimate().table()
    clus = CampaignEstimator(design, cov_type="HC1", cluster="cust").fit(data).estimate().table()
    q = "model effect (model - rule), ITT"
    se_rule, se_model = clus.loc["campaign effect (rule), ITT", "se"], clus.loc["campaign effect (model), ITT", "se"]
    # same customers in both arms: the joint covariance is not the independent combination
    assert clus.loc[q, "se"] < 0.96 * np.hypot(se_rule, se_model)  # positively correlated arms
    assert clus.loc[q, "estimate"] == pytest.approx(plain.loc[q, "estimate"])
