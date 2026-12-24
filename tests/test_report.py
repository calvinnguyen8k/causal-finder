"""experiments.report(): a campaign readout that follows the intervals, repeats every warning and escapes HTML."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.experiments import (
    ABTest,
    CampaignEstimator,
    CampaignPlan,
    CampaignReport,
    FactorialCampaign,
    Metric,
    Ratio,
    report,
)
from causal_finder.simulate.worlds import ab_test, campaign_2x2


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def fit(seed=1, estimator=None, **kw):
    kw.setdefault("holdout_share", 0.5)
    ds = campaign_2x2(random_state=seed, **kw)
    return ds, CampaignEstimator(ds.design, **(estimator or {})).fit(ds.data).estimate()


def bullets(rep: CampaignReport) -> list[str]:
    return next(b[1] for b in rep.sections["answer"].blocks if b[0] == "list")


def test_sections_and_structure():
    _, res = fit(contamination={"rule": 0.05, "model": 0.1}, n_base=60_000, volume=6_000)
    rep = report(res, title="Wave 3")
    assert list(rep.sections) == ["design", "answer", "sensitivity", "checks", "assumptions", "descriptive", "ranking"]
    md = rep.to_markdown()
    assert md.startswith("# Wave 3\n")
    for s in rep.sections.values():
        assert f"## {s.title}" in md
    assert str(rep) == md
    # every diagnostic appears with its message, and every assumption
    for c in res.diagnostics:
        assert c.name in md and c.message.replace("|", "\\|") in md
    for a in res.assumptions:
        assert a.name in md
    # the per-arm design table matches the result's counts
    assert res.arms.loc["rule", "n"] == res.arms.loc["rule", "n_holdout"] + res.arms.loc["rule", "n_campaign"]
    assert f"{int(res.arms.loc['model', 'n_campaign']):,}" in rep.sections["design"].to_markdown()


def test_warnings_come_first():
    _, res = fit(contamination={"rule": 0.1, "model": 0.2}, contamination_by="baseline")
    table = next(b for b in report(res).sections["checks"].blocks if b[0] == "table")
    statuses = [r[0] for r in table[2]]
    assert "warn" in statuses
    first_pass = statuses.index("pass")
    assert all(s in ("warn", "fail") for s in statuses[:first_pass])
    assert all(s not in ("warn", "fail") for s in statuses[first_pass:])
    lead = report(res).sections["checks"].blocks[0][1]
    assert re.match(r"\d+ of \d+ checks need attention", lead)


def _direction_consistent(sentence: str, lo: float, hi: float) -> None:
    excludes = lo > 0 or hi < 0
    says_zero = "cannot tell" in sentence
    assert excludes != says_zero, sentence
    assert "not significant" not in sentence and "significant" not in sentence


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sentences_follow_the_interval(seed):
    # a "sure things" model has no model effect: its interval usually contains zero
    worlds = ({"model": "sure_things", "rule": "random"}, {}, {"uplift_scale": 0.0, "sleeping_dogs": False})
    said_zero = 0
    for kw in worlds:
        _, res = fit(seed=seed, **kw)
        tab = res.table()
        rep = report(res)
        lines = bullets(rep)
        for arm in ("rule", "model"):
            row = tab.loc[f"campaign effect ({arm}), ITT"]
            line = next(x for x in lines if x.startswith(f"{arm}:"))
            first = re.split(r"\.\s(?=[A-Z])", line)[0]  # the ITT sentence
            _direction_consistent(first, row["ci_low"], row["ci_high"])
            said_zero += "cannot tell" in first
        row = tab.loc["model effect (model - rule), ITT"]
        line = next(x for x in lines if x.startswith("Model effect (model - rule), ITT"))
        _direction_consistent(line, row["ci_low"], row["ci_high"])
    assert said_zero  # the no-effect world exercises the "cannot tell" wording


def test_better_sets_which_direction_is_good():
    ds, res = fit(seed=4, n_base=100_000, volume=10_000)  # responders model: a clear positive model effect
    row = res.table().loc["model effect (model - rule), ITT"]
    assert row["ci_low"] > 0 and ds.truth.interaction["itt"] > 0
    up = next(x for x in bullets(report(res, better="higher")) if x.startswith("Model effect (model - rule), ITT"))
    down = next(x for x in bullets(report(res, better="lower")) if x.startswith("Model effect (model - rule), ITT"))
    assert "favours the model arm" in up and "favours the rule arm" in down
    camp = next(x for x in bullets(report(res, better="lower")) if x.startswith("model:"))
    assert "raised" in camp and "wrong direction" in camp
    assert "wrong direction" not in next(x for x in bullets(report(res)) if x.startswith("model:"))


def test_descriptive_rows_never_appear_as_effects():
    _, res = fit(seed=14, model="sure_things", rule="random")
    rep = report(res)
    answer = rep.sections["answer"].to_markdown()
    assert "selection difference" not in answer and "campaign groups" not in answer
    desc = rep.sections["descriptive"].to_markdown()
    assert "selection difference (model - rule), holdouts" in desc and "campaign groups (model - rule)" in desc
    assert "not effects of the campaign" in desc


def test_numbers_match_the_result():
    _, res = fit(seed=5)
    tab = res.table()
    md = report(res).to_markdown()
    r = tab.loc["campaign effect (rule), ITT"]
    assert f"{100 * r['estimate']:+.1f}" in md or f"{100 * r['estimate']:+.2f}" in md
    mde = res.mde().loc["model effect (model - rule), ITT", "mde"]
    sens = report(res).sections["sensitivity"].to_markdown()
    assert f"{100 * mde:.1f}" in sens or f"{100 * mde:.2f}" in sens


def test_plan_compares_planned_and_achieved_standard_errors():
    ds, res = fit(seed=6, n_base=60_000, volume=6_000)
    arms = res.arms
    plan = CampaignPlan(
        arms={a: int(arms.loc[a, "n"]) for a in arms.index},
        holdout_share=0.5,
        outcome="binary",
        baseline={a: float(arms.loc[a, "holdout_mean"]) for a in arms.index},
        effect={"rule": 0.01, "model": 0.03},
        reference_arm="rule",
    )
    sens = report(res, plan=plan).sections["sensitivity"]
    table = [b for b in sens.blocks if b[0] == "table"][-1]
    assert table[1] == ["quantity", "planned SE", "achieved SE", "achieved / planned"]
    ratios = {r[0]: float(r[3]) for r in table[2]}
    assert set(ratios) == {
        "campaign effect (rule), ITT",
        "campaign effect (model), ITT",
        "model effect (model - rule), ITT",
    }
    # the plan used the achieved sizes and holdout rates, so the standard errors agree closely
    assert all(0.85 < v < 1.15 for v in ratios.values()), ratios
    assert "planned SE" not in report(res).sections["sensitivity"].to_markdown()


def test_variance_reduction_is_reported():
    _, res = fit(seed=7, pre_period=0.6, estimator={"adjust": "lin"})
    assert "variance_reduction[rule]" in report(res).sections["sensitivity"].to_markdown()


def test_uplift_section():
    up = pd.DataFrame(
        {"n": [4000], "qini": [0.012], "auuc": [0.03], "auuc_random": [0.02], "in_sample": [False]},
        index=pd.Index(["campaign"], name="arm"),
    )
    _, res = fit(seed=8)
    md = report(res, uplift=up).sections["ranking"].to_markdown()
    assert "| campaign | 4,000 | 0.0120 |" in md
    assert "optimistic" not in md
    assert "optimistic" in report(res, uplift=up.assign(in_sample=True)).sections["ranking"].to_markdown()
    assert "not evaluated" in report(res).sections["ranking"].to_markdown()


def test_one_arm_ab_test_and_continuous_outcome():
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.integers(0, 2, n)
    x = rng.normal(size=n)
    y = 10 + 2 * x + 0.5 * z + rng.normal(size=n)
    frame = pd.DataFrame({"arm": "only", "group": np.where(z == 1, "campaign", "holdout"), "x": x, "spend": y})
    design = FactorialCampaign(selection="arm", assigned="group", holdout="holdout", campaign="campaign")
    data = cf.CausalData(frame, treatment="group", outcome="spend", covariates=["x"])
    res = CampaignEstimator(design, estimands=("itt",), adjust="lin").fit(data).estimate()
    rep = report(res)
    md = rep.to_markdown()
    assert "points" not in md  # not a yes/no outcome
    assert "Model effect" not in md
    line = bullets(rep)[0]
    assert line.startswith("only: the campaign, as executed, raised spend by between")
    assert "None in this result." in rep.sections["descriptive"].to_markdown()


def test_html_is_escaped_and_standalone():
    _, res = fit(seed=9)
    table = res.table().rename(index=lambda q: q.replace("rule", "<b>rule</b>"))
    evil = type(res)(**{**res.__dict__, "estimate": table, "query": cf.CampaignEffects(outcome="<script>x</script>")})
    page = report(evil, title='A & B <img src=x onerror="alert(1)">').to_html()
    assert page.startswith("<!DOCTYPE html>")
    assert "<script>" not in page and "<img" not in page and "<b>rule" not in page
    assert "&lt;script&gt;" in page and "A &amp; B &lt;img" in page
    assert "http" not in page  # no external resources


def test_errors():
    _, res = fit(seed=10)
    with pytest.raises(TypeError, match="CampaignResult"):
        report(res.table())
    with pytest.raises(ValueError, match="higher"):
        report(res, better="up")
    with pytest.raises(TypeError, match="uplift_report"):
        report(res, uplift={"qini": 1})


def test_answer_leads_with_the_rollout_when_holdouts_were_contacted():
    _, res = fit(contamination={"rule": 0.05, "model": 0.15}, holdout_share=0.2, volume=20_000)
    rep = report(res)
    answer, verdicts = rep.sections["answer"], res.verdict()
    lead = bullets(rep)
    assert [b.startswith("Rollout, ") for b in lead[:4]] == [True, True, True, False]
    assert "against contacting nobody" in answer.blocks[0][1]
    table = answer.blocks[1]
    assert [r[0] for r in table[2]] == list(verdicts.index)
    for row, (_, v) in zip(table[2], verdicts.iterrows(), strict=True):
        assert row[1].startswith(v["verdict"]) and row[2] == "rollout" and row[3] == v["reason"]
    # a clean test, or one without the rollout effect, reads the same as before apart from the verdicts
    for contamination, estimator in ((0.0, {}), (0.1, {"estimands": ("itt", "cace")})):
        _, res = fit(contamination=contamination, n_base=60_000, volume=6_000, estimator=estimator)
        assert not any(b.startswith("Rollout, ") for b in bullets(report(res)))


def test_verdict_words_follow_the_direction_that_is_good():
    _, res = fit(contamination=0.0, volume=20_000)
    cell = {better: report(res, better=better).sections["answer"].blocks[1][2][1][1] for better in ("higher", "lower")}
    assert cell == {"higher": "adds (good for this outcome)", "lower": "adds (bad for this outcome)"}


# --------------------------------------------------------------------------- A/B tests
def ab_result(**kw):
    ds = ab_test(
        n=60_000,
        shares={"control": 0.5, "a": 0.25, "b": 0.25},
        lifts={"a": {"converted": 0.2}, "b": {"complained": 1.0}},
        random_state=0,
    )
    test = ABTest(
        "variant",
        "control",
        [Metric("converted")],
        secondary=[Ratio("fees", "transactions")],
        guardrails=[Metric("complained", better="lower", margin=0.005)],
        planned_shares=ds.planned_shares,
        **kw,
    )
    return test.fit(ds.data).estimate()


def test_ab_report_starts_with_the_verdict():
    res = ab_result(segments=["region"])
    rep = report(res)
    assert list(rep.sections) == ["answer", "design", "sensitivity", "segments", "checks", "assumptions"]
    table = rep.sections["answer"].blocks[0]
    assert table[1][:2] == ["variant", "verdict"]
    assert [row[:2] for row in table[2]] == [["a", "go"], ["b", "no go"]]
    md = rep.to_markdown()
    for c in res.diagnostics:
        assert c.name in md and c.message.replace("|", "\\|") in md
    row = res.row("converted", "a")
    sentence = bullets(rep)[0]
    assert sentence.startswith("a, converted: improved.")
    assert f"{100 * row['ci_adjusted_low']:+.1f} to" in sentence and "% in the control group" in sentence
    # what the test could have found: 80% power at 5% / 2 comparisons
    from scipy.stats import norm

    mde = (norm.ppf(1 - 0.05 / 4) + norm.ppf(0.8)) * row["se"]
    assert f"{100 * mde:.2f} points" in rep.sections["sensitivity"].to_markdown()


def test_ab_report_without_guardrails_or_segments():
    ds = ab_test(n=5_000, n_branches=100, random_state=0)
    res = ABTest("variant", "control", [Metric("fees")], cluster="branch", level=0.9).fit(ds.data).estimate()
    rep = report(res, title="Test <1>")
    assert "segments" not in rep.sections and "Guardrails" not in rep.to_markdown()
    assert "90% interval" in rep.to_markdown() and "| clusters |" in rep.sections["design"].to_markdown()
    assert "points" not in bullets(rep)[0]  # fees are not a rate
    assert "Test &lt;1&gt;" in rep.to_html()
    for kw in ({"better": "lower"}, {"alpha": 0.1}, {"uplift": pd.DataFrame()}):
        with pytest.raises(ValueError, match="title and target_power only"):
            report(res, **kw)


def test_ab_report_says_what_the_test_could_have_found():
    """Not known without any spread, and more than 2.8 standard errors with few branches or uneven groups."""
    ds = ab_test(n=5_000, random_state=0)
    f = ds.data.frame.assign(nothing=0)
    res = ABTest("variant", "control", [Metric("nothing")]).fit(cf.CausalData(f)).estimate()
    assert "not known" in report(res).sections["sensitivity"].to_markdown()

    rng = np.random.default_rng(0)
    group = np.repeat(["c", "v"], [900, 100])
    y = np.where(group == "c", rng.normal(0, 2, 1_000), rng.normal(0, 1, 1_000))  # small spread in the small group
    few = np.repeat(np.arange(8), 125)
    for frame, cluster in (
        (pd.DataFrame({"g": group, "y": y}), None),
        (pd.DataFrame({"g": np.where(few % 2, "v", "c"), "y": rng.normal(size=8)[few] + y, "b": few}), "b"),
    ):
        test = ABTest("g", "c", [Metric("y")], cluster=cluster)
        res = test.fit(cf.CausalData(frame)).estimate()
        reach = float(report(res).sections["sensitivity"].blocks[1][2][0][3])
        row = res.row("y", "v")
        assert reach > 1.1 * (1.96 + 0.84) * row["se"]
        assert reach > (row["ci_high"] - row["ci_low"]) / 2
