# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""One readout per test: a finished result as Markdown or HTML (docs/design.md, Section 10.11).

The report formats what a :class:`CampaignResult`, an :class:`ABResult` or a
:class:`MonitorResult` already holds. It adds no
estimate and no test, repeats every warning, and never calls a descriptive row
an effect. Its wording follows the interval only.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.result import Status
from .ab import ABResult
from .campaign import CampaignResult
from .monitor import MonitorResult
from .power import CampaignPlan
from .power import power as _power

SECTION_TITLES = {
    "decision": "Decision",
    "design": "Design",
    "answer": "Answer",
    "sensitivity": "Sensitivity",
    "checks": "Checks",
    "assumptions": "Assumptions",
    "descriptive": "Descriptive rows (not causal)",
    "ranking": "Model ranking",
    "segments": "Segments (exploratory)",
}


@dataclass(frozen=True)
class ReportSection:
    """One section of a report: a title and blocks.

    A block is ``("p", text)``, ``("list", [items])`` or
    ``("table", [column names], [rows])``. Text is plain (no markup); the
    renderers escape it.
    """

    key: str
    title: str
    blocks: tuple = ()

    def to_markdown(self) -> str:
        out = [f"## {self.title}", ""]
        for b in self.blocks:
            if b[0] == "p":
                out += [b[1], ""]
            elif b[0] == "list":
                out += [f"- {item}" for item in b[1]] + [""]
            elif b[0] == "table":
                cols, rows = b[1], b[2]
                out.append("| " + " | ".join(_md_cell(c) for c in cols) + " |")
                out.append("|" + "---|" * len(cols))
                out += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows]
                out.append("")
        return "\n".join(out)

    def to_html(self) -> str:
        e = html.escape
        out = [f"<h2>{e(self.title)}</h2>"]
        for b in self.blocks:
            if b[0] == "p":
                out.append(f"<p>{e(b[1])}</p>")
            elif b[0] == "list":
                out.append("<ul>" + "".join(f"<li>{e(str(i))}</li>" for i in b[1]) + "</ul>")
            elif b[0] == "table":
                head = "".join(f"<th>{e(str(c))}</th>" for c in b[1])
                body = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in b[2])
                out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
        return "\n".join(out)


@dataclass(frozen=True)
class CampaignReport:
    """A test's readout. ``sections`` by key: design, answer, sensitivity, checks, assumptions,
    descriptive, ranking; for an A/B test: answer, design, sensitivity, segments, checks, assumptions;
    for a running test: decision, then those of an A/B test without sensitivity.
    ``to_markdown()`` and ``to_html()`` render all of them."""

    title: str
    sections: dict[str, ReportSection] = field(default_factory=dict)

    def to_markdown(self) -> str:
        return "\n".join([f"# {self.title}", ""] + [s.to_markdown() for s in self.sections.values()])

    def to_html(self) -> str:
        """A standalone HTML page (no scripts, no external resources); every value is escaped."""
        body = "\n".join(s.to_html() for s in self.sections.values())
        style = (
            "body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;line-height:1.5}"
            "table{border-collapse:collapse;margin:0.5rem 0}td,th{border:1px solid #ccc;padding:0.2rem 0.5rem;"
            "text-align:left}th{background:#f4f4f4}"
        )
        t = html.escape(self.title)
        return (
            f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{t}</title>'
            f"<style>{style}</style></head><body>\n<h1>{t}</h1>\n{body}\n</body></html>\n"
        )

    def __str__(self) -> str:
        return self.to_markdown()

    def _repr_markdown_(self) -> str:
        return self.to_markdown()


def _md_cell(x: Any) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


class _Fmt:
    """Numbers for people: points and percentages for a yes/no outcome, three significant digits otherwise."""

    def __init__(self, binary: bool):
        self.binary = binary
        self.unit = " points" if binary else ""

    @staticmethod
    def num(x: float, signed: bool = False, digits: int = 3) -> str:
        if x is None or not np.isfinite(x):
            return "n/a"
        if x == 0:
            return "0"
        dec = max(0, digits - 1 - math.floor(math.log10(abs(x))))
        r = round(abs(x), dec)
        if r > 0:  # rounding can carry into the next power of ten (0.996 -> 1.00)
            dec = max(0, digits - 1 - math.floor(math.log10(r)))
        return f"{x:+,.{dec}f}" if signed else f"{x:,.{dec}f}"

    def _scaled(self, x: float, signed: bool) -> str:
        # rates are at most 1: anything that small is a rounding error
        return self.num(round(100 * x, 9) if self.binary else x, signed, 2 if self.binary else 3)

    def effect(self, x: float, signed: bool = True) -> str:
        return self._scaled(x, signed) + self.unit

    def level(self, x: float) -> str:
        """A group's mean: "10.4%" for a rate."""
        return self.num(100 * x) + "%" if self.binary and np.isfinite(x) else self.num(x)

    def span(self, lo: float, hi: float, signed: bool = True) -> str:
        """``lo`` to ``hi`` with the unit once: "+0.81 to +5.2 points"."""
        return f"{self._scaled(lo, signed)} to {self._scaled(hi, signed)}{self.unit}"

    def between_signed(self, lo: float, hi: float) -> str:
        """With signs: "between -0.81 and +5.2 points"."""
        return f"between {self._scaled(lo, True)} and {self._scaled(hi, True)}{self.unit}"

    def between(self, a: float, b: float) -> str:
        """Magnitudes, smaller first: "between 0.81 and 5.2 points"."""
        a, b = sorted((abs(a), abs(b)))
        return f"between {self._scaled(a, False)} and {self._scaled(b, False)}{self.unit}"

    @staticmethod
    def pct(x: float, signed: bool = False) -> str:
        if x is None or not np.isfinite(x):
            return "n/a"
        return f"{100 * x:+.1f}%" if signed else f"{100 * x:.1f}%"


def _reading(est: float, lo: float, hi: float, outcome: str, better: str, fmt: _Fmt) -> str:
    """What the interval says, in words: a direction only when the interval excludes zero."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"has no interval for {outcome} (see the checks)"
    if lo > 0 or hi < 0:
        up = lo > 0
        wrong = up != (better == "higher")
        return f"{'raised' if up else 'lowered'} {outcome} by {fmt.between(lo, hi)} (estimate {fmt.effect(est)})" + (
            ", the wrong direction for this outcome" if wrong else ""
        )
    return (
        f"changed {outcome} by {fmt.span(lo, hi)} (estimate {fmt.effect(est)}); "
        "the test cannot tell the effect from zero"
    )


def report(
    result: CampaignResult | ABResult | MonitorResult,
    plan: CampaignPlan | None = None,
    better: str = "higher",
    uplift: pd.DataFrame | None = None,
    title: str | None = None,
    target_power: float = 0.8,
    alpha: float = 0.05,
) -> CampaignReport:
    """One readout of a campaign or an A/B test, finished or running.

    ``result``: from ``CampaignEstimator(...).fit(data).estimate()``,
    ``ABTest(...).fit(data).estimate()`` or ``ABTest(...).monitor(...)``. An A/B test's readout starts with
    :meth:`ABResult.verdict` and takes ``title`` and ``target_power`` only:
    its metrics already say which direction is good and which level is used.
    A running test's readout starts with :meth:`MonitorResult.decision` and takes ``title`` only.
    ``plan``: the :class:`CampaignPlan` the test was designed with; the
    report then compares the planned standard errors with the achieved ones.
    ``better``: ``"higher"`` (conversion) or ``"lower"`` (churn), which sets
    which direction is good. ``uplift``: the output of
    :func:`causal_finder.evaluate.uplift_report` on held-out customers (for
    example the random arm), shown as the model-ranking section.
    ``target_power`` and ``alpha`` set the minimum detectable effects.

    Sentences follow the 95% interval only: a direction is stated when the
    interval excludes zero; otherwise the report says the test cannot tell
    the effect from zero. The verdicts are those of
    :meth:`CampaignResult.verdict`. If holdouts were contacted and the rollout
    effect was estimated, the answer starts with it.
    """
    if isinstance(result, MonitorResult):
        if plan is not None or uplift is not None or better != "higher" or alpha != 0.05 or target_power != 0.8:
            raise ValueError("a running test's report takes title only")
        return _monitor_report(result, title or f"Running A/B test on {result.as_of.date()}")
    if isinstance(result, ABResult):
        if plan is not None or uplift is not None or better != "higher" or alpha != 0.05:
            raise ValueError("an A/B test's report takes title and target_power only; set better= on the metric")
        return _ab_report(result, title or "A/B test readout", target_power)
    if not isinstance(result, CampaignResult):
        raise TypeError("report() takes a CampaignResult, ABResult or MonitorResult, from CampaignEstimator or ABTest")
    if better not in ("higher", "lower"):
        raise ValueError('better is "higher" or "lower"')
    if uplift is not None and not isinstance(uplift, pd.DataFrame):
        raise TypeError("uplift is the DataFrame returned by cf.evaluate.uplift_report")
    table = result.table()
    binary = any(str(q).startswith("relative lift") for q in table.index)
    fmt = _Fmt(binary)
    outcome = str(getattr(result.query, "outcome", None) or "the outcome")
    outcome_words = f"the {outcome} rate" if binary else outcome
    title = title or f"Campaign readout: {outcome}"
    sections = {
        "design": _design(result, fmt),
        "answer": _answer(result, table, fmt, outcome, outcome_words, better),
        "sensitivity": _sensitivity(result, table, plan, fmt, target_power, alpha),
        "checks": _checks(result),
        "assumptions": _assumptions(result),
        "descriptive": _descriptive(table, fmt),
        "ranking": _ranking(uplift, better),
    }
    return CampaignReport(title, sections)


# ---------------------------------------------------------------------------------------------- sections
def _design(result: CampaignResult, fmt: _Fmt) -> ReportSection:
    arms = result.arms
    if arms is None:
        return ReportSection("design", SECTION_TITLES["design"], (("p", "This result does not record its arms."),))
    cols = ["arm", "customers", "holdout", "campaign", "holdout share (planned)"]
    has_contact = arms["contamination"].notna().any()
    has_f = arms["first_stage_F"].notna().any()
    if has_contact:
        cols += ["holdouts contacted", "campaign not contacted"]
    if has_f:
        cols += ["first-stage F"]
    rows = []
    for arm, r in arms.iterrows():
        planned = r["planned_holdout_share"]
        share = fmt.pct(r["holdout_share"]) + (f" ({fmt.pct(planned)})" if pd.notna(planned) else "")
        row = [arm, f"{int(r['n']):,}", f"{int(r['n_holdout']):,}", f"{int(r['n_campaign']):,}", share]
        if has_contact:
            row += [fmt.pct(r["contamination"]), fmt.pct(r["non_delivery"])]
        if has_f:
            row += [fmt.num(r["first_stage_F"])]
        rows.append(row)
    blocks = [("table", cols, rows)]
    ref = arms.index[0]
    if len(arms) > 1:
        blocks.append(("p", f"Reference arm: {ref}. Model effects compare each other arm with it."))
    return ReportSection("design", SECTION_TITLES["design"], tuple(blocks))


def _row(table: pd.DataFrame, name: str) -> pd.Series | None:
    return table.loc[name] if name in table.index else None


def _answer(result, table, fmt: _Fmt, outcome: str, words: str, better: str) -> ReportSection:
    arms = list(result.arms.index) if result.arms is not None else []
    verdicts = result.verdict(better) if arms else None
    leaked = bool(arms) and result.rollout is not None and (result.arms["contamination"] > 0).any()

    blocks: list = _rollout_answer(verdicts, words, fmt) if leaked else []
    for arm in arms:
        itt = _row(table, f"campaign effect ({arm}), ITT")
        if itt is None:
            continue
        s = f"{arm}: the campaign, as executed, " + _reading(
            *itt[["estimate", "ci_low", "ci_high"]], words, better, fmt
        )
        s += "."
        lift = _row(table, f"relative lift ({arm}), ITT")
        if lift is not None:
            limits = f"{fmt.pct(lift['ci_low'], True)} to {fmt.pct(lift['ci_high'], True)}"
            limits = limits if np.isfinite(lift["ci_low"]) else "without an interval"
            s += f" Relative lift {fmt.pct(lift['estimate'], True)} ({limits})."
        tot = _row(table, f"incremental total ({arm}), ITT")
        if tot is not None and result.arms is not None:
            n_c = int(result.arms.loc[arm, "n_campaign"])
            what = f"in the number {outcome}" if fmt.binary else f"in total {outcome}"
            s += (
                f" Over the {n_c:,} customers in the campaign group, that is a change of about "
                f"{fmt.num(tot['estimate'], True, 2)} {what} ({fmt.num(tot['ci_low'], True, 2)} to "
                f"{fmt.num(tot['ci_high'], True, 2)})."
            )
        cace = _row(table, f"campaign effect ({arm}), CACE")
        if cace is not None:
            s += (
                " Among compliers (customers whose contact followed their assignment), contact itself "
                + _reading(*cace[["estimate", "ci_low", "ci_high"]], words, better, fmt)
                + "."
            )
        blocks.append(s)
    ref = arms[0] if arms else None
    for arm in arms[1:]:
        for est in ("ITT", "CACE"):
            me = _row(table, f"model effect ({arm} - {ref}), {est}")
            if me is None:
                continue
            lo, hi = me["ci_low"], me["ci_high"]
            head = f"Model effect ({arm} - {ref}), {est}: "
            if lo > 0 or hi < 0:
                side = "larger" if lo > 0 else "smaller"
                # a larger effect is good when higher is better, and when lower is better a more negative one is
                favours = arm if (lo > 0) == (better == "higher") else ref
                body = (
                    f"the campaign effect is {side} in the {arm} arm than in the {ref} arm, by "
                    f"{fmt.between(lo, hi)} (estimate {fmt.effect(me['estimate'])}); for this outcome that "
                    f"favours the {favours} arm's targeting."
                )
            elif not (np.isfinite(lo) and np.isfinite(hi)):
                body = f"the estimate is {fmt.effect(me['estimate'])}, without an interval (see the checks)."
            else:
                body = (
                    f"the model effect is {fmt.between_signed(lo, hi)} (estimate {fmt.effect(me['estimate'])}); "
                    "the test cannot tell it from zero."
                )
            if est == "CACE":
                body += f" Note: {me['note']}."
            blocks.append(head + body)
    if not blocks:
        blocks = ["No campaign effect rows in this result."]
    intro = (
        f"Effects on {words} with 95% intervals; {'lower' if better == 'lower' else 'higher'} is better. "
        "ITT is the effect of assignment (the campaign as executed); CACE is the effect of contact on compliers."
    )
    if leaked:
        intro += (
            " Some holdouts were contacted, so the ITT understates what the campaign adds. To decide on a rollout, "
            "read the rollout effect: the campaign as delivered, against contacting nobody."
        )
    head = []
    if verdicts is not None:
        rows = [[q, _verdict_words(v), v["basis"], v["reason"]] for q, v in verdicts.iterrows()]
        head = [("table", ["question", "verdict", "read from", "why"], rows)]
    full = table.loc[table["causal"].astype(bool)]
    rows = [
        [q, r["estimand"], _val(fmt, q, r["estimate"]), _val(fmt, q, r["ci_low"]), _val(fmt, q, r["ci_high"])]
        for q, r in full.iterrows()
    ]
    return ReportSection(
        "answer",
        SECTION_TITLES["answer"],
        (
            ("p", intro),
            *head,
            ("list", blocks),
            ("table", ["quantity", "estimand", "estimate", "95% low", "95% high"], rows),
        ),
    )


def _verdict_words(v: pd.Series) -> str:
    if v["favourable"] is None:
        return v["verdict"]
    return f"{v['verdict']} ({'good' if v['favourable'] else 'bad'} for this outcome)"


def _rollout_answer(verdicts: pd.DataFrame, words: str, fmt: _Fmt) -> list[str]:
    """What rolling the campaign out adds, and the model against the rule; the interval spans the stated ranges."""
    out = []
    for q, v in verdicts.iterrows():
        s = f"Rollout, {q}: estimate {fmt.effect(v['estimate'])} on {words}"
        if np.isfinite([v["ci_low"], v["ci_high"]]).all():
            s += (
                f", {fmt.between_signed(v['ci_low'], v['ci_high'])} over the stated range of how strongly the "
                "contacted holdouts responded"
            )
        out.append(s + ".")
    return out


def _val(fmt: _Fmt, quantity: str, x: float, signed: bool = True) -> str:
    q = str(quantity)
    if q.startswith("relative lift"):
        return fmt.pct(x, signed)
    if q.startswith("incremental total"):
        return fmt.num(x, signed, 2)
    return fmt.effect(x, signed)


def _sensitivity(result, table, plan, fmt: _Fmt, target_power: float, alpha: float) -> ReportSection:
    mde = result.mde(power=target_power, alpha=alpha)
    keep = [q for q in mde.index if not str(q).startswith(("relative lift", "incremental total"))]
    rows = [
        [q, mde.loc[q, "estimand"], _val(fmt, q, mde.loc[q, "se"], False), _val(fmt, q, mde.loc[q, "mde"], False)]
        for q in keep
    ]
    blocks: list = [
        (
            "p",
            f"The smallest effect this test could detect with {target_power:.0%} power at a {alpha:g} "
            "two-sided level, from its own standard errors. An effect smaller than this could have been missed.",
        ),
        ("table", ["quantity", "estimand", "standard error", "minimum detectable effect"], rows),
    ]
    if plan is not None:
        planned = _power(plan, alpha=alpha, target_power=target_power).table()
        prow = []
        for q in planned.index:
            if q in table.index:
                se_p, se_a = float(planned.loc[q, "se"]), float(table.loc[q, "se"])
                prow.append([q, _val(fmt, q, se_p, False), _val(fmt, q, se_a, False), f"{se_a / se_p:.2f}"])
        if prow:
            blocks += [
                ("p", "Planned against achieved standard errors (a ratio above 1 means less precise than planned)."),
                ("table", ["quantity", "planned SE", "achieved SE", "achieved / planned"], prow),
            ]
    vr = [c for c in result.diagnostics if c.name.startswith("variance_reduction[")]
    if vr:
        blocks.append(("list", [f"{c.name}: {c.message}" for c in vr]))
    return ReportSection("sensitivity", SECTION_TITLES["sensitivity"], tuple(blocks))


_ORDER = {Status.FAIL: 0, Status.WARN: 1, Status.NOT_RUN: 2, Status.PASS: 3}


def _checks(result) -> ReportSection:
    checks = sorted(result.diagnostics, key=lambda c: _ORDER.get(c.status, 4))
    n_warn = sum(c.status in (Status.WARN, Status.FAIL) for c in checks)
    lead = (
        f"{n_warn} of {len(checks)} checks need attention (listed first)."
        if n_warn
        else f"All {len(checks)} checks passed or were not run."
    )
    rows = [[c.status.value, c.name, c.message] for c in checks]
    return ReportSection(
        "checks", SECTION_TITLES["checks"], (("p", lead), ("table", ["status", "check", "message"], rows))
    )


def _assumptions(result) -> ReportSection:
    rows = [[a.name, "yes" if a.testable else "no", a.status, a.note] for a in result.assumptions]
    return ReportSection(
        "assumptions",
        SECTION_TITLES["assumptions"],
        (
            ("p", "What the answer rests on. Untestable assumptions cannot be checked from these data."),
            ("table", ["assumption", "testable", "status", "note"], rows),
        ),
    )


def _descriptive(table, fmt: _Fmt) -> ReportSection:
    d = table.loc[~table["causal"].astype(bool)]
    if d.empty:
        return ReportSection("descriptive", SECTION_TITLES["descriptive"], (("p", "None in this result."),))
    rows = [
        [q, r["estimand"], fmt.effect(r["estimate"]), fmt.span(r["ci_low"], r["ci_high"]), r["note"]]
        for q, r in d.iterrows()
    ]
    return ReportSection(
        "descriptive",
        SECTION_TITLES["descriptive"],
        (
            (
                "p",
                "These rows describe who was picked or compare groups that differ in more than the campaign. "
                "They are not effects of the campaign or of the model.",
            ),
            ("table", ["quantity", "kind", "difference", "95% interval", "why it is not causal"], rows),
        ),
    )


def _ranking(uplift: pd.DataFrame | None, better: str) -> ReportSection:
    if uplift is None:
        return ReportSection(
            "ranking",
            SECTION_TITLES["ranking"],
            (
                (
                    "p",
                    "The model's uplift ranking was not evaluated. Pass uplift=cf.evaluate.uplift_report(...) "
                    "computed on held-out customers, ideally the randomly selected arm.",
                ),
            ),
        )
    cols = ["arm", *[str(c) for c in uplift.columns]]
    rows = [[str(i), *[_cellnum(v) for v in r]] for i, r in uplift.iterrows()]
    blocks: list = [
        (
            "p",
            "Qini and AUUC of the model's scores on the customers given (from cf.evaluate.uplift_report). "
            "A Qini above 0 means the ranking beats random targeting.",
        ),
        ("table", cols, rows),
    ]
    if "in_sample" in uplift.columns and uplift["in_sample"].astype(bool).any():
        blocks.append(("p", "Warning: evaluated on rows the model was fitted on, so these numbers are optimistic."))
    if better == "lower":
        blocks.append(("p", "For an outcome where lower is better, compute it with higher_is_better=False."))
    return ReportSection("ranking", SECTION_TITLES["ranking"], tuple(blocks))


def _cellnum(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return _Fmt.num(float(v), digits=3)
    return str(v)


# ---------------------------------------------------------------------------------------------- A/B tests
def _ab_report(result: ABResult, title: str, target_power: float) -> CampaignReport:
    def fmt(metric: str) -> _Fmt:
        return _Fmt(metric in result.rates)

    level = f"{100 * result.level:g}%"
    sections = [
        _ab_answer(result, fmt, level),
        _ab_design(result),
        # its formula is for a single look
        _ab_sensitivity(result, fmt, target_power) if result.decided is None else None,
        _ab_segments(result, fmt, level),
        _checks(result),
        _assumptions(result),
    ]
    return CampaignReport(title, {s.key: s for s in sections if s is not None})


def _monitor_report(watch: MonitorResult, title: str) -> CampaignReport:
    decision = watch.decision()
    # the look to which a decision belongs, not when it is only "continue"
    rows = [
        [v, r["decision"], r["verdict"] or "none yet", r["reason"], r["look"].date() if r["decision"] == "stop" else ""]
        for v, r in decision.iterrows()
    ]
    end = "no planned end" if watch.last_look is None else f"the last is {watch.last_look.date()}"
    counts = [
        f"The first possible look is {watch.first_look.date()}, {end}.",
        f"{watch.not_final:,} customers have entered but their outcome is not final yet. They are not used so far.",
    ]
    if watch.not_used:
        counts.append(f"{watch.not_used:,} customers entered after the planned end. They are not used.")
    if len(watch.not_possible):
        counts.append(f"{len(watch.not_possible):,} looks had too little data for an analysis.")
    blocks: list = [("table", ["variant", "decision", "verdict", "why", "since"], rows), ("list", counts)]
    early = [
        str(v)
        for v, r in decision.iterrows()
        if r["verdict"] in ("go", "no go") and (watch.last_look is None or r["look"] < watch.last_look)
    ]
    if early:
        blocks.append(("p", f"Stopped early: {', '.join(early)}. {_OVERSTATED}"))
    first = ReportSection("decision", SECTION_TITLES["decision"], tuple(blocks))
    rest = {} if watch.result is None else _ab_report(watch.result, title, 0.8).sections
    return CampaignReport(title, {"decision": first, **rest})


_OVERSTATED = (
    "A test stops early when chance helps, so its estimate is on average too large. The interval allows for that. For "
    "a business case, use the end of the interval that is closer to zero (or zero, if the interval includes it by "
    "now), or the estimate once the outcomes of everyone who has entered are final."
)


def _ab_answer(result: ABResult, fmt, level: str) -> ReportSection:
    verdicts = result.verdict()
    looked = result.decided is not None
    blocks: list = [("table", ["variant", "verdict", "why"], [[v, *r] for v, r in verdicts.iterrows()])]
    t = result.table()
    sentences = []
    for (m, v), r in t[t["role"] == "primary"].iterrows():
        f, lo, hi = fmt(m), r["ci_adjusted_low"], r["ci_adjusted_high"]
        s = f"{v}, {m}: {r['finding']}. {f.effect(r['estimate'])}"
        if np.isfinite([lo, hi]).all():
            s += f", interval {f.span(lo, hi)}"
        s += f" ({f.level(r['control_value'])} in the control group)"
        sentences.append(s + (f"; {r['note']}." if r["note"] else "."))
    blocks += [
        ("p", f"Primary metrics, with intervals that hold together at {level}{', at every look' if looked else ''}:"),
        ("list", sentences),
    ]
    if result.guardrails is not None:
        rows = [
            [
                m,
                v,
                r["finding"],
                *(fmt(m).effect(r[c], c != "margin") for c in ("margin", "distance", "ci_low", "ci_high")),
            ]
            for (m, v), r in result.guardrails.iterrows()
        ]
        one_sided = f"{50 * (1 - result.guardrails['level'].iloc[0]):.3g}%"
        words = (
            "Guardrails: the distance to the largest harm you would accept; positive is safe. A guardrail holds when "
            f"the whole interval is positive (one-sided {one_sided})."
        )
        blocks += [("p", words), ("table", ["metric", "variant", "finding", "margin", "distance", "low", "high"], rows)]
    rows = [
        [
            m,
            v,
            r["role"],
            fmt(m).level(r["control_value"]),
            fmt(m).level(r["variant_value"]),
            fmt(m).effect(r["estimate"]),
            fmt(m).span(r["ci_low"], r["ci_high"]),
            fmt(m).pct(r["lift"], True),
            r["finding"],
        ]
        for (m, v), r in t.iterrows()
    ]
    cols = [
        "metric",
        "variant",
        "role",
        "control",
        "variant value",
        "difference",
        f"{level} interval",
        "lift",
        "finding",
    ]
    blocks += [
        (
            "p",
            "All metrics. The intervals and findings allow for the looks and for the number of primary effects tested. "
            "A finding stays once it is made, so a later interval can include zero."
            if looked
            else "All metrics. The intervals are per row; the findings allow for the number of effects tested.",
        ),
        ("table", cols, rows),
    ]
    return ReportSection("answer", SECTION_TITLES["answer"], tuple(blocks))


def _ab_design(result: ABResult) -> ReportSection:
    g = result.groups
    names = {"rows": "customers", "clusters": "clusters", "share": "share", "planned_share": "planned share"}
    if "clusters" in g:
        names["rows"] = "rows"
    keep = [c for c in ("rows", "clusters", "share", "planned_share") if c in g]
    rows = [[v, *(_Fmt.pct(r[c]) if "share" in c else f"{int(r[c]):,}" for c in keep)] for v, r in g.iterrows()]
    table = ("table", ["group", *(names[c] for c in keep)], rows)
    return ReportSection("design", SECTION_TITLES["design"], (table, ("p", f"Control group: {g.index[0]}.")))


def _ab_sensitivity(result: ABResult, fmt, target_power: float) -> ReportSection:
    t = result.table()
    t = t[t["role"] == "primary"]
    alpha = (1 - result.level) / len(t)
    rows = []
    for (m, v), r in result.tests.loc[t.index].iterrows():
        # a finding has to pass Welch's and Student's t test
        reach = max(
            float(stats.t.isf(alpha / 2, r[dof]) + stats.t.ppf(target_power, r[dof])) * r[se]
            for se, dof in (("se", "dof"), ("se_equal", "dof_equal"))
        )
        known = r["se"] > 0  # not if every customer has the same value, or a covariate explains the metric exactly
        rows.append([m, v, *(fmt(m).effect(x, False) if known else "not known" for x in (r["se"], reach))])
    words = (
        f"The smallest effect on a primary metric this test could detect with {target_power:.0%} power, from its own "
        "standard errors and allowing for the number of primary effects tested (Bonferroni). An effect smaller than "
        "this could have been missed."
    )
    cols = ["metric", "variant", "standard error", "minimum detectable effect"]
    return ReportSection("sensitivity", SECTION_TITLES["sensitivity"], (("p", words), ("table", cols, rows)))


def _ab_segments(result: ABResult, fmt, level: str) -> ReportSection | None:
    if result.segments is None:
        return None
    rows = [
        [c, x, m, v, fmt(m).effect(r["estimate"]), fmt(m).span(r["ci_low"], r["ci_high"]), r["finding"]]
        for (c, x, m, v), r in result.segments.iterrows()
    ]
    words = "For exploration: ideas for the next test, not a reason to pick a variant for one segment now. "
    cols = ["segment", "value", "metric", "variant", "difference", f"{level} interval", "finding"]
    if result.decided is None:
        words += "The checks say whether the effect differs between segments."
    else:  # a running test
        words += "Whether the effect differs between segments is not tested while the test is looked at repeatedly."
        rows, cols = [r[:-1] for r in rows], cols[:-1]
    return ReportSection("segments", SECTION_TITLES["segments"], (("p", words), ("table", cols, rows)))
