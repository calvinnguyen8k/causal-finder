# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Look at a running A/B test every day without more false findings (docs/design.md, Section 10.14).

A look uses only customers whose outcome is final. At each look
:class:`~causal_finder.experiments.ABTest` analyses them, and its p-value is
compared with that day's level (:mod:`._spending`). The levels come from spending the promised
error rate bit by bit until the planned end or, in a test without one, from limits that hold for
any number of looks. They depend on the dates and on how much spread was collected, never on which
group is ahead.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.data import CausalData
from ..core.result import Assumption, Check, Diagnostics
from ._spending import careful, even, levels, open_levels

if TYPE_CHECKING:
    from .ab import ABResult, ABTest

#: The check of the shares over time compares at most this many periods.
MAX_PERIODS = 10


@dataclass(frozen=True)
class MonitorResult:
    """What the looks at a running test have shown so far.

    ``table`` has one row per look, metric and variant: the ``role`` of the metric,
    the ``customers`` with a final outcome in the variant and the control, the ``estimate`` with an
    interval that allows for the looks, the ``p_value``, the levels it is
    compared with (``level_improved`` and ``level_worse``), and the ``finding``
    so far, as in :class:`ABResult`. A finding stays once it is made. Only primary metrics
    and guardrails have findings. ``too_small``: whether a primary metric's
    effect has been shown to be below its ``smallest_effect``.

    ``guardrails``: per look, guardrail and variant, the ``distance`` to the margin
    (positive is safe) with its interval, p-value and levels.

    ``decisions``: per look and variant, the ``decision`` (``"stop"`` or
    ``"continue"``), the ``verdict`` and the ``reason``, from the findings so far.

    ``result``: the :class:`ABResult` of the latest look with an analysis, with
    intervals and findings that allow for the looks, and the decision as its verdict; None before the first.

    ``not_possible``: looks without an analysis, with the reason.
    ``first_look``, ``last_look``: the first and last planned look. A test without an end has no last look (None).
    ``not_final``: customers who entered by ``as_of``, but whose outcome is not final yet.
    ``not_used``: customers who entered after the planned end.
    """

    table: pd.DataFrame
    guardrails: pd.DataFrame | None
    decisions: pd.DataFrame
    result: ABResult | None
    not_possible: pd.Series
    as_of: pd.Timestamp
    first_look: pd.Timestamp
    last_look: pd.Timestamp | None
    not_final: int
    not_used: int

    def path(self) -> pd.DataFrame:
        return self.table

    def decision(self) -> pd.DataFrame:
        """Per variant: stop or continue, why, and since which look.

        The first look that says stop decides. What comes after it, while the
        last customers become final, is shown in ``decisions`` but changes
        nothing, with one exception: a problem with the groups found later
        (``"do not use"``) also spoils what was found before. The verdicts are those of :meth:`ABResult.verdict`, and
        ``"too small"``. Without a clear answer at the last look it is ``"cannot say"``;
        a test without an end continues.
        """
        return _decision(self.decisions)


@dataclass
class _Look:
    """What one look needs to know, before the levels are known."""

    day: int
    effects: dict[tuple[str, Any], dict]
    distances: dict[tuple[str, Any], dict]
    broken: dict[Any, list[str]]
    cautions: dict[Any, list[str]]


def monitor(
    test: ABTest,
    data: CausalData,
    entered: Hashable,
    outcome_days: int,
    start: Any,
    end: Any,
    as_of: Any,
    looks: Iterable[Any] | None = None,
) -> MonitorResult:
    """See :meth:`ABTest.monitor`."""
    if not isinstance(data, CausalData):
        raise TypeError("monitor takes a CausalData; wrap a DataFrame with cf.CausalData(df, ...)")
    _check_test(test)
    if isinstance(outcome_days, bool) or not isinstance(outcome_days, int | np.integer) or outcome_days < 0:
        raise ValueError("outcome_days is a whole number of days, 0 or more")
    start, as_of = _day(start, "start"), _day(as_of, "as_of")
    end = None if end is None else _day(end, "end")
    if end is not None and end < start:
        raise ValueError("end is before start")
    wait = pd.Timedelta(days=int(outcome_days))
    first, last = start + wait, None if end is None else end + wait
    planned = _look_days(looks, first, last, as_of)
    length = None if last is None else (last - first).days + 1
    entry = _entry_days(data, entered, start)
    usable, final = entry <= (entry.max() if end is None else end), entry + wait
    cluster = _cluster(test, data, entry[usable])

    days = planned[planned <= as_of]
    seen: dict[pd.Timestamp, _Look] = {}
    reasons, latest = {}, None
    for k, day in enumerate(days, start=1):
        rows = usable & (final <= day)
        part = data.subset(rows)
        # the group checks share their level over the looks; without an end, 1/2 + 1/6 + 1/12 + ... = 1
        n_looks = k * (k + 1) if last is None else len(planned)
        fit, why = _fit(test, part, cluster, n_looks, latest=day == days[-1])
        if fit is None:
            reasons[day] = why
            continue
        checks = _group_checks(fit, entry[rows])
        seen[day] = _summary(fit, (day - first).days + 1, checks)
        latest = part, checks, n_looks

    table, guardrails = _tables(test, seen, length)
    decisions = _decisions(test, days, seen, reasons, table, first, last, as_of)
    return MonitorResult(
        table=table,
        guardrails=guardrails,
        decisions=decisions,
        result=None if latest is None else _result(test, *latest, length, seen, table, guardrails, decisions),
        not_possible=pd.Series(reasons, dtype=object, name="reason").rename_axis("look"),
        as_of=as_of,
        first_look=first,
        last_look=last,
        not_final=int((usable & (entry <= as_of) & (final > as_of)).sum()),
        not_used=int((~usable).sum()),
    )


# ---------------------------------------------------------------------- input
def _check_test(test: ABTest) -> None:
    """What a plan needs so that a past look stays the same tomorrow."""
    if test.planned_shares is None:
        raise ValueError("give planned_shares to ABTest: the groups and their shares are fixed before the test")
    if test.control not in test.planned_shares or len(test.planned_shares) < 2:
        raise ValueError(f"planned_shares needs the control {test.control!r} and at least one variant")
    declared = [m.name for m in test.primary if m.smallest_effect is not None]
    if declared and len(declared) < len(test.primary):
        raise ValueError(
            "give every primary metric a smallest_effect, or none: a variant is too small only if all its effects are"
        )
    if test.adjust == "cupac":
        seeds = [test.random_state]
        if test.adjust_learner is not None:
            seeds += [v for k, v in test.adjust_learner.get_params().items() if k.split("__")[-1] == "random_state"]
        if not all(isinstance(seed, int | np.integer) for seed in seeds):
            raise ValueError(
                'adjust="cupac" needs a whole number as random_state, in ABTest and in adjust_learner, so that past '
                "looks stay the same"
            )


def _day(value: Any, name: str) -> pd.Timestamp:
    if isinstance(value, int | float | np.number):
        raise ValueError(f"{name} is a date, such as '2027-01-04', not {value!r}")
    day = _dates(value, name)
    if pd.isna(day):
        raise ValueError(f"{name} is missing")
    return day.tz_localize(None).normalize()


def _dates(values: Any, name: str) -> Any:
    """Dates or texts as timestamps. Text such as 04/01/2027 could be April or January, so it is refused."""
    try:
        return pd.to_datetime(values, format="ISO8601")
    except ValueError as error:
        raise ValueError(f"{name}: write dates as 2027-01-31 (year-month-day), or use a date column") from error


def _look_days(
    looks: Iterable[Any] | None, first: pd.Timestamp, last: pd.Timestamp | None, as_of: pd.Timestamp
) -> pd.DatetimeIndex:
    """The planned looks; the last day is always one of them. Without an end, every day until ``as_of``."""
    if looks is None:
        return pd.date_range(first, as_of if last is None else last)
    days = pd.DatetimeIndex(sorted({_day(d, "a look") for d in looks} | ({last} - {None})))
    if len(days) and days[0] < first or last is not None and days[-1] > last:
        until = "" if last is None else f", to {last.date()}, the planned end"
        raise ValueError(f"looks are days from {first.date()}, when the first outcomes are final{until}")
    return days


def _entry_days(data: CausalData, entered: Hashable, start: pd.Timestamp) -> pd.Series:
    if entered not in data.columns:
        raise KeyError(f"{entered!r} is not a column of the data")
    col = data[entered]
    if pd.api.types.is_numeric_dtype(col):
        raise ValueError(f"{entered!r} holds numbers, not dates")
    days = _dates(col, repr(entered))
    if days.isna().any():
        raise ValueError(f"{int(days.isna().sum())} rows have no date in {entered!r}")
    if days.dt.tz is not None:
        days = days.dt.tz_localize(None)
    days = days.dt.normalize()
    if (days < start).any():
        raise ValueError(f"{int((days < start).sum())} customers entered before the start of the test, {start.date()}")
    return days


def _cluster(test: ABTest, data: CausalData, entry: pd.Series) -> Hashable | None:
    """The column that was randomised, if not the row, as ``ABTest`` chooses it. All of a cluster enters on one day."""
    name = test.cluster
    if name is None and data.unit is not None and data[data.unit].duplicated().any():
        name = data.unit
    if name is not None and (entry.groupby(data[name].loc[entry.index]).nunique() > 1).any():
        raise ValueError(
            f"some {name!r} clusters entered over several days. Looks are then related in a way that the levels do not "
            "allow for: use the day on which the cluster was randomised for all of its rows"
        )
    return name


# ---------------------------------------------------------------------- one look
def _new(test: ABTest, n_looks: int, **changes: Any) -> ABTest:
    """The same test, with group checks that allow for being repeated at every look."""
    return type(test)(**{**test.get_params(deep=False), "srm_alpha": test.srm_alpha / n_looks, **changes})


def _fit(
    test: ABTest, part: CausalData, cluster: Hashable | None, n_looks: int, latest: bool
) -> tuple[ABTest | None, str]:
    """The analysis of the customers who are final at a look, or why there is none."""
    from .ab import TooFewError  # ab.py imports this module

    group = part[test.group]
    if cluster is not None:
        group = group[~part[cluster].duplicated()]
    size = group.value_counts().reindex(list(test.planned_shares), fill_value=0)
    if size.min() < 2:
        what = "customers" if cluster is None else f"{cluster!r} clusters"
        return None, f"group {size.idxmin()!r} has fewer than 2 {what} with a final outcome"
    fit = _new(test, n_looks, segments=())
    try:
        fit._fit(part, None)
    except ValueError as error:
        if latest and not isinstance(error, TooFewError):
            raise
        return None, str(error)
    return fit, ""


def _summary(fit: ABTest, day: int, checks: list[Check]) -> _Look:
    from .ab import Ratio, cautions, problems  # ab.py imports this module

    effects, distances, broken, caution = {}, {}, {}, {}
    deciding = [m for m, role in fit.metrics_ if role in ("primary", "guardrail")]
    errors = [(m.name, fit._relative_error_check(m, fit._positions(m))) for m in deciding]
    ratios = [m for m in deciding if isinstance(m, Ratio)]
    few = None if fit.cluster_ is None else fit._cluster_check()
    for v, variant in enumerate(fit.groups_[1:], start=1):
        rows = np.isin(fit.code_, (0, v))
        n = int(rows.sum())
        broken[variant] = problems([*checks, fit._balance_check(v)])
        caution[variant] = cautions(errors, [(m.name, fit._denominator_check(m, v)) for m in ratios], few)
        for m, role in fit.metrics_:
            a, va, b, vb = fit._compare(fit._positions(m), v)
            tests = fit._tests(va, vb, v)
            # what the estimate is a sum over: customers, or for a ratio its denominator, such as transactions
            size = fit.Y_[rows, fit.columns_.index(m.denominator)].sum() if isinstance(m, Ratio) else n
            effects[m.name, variant] = _tested(b - a, tests, size) | {"customers": n}
            if role == "guardrail":
                g = fit._guardrail(m, v)
                distances[m.name, variant] = _tested(g["distance"], g["tests"], size) | g
            elif m.smallest_effect is not None:  # how far below it: as a guardrail against an improvement of that size
                other = "lower" if m.better == "higher" else "higher"
                g = fit._guardrail(
                    dataclasses.replace(m, better=other, margin=m.smallest_effect, smallest_effect=None), v
                )
                distances[m.name, variant] = _tested(g["distance"], g["tests"], size) | g
    return _Look(day, effects, distances, broken, caution)


def _tested(estimate: float, tests: list[tuple[float, float]], size: float) -> dict[str, Any]:
    """An estimate with its p-value, the largest over ``tests`` (pairs of a standard error and degrees of freedom).

    ``spread`` is the variance of ``size * estimate``, which grows by independent
    steps from look to look: ``size`` turns a mean or a ratio back into a sum.
    The error is not known (NaN) if nobody differs, such as without any conversion.
    """
    se = tests[0][0] if tests[0][0] > 0 else np.nan
    p = float(np.max([2 * stats.t.sf(abs(estimate) / x, dof) for x, dof in tests])) if se > 0 else np.nan
    return {"estimate": estimate, "se": se, "p_value": p, "tests": tests, "spread": (size * se) ** 2}


def _group_checks(fit: ABTest, entry: pd.Series) -> list[Check]:
    """Whether the group sizes match the plan, and whether each group's share stayed the same during the test.

    If the shares changed and outcomes drift, the groups differ for that reason
    alone. Both use exact p-values, because early looks have few customers and
    chi-square tests then raise false alarms.
    """
    code, day = fit.code_, entry.to_numpy()
    if fit.cluster_ is not None:
        one = np.unique(fit.cluster_, return_index=True)[1]
        code, day = code[one], day[one]
    size, n = np.bincount(code), len(code)
    planned = np.array([fit.planned_shares[g] for g in fit.groups_])
    ranges = [f"{g}: {k / n:.2%} (planned {s:.2%})" for g, k, s in zip(fit.groups_, size, planned, strict=True)]
    sizes = _exact_check(
        "group_sizes",
        fit.srm_alpha,
        _two_sided(size, stats.binom(n, planned)),
        ", ".join(ranges),
        "a mismatch suggests an assignment or data problem",
    )
    before = np.searchsorted(np.sort(day), day) / n  # share that entered earlier; the same for a whole day
    period = np.unique((before * MAX_PERIODS).astype(int), return_inverse=True)[1]
    if period.max() == 0:
        return [sizes, Check("split_over_time", "not_run", None, message="everyone so far entered in one period")]
    counts = np.zeros((len(size), period.max() + 1), dtype=int)
    np.add.at(counts, (code, period), 1)
    shares = counts / counts.sum(axis=0)
    ranges = [f"{g}: {x.min():.1%} to {x.max():.1%}" for g, x in zip(fit.groups_, shares, strict=True)]
    split = _exact_check(
        "split_over_time",
        fit.srm_alpha,
        _two_sided(counts, stats.hypergeom(n, size[:, None], counts.sum(axis=0))),
        "shares per period, " + ", ".join(ranges),
        "if outcomes also changed over time, the groups differ for that reason alone",
    )
    return [sizes, split]


def _two_sided(counts: np.ndarray, chance: Any) -> np.ndarray:
    return 2 * np.minimum(chance.cdf(counts), chance.sf(counts - 1))


def _exact_check(name: str, alpha: float, p_values: np.ndarray, message: str, if_bad: str) -> Check:
    """Bonferroni over periods and groups; with two groups, the second says the same as the first."""
    comparisons = p_values.size if len(p_values) > 2 else p_values.size // 2
    p = min(1.0, float(p_values.min()) * comparisons)
    bad = p < alpha
    return Check(
        name,
        "warn" if bad else "pass",
        {"p_value": p},
        threshold=alpha,
        message=f"{message}; exact p = {p:.2g}" + (f"; {if_bad}" if bad else ""),
    )


# ---------------------------------------------------------------------- all looks
def _levels(days: list[int], spreads: list[float], spend: Any, alpha: float, length: int | None) -> np.ndarray:
    """Two-sided levels, to compare with p-values. A look without a known error uses up nothing.

    ``length``: the days from the first to the last look, or None without an end; ``spend`` then has no meaning.
    """
    days, spreads = np.array(days), np.array(spreads)
    known = spreads > 0
    out = np.zeros(len(spreads))
    if known.any():
        days, spreads = days[known], np.maximum.accumulate(spreads[known])
        one_sided = (
            open_levels(days, spreads, alpha) if length is None else levels(days / length, spreads, spend, alpha)
        )
        out[known] = 2 * one_sided
    return out


def _half(e: dict, level: float) -> float:
    """How far an interval reaches to one side, if a finding on that side needs this two-sided ``level``."""
    return float(np.max([stats.t.isf(level / 2, dof) * se for se, dof in e["tests"]])) if e["se"] > 0 else np.nan


def _shown(distances: list[dict], level: np.ndarray) -> list[bool]:
    """Whether each look shows that the effect is on the safe side of the margin."""
    return [bool(e["estimate"] > 0 and e["known"] and e["p_value"] <= a) for e, a in zip(distances, level, strict=True)]


def _tables(
    test: ABTest, seen: dict[pd.Timestamp, _Look], length: int | None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Effects and guardrails per look, with levels and findings."""
    roles = test._metric_roles()
    variants = [v for v in test.planned_shares if v != test.control]
    alpha = (1 - test.level) / 2

    def limits(own: list[dict], spend: Any, share: int = 1) -> np.ndarray:
        return _levels([look.day for look in seen.values()], [e["spread"] for e in own], spend, alpha / share, length)

    n_primary = sum(role == "primary" for _, role in roles)
    rows, rails = [], []
    for (m, role), v in ((mr, v) for mr in roles for v in variants):
        key, good = (m.name, v), 1 if m.better == "higher" else -1
        findings: list[str] = [""] * len(seen)
        if role == "guardrail":
            own = [look.distances[key] for look in seen.values()]
            up, down = (limits(own, spend, len(variants)) for spend in (careful, even))
            holds = _shown(own, up)
            breached = [e["estimate"] < 0 and e["varies"] and e["p_value"] <= a for e, a in zip(own, down, strict=True)]
            findings = _so_far(holds, breached, "holds", "breached")
            for look, e, a, b, finding in zip(seen, own, up, down, findings, strict=True):
                rails.append(
                    {
                        "look": look,
                        "metric": m.name,
                        "variant": v,
                        "margin": e["margin"],
                        "distance": e["distance"],
                        "ci_low": e["distance"] - _half(e, a),
                        "ci_high": e["distance"] + _half(e, b),
                        "p_value": e["p_value"],
                        "level_holds": a,
                        "level_breached": b,
                        "finding": finding,
                    }
                )
        own = [look.effects[key] for look in seen.values()]
        small = [False] * len(seen)
        if role == "primary":
            up, down = (limits(own, spend, n_primary * len(variants)) for spend in (careful, even))
            better = [good * e["estimate"] > 0 and e["p_value"] <= a for e, a in zip(own, up, strict=True)]
            worse = [good * e["estimate"] < 0 and e["p_value"] <= a for e, a in zip(own, down, strict=True)]
            findings = _so_far(better, worse, "improved", "got worse")
            if m.smallest_effect is not None:
                under = [look.distances[key] for look in seen.values()]
                small = _shown(under, limits(under, careful, len(variants)))
        else:  # intervals only
            up = down = limits(own, careful)
        for look, e, a, b, finding, below in zip(
            seen, own, up, down, findings, np.logical_or.accumulate(small), strict=True
        ):
            low, high = (_half(e, x) for x in ((a, b) if good > 0 else (b, a)))
            rows.append(
                {
                    "look": look,
                    "metric": m.name,
                    "variant": v,
                    "role": role,
                    "customers": e["customers"],
                    "estimate": e["estimate"],
                    "se": e["se"],
                    "ci_low": e["estimate"] - low,
                    "ci_high": e["estimate"] + high,
                    "p_value": e["p_value"],
                    "level_improved": a,
                    "level_worse": b,
                    "finding": finding,
                    "too_small": bool(below),
                }
            )
    return _by_look(rows, _COLUMNS), _by_look(rails, _RAIL_COLUMNS) if any(r == "guardrail" for _, r in roles) else None


_COLUMNS = ["role", "customers", "estimate", "se", "ci_low", "ci_high", "p_value", "level_improved", "level_worse"]
_COLUMNS += ["finding", "too_small"]
_RAIL_COLUMNS = ["margin", "distance", "ci_low", "ci_high", "p_value", "level_holds", "level_breached", "finding"]


def _by_look(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    index = ["look", "metric", "variant"]
    table = pd.DataFrame(rows, columns=[*index, *columns]).set_index(index)
    return table.sort_index(level="look", sort_remaining=False, kind="stable")


def _so_far(good: list[bool], bad: list[bool], if_good: str, if_bad: str) -> list[str]:
    """The finding at each look: it stays once it is made, and only a bad one replaces a good one."""
    was_good, was_bad = np.logical_or.accumulate(good), np.logical_or.accumulate(bad)
    return [if_bad if b else if_good if g else "unclear" for g, b in zip(was_good, was_bad, strict=True)]


def _decisions(
    test: ABTest,
    days: pd.DatetimeIndex,
    seen: dict[pd.Timestamp, _Look],
    reasons: dict[pd.Timestamp, str],
    table: pd.DataFrame,
    first: pd.Timestamp,
    last: pd.Timestamp | None,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Stop or continue, per look and variant (docs/design.md, 10.14.4)."""
    from .ab import decide  # ab.py imports this module

    variants = [v for v in test.planned_shares if v != test.control]
    before = {v: ("cannot say", []) for v in variants}
    rows = []
    for day in days:
        for v in variants:
            if day in seen:
                own = table.loc[day].xs(v, level="variant")
                primary, guard = (own.loc[own["role"] == r, "finding"].to_dict() for r in ("primary", "guardrail"))
                verdict, why = decide(primary, guard, seen[day].broken[v])
                if verdict in ("go", "no go"):
                    why += seen[day].cautions[v]
                if own.loc[own["role"] == "primary", "too_small"].all():
                    if verdict == "go":
                        why.append("but the effect is below the smallest_effect worth having")
                    elif verdict == "cannot say":
                        verdict, why = "too small", [f"{m} improves by less than its smallest_effect" for m in primary]
                before[v] = verdict, why
            else:
                verdict, why = before[v][0], [*before[v][1], f"no analysis on this day: {reasons[day]}"]
            stop = verdict != "cannot say" or day == last
            rows.append((day, v, "stop" if stop else "continue", verdict if stop else "", "; ".join(why)))
    if not rows:
        why = f"no outcome is final before {first.date()}" if as_of < first else "no planned look yet"
        rows = [(as_of, v, "continue", "", why) for v in variants]
    columns = ["look", "variant", "decision", "verdict", "reason"]
    return pd.DataFrame(rows, columns=columns).set_index(["look", "variant"])


def _decision(decisions: pd.DataFrame) -> pd.DataFrame:
    """See :meth:`MonitorResult.decision`."""
    rows = {}
    for variant, own in decisions.groupby(level="variant", sort=False):
        stops = own[own["decision"] == "stop"]
        broken = stops[stops["verdict"] == "do not use"]
        row = broken.iloc[0] if len(broken) else stops.iloc[0] if len(stops) else own.iloc[-1]
        rows[variant] = {**row, "look": row.name[0]}
    columns = ["decision", "verdict", "reason", "look"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("variant")


def _result(
    test: ABTest,
    part: CausalData,
    checks: list[Check],
    n_looks: int,
    length: int | None,
    seen: dict[pd.Timestamp, _Look],
    table: pd.DataFrame,
    guardrails: pd.DataFrame | None,
    decisions: pd.DataFrame,
) -> ABResult:
    """The latest analysis as an ABResult, with the intervals and findings of the looks."""
    fit = _new(test, n_looks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the checks that are kept warn below
        res = fit.fit(part).estimate()
    day = next(reversed(seen))
    ours, new = table.loc[day].reindex(res.estimate.index), res.estimate.copy()
    for side in ("low", "high"):
        wider = (ours[f"ci_{side}"] - new["estimate"]) / (new[f"ci_{side}"] - new["estimate"])
        new[f"lift_ci_{side}"] = new["lift"] + wider * (new[f"lift_ci_{side}"] - new["lift"])
        new[f"ci_{side}"] = ours[f"ci_{side}"]
        new[f"ci_adjusted_{side}"] = ours[f"ci_{side}"].where(new["role"] == "primary")
    new["finding"], new["p_adjusted"], new["note"] = ours["finding"], np.nan, ""
    rails = res.guardrails
    if rails is not None:
        same = guardrails.loc[day].reindex(rails.index)
        rails = rails.assign(**{c: same[c] for c in ("ci_low", "ci_high", "finding")})
    segments = res.segments
    if segments is not None:
        segments = segments.assign(p_adjusted=np.nan, finding="")
        days, alpha = [look.day for look in seen.values()], (1 - test.level) / 2
        level = {
            key: _levels(days, [look.effects[key]["spread"] for look in seen.values()], careful, alpha, length)[-1]
            for key in seen[day].effects
        }
        parts, halves = {(str(c), value): one for c, value, one in fit.parts_}, []
        for c, value, metric, variant in segments.index:
            one, v = parts[c, value], fit.groups_.index(variant)
            m = next(m for m, _ in one.metrics_ if m.name == metric)
            _, va, _, vb = one._compare(one._positions(m), v)
            halves.append(_half({"tests": one._tests(va, vb, v), "se": va + vb}, level[metric, variant]))
        halves = np.array(halves)
        ratio = 2 * halves / (segments["ci_high"] - segments["ci_low"])
        for side, sign in (("low", -1), ("high", 1)):
            segments[f"lift_ci_{side}"] = segments["lift"] + ratio * (segments[f"lift_ci_{side}"] - segments["lift"])
            segments[f"ci_{side}"] = segments["estimate"] + sign * halves
    diagnostics = Diagnostics()
    for c in [*checks, *res.diagnostics]:  # segment differences allow for one look only
        if c.name not in diagnostics and not c.name.startswith("segment_difference["):
            diagnostics.add(c)
    looked = Assumption(
        "outcomes no longer change once they are final; the start, "
        + ("" if length is None else "end, ")
        + "metrics and margins were fixed before the test",
        testable=False,
    )
    decision = _decision(decisions).loc[list(fit.groups_[1:])]
    return dataclasses.replace(
        res,
        decided=decision[["verdict", "reason"]].assign(verdict=decision["verdict"].replace("", "continue")),
        estimate=new,
        guardrails=rails,
        segments=segments,
        diagnostics=diagnostics,
        assumptions=(*(a for a in res.assumptions if "one analysis" not in a.name), looked),
    )
