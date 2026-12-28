# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Look at a running A/B test every day without more false findings (docs/design.md, Section 10.14).

A look uses only customers whose outcome is final. At each look
:class:`~causal_finder.experiments.ABTest` analyses them, and its p-value is
compared with that day's level. The levels come from spending the promised
error rate bit by bit until the planned end (:mod:`._spending`). They depend on
the dates and on how much spread was collected, never on which group is ahead.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.data import CausalData
from ._spending import careful, even, levels

if TYPE_CHECKING:
    from .ab import ABTest


@dataclass(frozen=True)
class MonitorResult:
    """What the looks at a running test have shown so far.

    ``table`` has one row per look, metric and variant: the ``customers`` with a
    final outcome in the variant and the control, the ``estimate`` with an
    interval that allows for the looks, the ``p_value``, the levels it is
    compared with (``level_improved`` and ``level_worse``), and the ``finding``
    so far: ``"improved"``, ``"got worse"`` or ``"unclear"``. A finding stays once it is made.

    ``not_possible``: looks without an analysis, with the reason.
    ``first_look``, ``last_look``: the first and last planned look.
    ``not_final``: customers who entered by ``as_of``, but whose outcome is not final yet.
    ``not_used``: customers who entered after the planned end.
    """

    table: pd.DataFrame
    not_possible: pd.Series
    as_of: pd.Timestamp
    first_look: pd.Timestamp
    last_look: pd.Timestamp
    not_final: int
    not_used: int

    def path(self) -> pd.DataFrame:
        return self.table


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
    start, end, as_of = (_day(d, name) for d, name in ((start, "start"), (end, "end"), (as_of, "as_of")))
    if end < start:
        raise ValueError("end is before start")
    wait = pd.Timedelta(days=int(outcome_days))
    first, last = start + wait, end + wait
    planned = _look_days(looks, first, last)
    entry = _entry_days(data, entered, start)
    cluster = _cluster(test, data, entry[entry <= end])

    days = planned[planned <= as_of]
    usable, final = entry <= end, entry + wait
    comparisons = [(m, v) for m in test.primary for v in test.planned_shares if v != test.control]
    shares, seen, reasons = [], [], {}
    for day in days:
        fit, why = _look(test, data.subset(usable & (final <= day)), cluster, latest=day == days[-1])
        if fit is None:
            reasons[day] = why
        else:
            shares.append(((day - first).days + 1) / ((last - first).days + 1))
            seen.append((day, [_effect(fit, m, fit.groups_.index(v)) for m, v in comparisons]))

    alpha = (1 - test.level) / 2 / len(comparisons)
    out = []
    for k, (m, v) in enumerate(comparisons):
        effects = [e[k] for _, e in seen]
        up, down = (_levels(shares, [e["spread"] for e in effects], spend, alpha) for spend in (careful, even))
        finding = "unclear"
        for i, e in enumerate(effects):
            good = e["estimate"] > 0 if m.better == "higher" else e["estimate"] < 0
            if not good and e["p_value"] <= down[i]:
                finding = "got worse"
            elif good and e["p_value"] <= up[i] and finding == "unclear":
                finding = "improved"
            at_least, at_most = (
                max(stats.t.isf(level / 2, dof) * se for se, dof in e["tests"]) for level in (up[i], down[i])
            )
            if m.better == "lower":
                at_least, at_most = at_most, at_least
            out.append(
                {
                    "look": seen[i][0],
                    "metric": m.name,
                    "variant": v,
                    **{name: e[name] for name in ("customers", "estimate", "se", "p_value")},
                    "ci_low": e["estimate"] - at_least,
                    "ci_high": e["estimate"] + at_most,
                    "level_improved": up[i],
                    "level_worse": down[i],
                    "finding": finding,
                }
            )
    columns = [
        "customers",
        "estimate",
        "se",
        "ci_low",
        "ci_high",
        "p_value",
        "level_improved",
        "level_worse",
        "finding",
    ]
    table = pd.DataFrame(out, columns=["look", "metric", "variant", *columns]).set_index(["look", "metric", "variant"])
    table = table.sort_index(level="look", sort_remaining=False, kind="stable")
    return MonitorResult(
        table=table,
        not_possible=pd.Series(reasons, dtype=object, name="reason").rename_axis("look"),
        as_of=as_of,
        first_look=first,
        last_look=last,
        not_final=int((usable & (entry <= as_of) & (final > as_of)).sum()),
        not_used=int((~usable).sum()),
    )


def _check_test(test: ABTest) -> None:
    """What a plan needs so that a past look stays the same tomorrow."""
    if test.planned_shares is None:
        raise ValueError("give planned_shares to ABTest: the groups and their shares are fixed before the test")
    for name in ("guardrails", "secondary", "segments"):
        if len(tuple(getattr(test, name))):
            raise NotImplementedError(f"monitor does not handle {name} yet")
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


def _look_days(looks: Iterable[Any] | None, first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    """The planned looks; the last day is always one of them."""
    if looks is None:
        return pd.date_range(first, last)
    days = pd.DatetimeIndex(sorted({_day(d, "a look") for d in looks} | {last}))
    if days[0] < first or days[-1] > last:
        raise ValueError(
            f"looks are days from {first.date()}, when the first outcomes are final, to {last.date()}, the planned end"
        )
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


def _look(test: ABTest, part: CausalData, cluster: Hashable | None, latest: bool) -> tuple[ABTest | None, str]:
    """The analysis of the customers who are final at a look, or why there is none."""
    group = part[test.group]
    if cluster is not None:
        group = group[~part[cluster].duplicated()]
    size = group.value_counts().reindex(list(test.planned_shares), fill_value=0)
    if size.min() < 2:
        what = "customers" if cluster is None else f"{cluster!r} clusters"
        return None, f"group {size.idxmin()!r} has fewer than 2 {what} with a final outcome"
    from .ab import TooFewError  # ab.py imports this module

    fit = type(test)(**test.get_params(deep=False))
    try:
        fit._fit(part, None)
    except ValueError as error:
        if latest and not isinstance(error, TooFewError):
            raise
        return None, str(error)
    return fit, ""


def _effect(fit: ABTest, m: Any, v: int) -> dict[str, float]:
    """The effect of variant ``v``. Its error is not known (NaN) if nobody differs, such as without any conversion."""
    idx = fit._positions(m)
    a, va, b, vb = fit._compare(idx, v)
    n = int(np.isin(fit.code_, (0, v)).sum())
    var = va + vb if va + vb > 0 else np.nan
    return {
        "customers": n,
        "estimate": b - a,
        "se": float(np.sqrt(var)),
        "tests": fit._tests(va, vb, v),
        "p_value": fit._p_value(b - a, va, vb, v),
        "spread": n**2 * var,  # the variance of n * estimate, which grows by independent steps
    }


def _levels(shares: list[float], spreads: list[float], spend: Any, alpha: float) -> np.ndarray:
    """Two-sided levels, to compare with p-values. A look without a known error uses up nothing."""
    shares, spreads = np.array(shares), np.array(spreads)
    known = spreads > 0
    out = np.zeros(len(spreads))
    if known.any():
        out[known] = 2 * levels(shares[known], np.maximum.accumulate(spreads[known]), spend, alpha)
    return out
