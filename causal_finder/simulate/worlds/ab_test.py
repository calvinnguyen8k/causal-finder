# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""A plain A/B test with several kinds of metric and exactly known effects.

Invented customers; no real bank data. See docs/design.md, Section 10.13.8.
Each customer has a hidden activity level that drives every metric, so the
metrics are correlated and active customers make more transactions. Effects
are lifts (relative changes), and every population mean has a closed form, so
the truth is exact, for the ratio fees / transactions too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ...core.data import CausalData
from ...core.random import check_random_state

REGIONS = ("north", "south")
METRICS = ("converted", "complained", "transactions", "fee")
_ACTIVITY_ON_COUNT, _ACTIVITY_ON_FEE = 0.8, 0.5  # log-scale spread of transactions and of the fee per transaction


@dataclass(frozen=True)
class ABTruth:
    """``table``: true ``control_value``, ``variant_value``, ``estimate`` (difference) and ``lift``.

    Indexed like :meth:`ABResult.table`, by metric and variant. The values are
    those of the population the customers are drawn from. ``by_region`` has the
    same for each region, with ``region`` as the first index level.
    """

    table: pd.DataFrame
    by_region: pd.DataFrame

    def __getitem__(self, key: tuple[str, Any]) -> float:
        """The true difference between a variant and the control."""
        return float(self.table.loc[key, "estimate"])


@dataclass(frozen=True)
class ABDataset:
    """Observed data, the planned group shares and the truth."""

    data: CausalData
    planned_shares: dict[Any, float]
    truth: ABTruth

    def __len__(self) -> int:
        return len(self.data)


def ab_test(
    n: int = 20_000,
    shares: Mapping[Any, float] | None = None,
    lifts: Mapping[Any, Mapping[str, float]] | None = None,
    base_rate: float = 0.10,
    complaint_rate: float = 0.02,
    transactions: float = 2.0,
    fee: float = 5.0,
    fee_correlation: float = 0.5,
    n_branches: int | None = None,
    branch_share: float = 0.1,
    actual_shares: Mapping[Any, float] | None = None,
    only_in: str | None = None,
    entry_days: int | None = None,
    start: str = "2027-01-04",
    drift: float = 0.0,
    random_state: int | None = None,
) -> ABDataset:
    """Simulate an A/B test of one or more variants.

    Columns: ``variant`` (the group); the metrics ``converted`` and
    ``complained`` (0/1), ``transactions`` (a count) and ``fees`` (their total
    fees); ``region`` (``"north"`` or ``"south"``, half of the customers each);
    and ``pre_transactions``, the count before the test, as covariate.

    Parameters
    ----------
    n
        Customers.
    shares : mapping, optional
        ``{group: planned share}``, control first. Default: half
        ``"control"``, half ``"offer"``.
    lifts : mapping, optional
        ``{variant: {what: relative change}}`` with ``"converted"``,
        ``"complained"``, ``"transactions"`` and ``"fee"`` (the fee per
        transaction); 0.05 is +5%. Anything left out does not change.
    base_rate, complaint_rate, transactions, fee
        Means in the control group: the two rates, transactions per customer,
        and the fee per transaction of an average customer.
    fee_correlation
        Correlation between a customer's activity and (log) fee per
        transaction. Not zero: active customers pay different fees.
    n_branches, branch_share
        Randomise whole branches instead of customers. ``branch_share`` is
        the share of the variance of activity that lies between branches.
    actual_shares
        The shares used, if they differ from the plan (sample ratio
        mismatch).
    only_in : "north" or "south", optional
        The lifts apply only to customers in this region.
    entry_days, start
        Customers (or branches) enter at random over this many days from
        ``start``, given in a column ``entered``. Default: no such column.
    drift
        How much the two rates and the transactions change from the first to
        the last entry day, in every group alike and relative to their mean over
        all days, which stays the same. 1 means from half to one and a half times
        the mean. Needs ``entry_days``.
    """
    shares = {"control": 0.5, "offer": 0.5} if shares is None else dict(shares)
    groups = list(shares)
    used = shares if actual_shares is None else dict(actual_shares)
    lifts = {} if lifts is None else lifts
    if set(used) != set(shares):
        raise ValueError("actual_shares needs the same groups as shares")
    if not set(lifts) <= set(groups[1:]):
        raise ValueError(f"lifts are given per variant, one of {groups[1:]}")
    if any(not set(v) <= set(METRICS) for v in lifts.values()):
        raise ValueError(f"lifts apply to {', '.join(METRICS)}")
    lift = np.array([[lifts.get(g, {}).get(m, 0.0) for m in METRICS] for g in groups])
    if lift.min() < -1 or 2 * max(base_rate, complaint_rate) * (1 + lift[:, :2].max()) > 1:
        raise ValueError("a lift is below -1, or a rate is too high: twice a rate, with its lift, must stay below 1")
    if not -1 <= fee_correlation <= 1:
        raise ValueError("fee_correlation is between -1 and 1")

    if only_in not in (None, *REGIONS):
        raise ValueError("only_in is 'north' or 'south'")
    if drift and (entry_days is None or entry_days < 2):
        raise ValueError("drift needs entry_days, at least 2")
    if abs(drift) >= 2 or 2 * max(base_rate, complaint_rate) * (1 + lift[:, :2].max()) * (1 + abs(drift) / 2) > 1:
        raise ValueError("drift is too large: a rate would fall to 0 or rise too high")

    rng = check_random_state(random_state)
    p = np.array([used[g] for g in groups], dtype=float)
    activity = rng.standard_normal(n)
    if n_branches is None:
        g = rng.choice(len(groups), size=n, p=p)
    else:
        branch = rng.integers(0, n_branches, n)
        activity = (
            np.sqrt(branch_share) * rng.standard_normal(n_branches)[branch] + np.sqrt(1 - branch_share) * activity
        )
        # branches in random order, cut at the shares
        cuts = np.searchsorted(np.cumsum(p)[:-1], (np.arange(n_branches) + 0.5) / n_branches, side="right")
        g = rng.permutation(cuts)[branch]
    region = rng.integers(0, 2, n)
    reached = np.array([only_in in (None, r) for r in REGIONS])  # regions where the lifts apply
    up = 1 + lift[g] * reached[region][:, None]

    if entry_days is not None:
        day = rng.integers(0, entry_days, n if n_branches is None else n_branches)
        day = day if n_branches is None else day[branch]
        if drift:
            up[:, :3] *= 1 + drift * (day / (entry_days - 1) - 0.5)[:, None]

    # each customer's rate is base * 2 Phi(activity), whose mean is the base rate
    propensity = 2 * ndtr(activity)
    converted = rng.random(n) < base_rate * propensity * up[:, 0]
    complained = rng.random(n) < complaint_rate * propensity * up[:, 1]
    s, f = _ACTIVITY_ON_COUNT, _ACTIVITY_ON_FEE
    rate = np.exp(s * activity - s**2 / 2)  # mean 1
    count = rng.poisson(transactions * rate * up[:, 2])
    own = rng.standard_normal(n)
    mean_fee = np.exp(f * (fee_correlation * activity + np.sqrt(1 - fee_correlation**2) * own) - f**2 / 2)  # mean 1
    # the sum of `count` gamma-distributed fees with shape 4 (coefficient of variation 0.5)
    fees = rng.gamma(4.0 * count) / 4.0 * fee * mean_fee * up[:, 3]
    frame = pd.DataFrame(
        {
            "variant": np.array(groups, dtype=object)[g],
            "region": np.array(REGIONS, dtype=object)[region],
            "converted": converted.astype(int),
            "complained": complained.astype(int),
            "transactions": count,
            "fees": fees,
            "pre_transactions": rng.poisson(transactions * rate),
        }
    )
    if n_branches is not None:
        frame["branch"] = branch
    if entry_days is not None:
        frame["entered"] = pd.Timestamp(start) + pd.to_timedelta(day, unit="D")

    # population means per region; fees: E[rate * mean_fee] = exp(s f correlation)
    totals = {
        "converted": base_rate,
        "complained": complaint_rate,
        "transactions": transactions,
        "fees": transactions * fee * np.exp(s * f * fee_correlation),
    }
    control = pd.DataFrame(totals, index=REGIONS)
    parts = {}
    for k, name in enumerate(groups[1:], start=1):
        conv, comp, tr, fe = 1 + np.outer(lift[k], reached)
        up_by_region = pd.DataFrame(
            {"converted": conv, "complained": comp, "transactions": tr, "fees": tr * fe}, index=REGIONS
        )
        parts[name] = control * up_by_region
    by_region = {r: _truth(control.loc[r], {v: t.loc[r] for v, t in parts.items()}) for r in REGIONS}
    return ABDataset(
        data=CausalData(frame, treatment="variant", covariates=["pre_transactions"]),
        planned_shares=shares,
        truth=ABTruth(
            table=_truth(control.mean(), {v: t.mean() for v, t in parts.items()}),
            by_region=pd.concat(by_region, names=["region"]),
        ),
    )


def _truth(control: pd.Series, variants: Mapping[Any, pd.Series]) -> pd.DataFrame:
    """The truth table from the means of the control and of each variant."""

    def values(means: pd.Series) -> pd.Series:
        return pd.concat([means, pd.Series({"fees / transactions": means["fees"] / means["transactions"]})])

    a, rows = values(control), []
    for name, means in variants.items():
        b = values(means)
        rows += [(m, name, a[m], b[m], b[m] - a[m], 0.0 if b[m] == a[m] else b[m] / a[m] - 1) for m in a.index]
    cols = ["metric", "variant", "control_value", "variant_value", "estimate", "lift"]
    return pd.DataFrame(rows, columns=cols).set_index(["metric", "variant"])
