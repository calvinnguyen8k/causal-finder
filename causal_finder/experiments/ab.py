# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""General A/B tests: one control, one or more variants, several metrics (docs/design.md, Section 10.13).

Every variant is compared with the control on every metric. The effect is that
of being **assigned** to the variant.

- **Means and rates**: each group's mean, or its regression-adjusted mean
  (Lin, 2013), with HC2 errors. With one variant this is the ITT of
  :class:`~causal_finder.experiments.CampaignEstimator`.
- **Ratios** such as fees per transaction: total numerator over total
  denominator in each group. Customers were randomised, not transactions, so
  the error is computed from each customer's contribution
  ``(numerator - R * denominator) / mean denominator`` (the delta method; Deng,
  Knoblich and Lu, 2018).

- **Findings** allow for the number of effects tested: Holm for the primary
  metrics, Benjamini-Hochberg for secondary metrics and segments. A
  **guardrail** must show that any harm is smaller than a stated margin.

The groups hold different customers (or clusters), so their estimates are
independent, and each effect's variance is the sum of its two groups' variances.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, stats

from ..core.base import Estimator
from ..core.crossfit import predict_out_of_fold
from ..core.data import CausalData
from ..core.design import HistGradientBoostingRegressor, design_matrix
from ..core.graph import Graph
from ..core.query import ABEffects, Query
from ..core.result import Assumption, Check, Diagnostics, Result, Status, _jsonable
from ..estimation.iv import between_clusters, cluster_factors, hc2
from ..validate.balance import SMD_THRESHOLD, balance_check, standardized_mean_differences
from ..validate.multiplicity import adjust
from .cuped import fill_missing
from .monitor import MonitorResult, monitor

#: Relative standard error of a control mean or denominator above which ratios and lifts are not reliable.
MAX_RELATIVE_ERROR = 0.1
#: With fewer clusters than this in a group, cluster-robust intervals are too narrow (docs/design.md, 10.13.2).
MIN_CLUSTERS = 20
#: A segment column with more values than this is refused.
MAX_SEGMENTS = 20


class TooFewError(ValueError):
    """A group has too few customers or events so far; more data can solve this."""


@dataclass(frozen=True)
class Metric:
    """The mean of a numeric or 0/1 column, per customer.

    Parameters
    ----------
    column
        The column to average.
    better : "higher" or "lower"
        Which direction is good.
    margin, relative_margin : float, optional
        For a guardrail, exactly one of them: the largest harm you would
        accept, as a difference (0.002 is 0.2 points of a rate) or relative to
        the control value (0.05 is 5%).
    smallest_effect : float, optional
        For a primary metric, only used by :meth:`ABTest.monitor`: the
        smallest improvement worth having, as a difference. A running test
        can stop once the effect is shown to be smaller.
    """

    column: Hashable
    better: str = "higher"
    margin: float | None = None
    relative_margin: float | None = None
    smallest_effect: float | None = None

    def __post_init__(self) -> None:
        _check_metric(self)

    @property
    def name(self) -> str:
        return str(self.column)

    @property
    def columns(self) -> tuple[Hashable, ...]:
        return (self.column,)


@dataclass(frozen=True)
class Ratio:
    """Total ``numerator`` divided by total ``denominator`` in each group, for example fees per transaction.

    Not the average of the customers' own ratios. Customers with a zero
    denominator stay in the data. The other settings are those of
    :class:`Metric`.
    """

    numerator: Hashable
    denominator: Hashable
    better: str = "higher"
    margin: float | None = None
    relative_margin: float | None = None
    smallest_effect: float | None = None

    def __post_init__(self) -> None:
        _check_metric(self)

    @property
    def name(self) -> str:
        return f"{self.numerator} / {self.denominator}"

    @property
    def columns(self) -> tuple[Hashable, ...]:
        return (self.numerator, self.denominator)


def _check_metric(m: Metric | Ratio) -> None:
    if m.better not in ("higher", "lower"):
        raise ValueError(f'{m.name}: better is "higher" or "lower"')
    if m.margin is not None and m.relative_margin is not None:
        raise ValueError(f"{m.name}: give margin or relative_margin, not both")
    size = m.relative_margin if m.margin is None else m.margin
    if size is not None and not (np.isfinite(size) and size > 0):
        raise ValueError(f"{m.name}: a margin is a positive number, the largest harm you would accept")
    if m.smallest_effect is not None and not (np.isfinite(m.smallest_effect) and m.smallest_effect > 0):
        raise ValueError(f"{m.name}: smallest_effect is a positive number, the smallest improvement worth having")
    if m.better == "higher" and (m.relative_margin or 0) >= 1:
        raise ValueError(
            f"{m.name}: relative_margin is a share of the control value, 0.05 for 5%; 1 accepts losing it all"
        )


def decide(primary: Mapping[str, str], guardrails: Mapping[str, str], broken: list[str]) -> tuple[str, list[str]]:
    """The verdict on one variant and its reasons, from the finding per metric (docs/design.md, 10.13.5)."""
    improved = ", ".join(m for m, f in primary.items() if f == "improved")
    bad = [f"{m} got worse" for m, f in primary.items() if f == "got worse"]
    bad += [f"guardrail {m} is breached" for m, f in guardrails.items() if f == "breached"]
    unclear = [f"guardrail {m} is unclear" for m, f in guardrails.items() if f == "unclear"]
    if broken:
        return "do not use", broken
    if bad:
        return "no go", bad
    if improved and not unclear:
        return "go", [f"{improved} improved", "every guardrail holds" if guardrails else "no guardrails were declared"]
    return "cannot say", [f"{improved} improved" if improved else "no clear effect on " + ", ".join(primary), *unclear]


def problems(checks: Iterable[Check]) -> list[str]:
    """Reasons not to use a variant at all. Imbalance must be both large and no accident."""
    out = []
    for c in checks:
        if c.status is not Status.WARN:
            continue
        if c.name == "group_sizes":
            out.append("the group sizes do not match the plan")
        elif c.name == "split_over_time":
            out.append("the shares of the groups changed during the test")
        elif c.value["clear_smd"] > SMD_THRESHOLD:
            out.append("the groups differed before the test")
    return out


def cautions(errors: list[tuple[str, Check]], denominators: list[tuple[str, Check]], few: Check | None) -> list[str]:
    """What to keep in mind with a clear verdict: checks per deciding metric that warn, and few clusters."""
    out = [
        f"{m} rests on few events or customers, see the relative_error check"
        for m, c in errors
        if c.status is Status.WARN
    ]
    out += [
        f"{m} may have moved through its denominator, see the denominator check"
        for m, c in denominators
        if c.status is Status.WARN
    ]
    if few is not None and few.status is Status.WARN:
        out.append("there are few clusters, see the clusters check")
    return out


@dataclass(frozen=True)
class ABResult(Result):
    """Effects of every variant on every metric, against the control.

    ``estimate`` is a table indexed by ``(metric, variant)``: ``role``
    (``"primary"``, ``"guardrail"``, ``"secondary"``, or ``"component"`` for
    the numerator and denominator of a ratio), the ``control_value`` and ``variant_value``,
    the difference (``estimate``, ``se``, ``ci_low``, ``ci_high``, ``p_value``),
    and the ``lift`` with its interval: the difference relative to the size of
    the control value. These are per row. ``finding`` allows for the number of
    effects tested: ``"improved"``, ``"got worse"`` or ``"unclear"`` from
    ``p_adjusted`` (primary metrics: Holm; secondary: Benjamini-Hochberg), and
    ``"holds"``, ``"breached"`` or ``"unclear"`` for a guardrail.
    ``ci_adjusted_low`` and ``ci_adjusted_high`` (primary metrics) are the
    intervals that hold together (Bonferroni).

    ``guardrails``: for each guardrail and variant, the ``distance`` to the
    margin with its interval; positive is safe. ``segments``: the primary
    metrics' effects within each segment, exploratory. ``groups``: rows (and
    clusters) per group, with the planned share.
    """

    groups: pd.DataFrame | None = None
    guardrails: pd.DataFrame | None = None
    segments: pd.DataFrame | None = None
    level: float = 0.95
    rates: tuple[str, ...] = ()  # metrics that are 0/1 columns
    decided: pd.DataFrame | None = None  # verdicts of ABTest.monitor, which come from all looks
    tests: pd.DataFrame | None = None  # standard errors and degrees of freedom of the two tests a finding has to pass

    def table(self) -> pd.DataFrame:
        return self.estimate

    def row(self, metric: str, variant: Any) -> pd.Series:
        return self.estimate.loc[(metric, variant)]

    def verdict(self) -> pd.DataFrame:
        """One answer per variant, by fixed rules checked in this order (docs/design.md, 10.13.5).

        - ``"do not use"``: the group sizes do not match the plan, or the
          groups differed clearly before the test;
        - ``"no go"``: a guardrail is breached or a primary metric got worse;
        - ``"go"``: at least one primary metric improved, none got worse and
          every guardrail holds;
        - ``"cannot say"``: anything else.

        Secondary metrics and segments never decide. The result of
        :meth:`ABTest.monitor` gives that decision instead, which may also be
        ``"too small"`` or ``"continue"``.
        """
        if self.decided is not None:
            return self.decided
        t = self.estimate
        rows = []
        for v in t.index.unique("variant"):
            own = t.xs(v, level="variant")
            primary, guard = (own.loc[own["role"] == role, "finding"].to_dict() for role in ("primary", "guardrail"))
            verdict, why = decide(primary, guard, self._problems(v))
            if verdict in ("go", "no go"):
                deciding = [*primary, *guard]
                denominators = [self._per_variant(f"denominator[{m}, ", v) for m in deciding]
                why += cautions(
                    [(m, self.diagnostics[f"relative_error[{m}]"]) for m in deciding],
                    [(m, c) for m, c in zip(deciding, denominators, strict=True) if c is not None],
                    self.diagnostics["clusters"] if "clusters" in self.diagnostics else None,
                )
            rows.append((v, verdict, "; ".join(why)))
        return pd.DataFrame(rows, columns=["variant", "verdict", "reason"]).set_index("variant")

    def _problems(self, variant: Any) -> list[str]:
        """Reasons not to use a variant at all."""
        checks = [self.diagnostics["group_sizes"], self._per_variant("balance[", variant)]
        return problems(checks)

    def _per_variant(self, start: str, variant: Any) -> Check | None:
        """The check of ``variant`` among those whose name begins with ``start``, if there are any.

        By position: pandas may show a group's name differently in the index, such as 1 as 1.0.
        """
        checks = [c for c in self.diagnostics if c.name.startswith(start)]
        return checks[self.estimate.index.unique("variant").get_loc(variant)] if checks else None

    def to_dict(self) -> dict:
        out = super().to_dict()
        for name, table in (("groups", self.groups), ("guardrails", self.guardrails), ("segments", self.segments)):
            out[name] = _jsonable(table)
        out["verdict"] = _jsonable(self.verdict())
        return out


@dataclass(frozen=True)
class _Means:
    """Column means in one group, their robust covariance, and the coefficients fitted per column."""

    mean: np.ndarray
    cov: np.ndarray
    n_coef: float = 1  # with clusters, those that the clusters tell

    def value(self, idx: tuple[int, ...]) -> tuple[float, float]:
        """Value and variance of a metric: a mean, or a ratio of two means by the delta method."""
        m = self.mean[list(idx)]
        if len(idx) == 1:
            return float(m[0]), float(self.cov[idx[0], idx[0]])
        r = m[0] / m[1]
        grad = np.array([1.0, -r]) / m[1]
        parts = grad[:, None] * self.cov[np.ix_(idx, idx)] * grad
        var = parts.sum()
        return float(r), 0.0 if var <= 1e-12 * np.trace(parts) else float(var)  # 0 if all have the same ratio


def _is_yes_no(column: pd.Series, y: np.ndarray) -> bool:
    return pd.api.types.is_bool_dtype(column) or bool(np.isin(y, (0, 1)).all() and (y != y[0]).any())


def _finding(estimate: float, p: float, better: str, alpha: float) -> str:
    if not p <= alpha:  # also when p is missing
        return "unclear"
    return "improved" if (estimate > 0) == (better == "higher") else "got worse"


class ABTest(Estimator):
    """Compare one or more variants with a control on several metrics.

    Parameters
    ----------
    group : column
        The group each customer was randomly assigned to.
    control : value of ``group``
        The control group; every other value is a variant.
    primary, secondary : Metric or Ratio objects
        The metrics the test is meant to improve, and those that help to
        understand it. For a ratio, the numerator and denominator are
        reported too. One primary metric is best: every further one makes
        each effect harder to find.
    guardrails : Metric or Ratio objects with a margin
        What must not get worse by more than the margin.
    segments : columns
        Known before assignment, such as a region. The primary metrics'
        effects are also estimated within each value, for exploration.
    planned_shares : mapping, optional
        ``{group: planned share}``, for the group-size check.
    adjust : None, "lin" or "cupac"
        Adjustment for the data's covariates, which must be measured before
        assignment. ``"lin"``: regression adjustment with one slope per group
        (Lin, 2013). ``"cupac"``: the same on one covariate per outcome
        column, a cross-fitted prediction of it by ``adjust_learner``. For a
        ratio, the numerator and denominator are adjusted before dividing.
        A covariate that is constant within a group, or follows from the
        others, is left out and named in the ``adjustment`` check. Adjusted
        intervals are for the customers in the test, not for the population
        they came from.
    adjust_learner : scikit-learn regressor, optional
        For ``"cupac"``. Default ``HistGradientBoostingRegressor``.
    n_folds : int
        Cross-fitting folds for ``"cupac"``; a cluster stays in one fold.
    missing : None or "indicator"
        ``"indicator"``: fill missing covariate values with the mean and add a
        missing flag. ``None`` raises. Missing metric values always raise.
    cluster : column, optional
        What was randomised, if it was not the row: a branch, a household, or
        the customer when rows are transactions. Gives cluster-robust errors.
        Default: the data's ``unit``, if it repeats.
    srm_alpha : float
        P-value below which the group-size and balance checks warn.
    level : float
        Confidence level of the intervals. Findings use ``1 - level`` as the
        error rate, and guardrails half of it, divided by the number of
        variants.
    random_state : optional
        Seeds the ``"cupac"`` folds and learner.
    """

    def __init__(
        self,
        group: Hashable,
        control: Any,
        primary: Iterable[Metric | Ratio],
        secondary: Iterable[Metric | Ratio] = (),
        guardrails: Iterable[Metric | Ratio] = (),
        segments: Iterable[Hashable] = (),
        planned_shares: Mapping[Any, float] | None = None,
        adjust: str | None = None,
        adjust_learner: Any = None,
        n_folds: int = 5,
        missing: str | None = None,
        cluster: Hashable | None = None,
        srm_alpha: float = 0.001,
        level: float = 0.95,
        random_state: Any = None,
    ) -> None:
        self.group = group
        self.control = control
        self.primary = primary
        self.secondary = secondary
        self.guardrails = guardrails
        self.segments = segments
        self.planned_shares = planned_shares
        self.adjust = adjust
        self.adjust_learner = adjust_learner
        self.n_folds = n_folds
        self.missing = missing
        self.cluster = cluster
        self.srm_alpha = srm_alpha
        self.level = level
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.adjust not in (None, "lin", "cupac"):
            raise ValueError("adjust is None, 'lin' or 'cupac'")
        if self.missing not in (None, "indicator"):
            raise ValueError("missing is None or 'indicator'")
        for name in ("primary", "secondary", "guardrails", "segments"):
            if isinstance(getattr(self, name), Iterator):  # it would be empty at the next fit
                raise TypeError(f"{name} must be a list or tuple, not a generator or other iterator")
        self.metrics_ = self._metric_roles()
        self.columns_ = list(dict.fromkeys(c for m, _ in self.metrics_ for c in m.columns))
        frame = data.frame
        self.cluster_name_ = self.cluster
        if self.cluster is None and data.unit is not None and frame[data.unit].duplicated().any():
            self.cluster_name_ = data.unit
        for c in (self.group, self.cluster_name_, *self.columns_):
            if c is not None and c not in frame.columns:
                raise KeyError(f"{c!r} is not a column of the data")
        self.groups_ = self._group_levels(frame)
        self.code_ = pd.Index(self.groups_).get_indexer(frame[self.group])
        self.Y_ = self._outcomes(frame)
        # Yes/no columns. If every value is 0, it could also be an amount, unless the column is True/False.
        self.yes_no_ = [c for c, y in zip(self.columns_, self.Y_.T, strict=True) if _is_yes_no(frame[c], y)]
        self.cluster_ = self._cluster_codes(frame)

        covs = [c for c in data.covariates if c not in (self.group, self.cluster_name_)]
        used = [c for c in covs if c in self.columns_]
        if used:
            raise ValueError(f"{used[0]!r} is both a metric and a covariate; covariates are measured before the test")
        if self.missing == "indicator":
            data, covs = fill_missing(data, covs)
        self.X_, self.cov_names_ = design_matrix(data, covs)
        for name, x in zip(self.cov_names_, self.X_.T, strict=True):
            if not np.isfinite(x).all():
                raise ValueError(f"covariate {name!r} has infinite values")
        self.data_, self.segments_ = data, list(self.segments)
        if len({str(c) for c in self.segments_}) < len(self.segments_):
            raise ValueError("a segment is listed twice")
        for c in self.segments_:
            self._check_segment(frame, c)
        self.raw_ = self._group_means(self.Y_)
        self.means_, self.dropped_ = self.raw_, []
        self.adjusted_ = self.adjust is not None and self.X_.shape[1] > 0
        if self.adjusted_:
            self.means_ = self._group_means(self.Y_, self._adjusters(data))
        self.parts_ = self._segment_fits()

    def _metric_roles(self) -> list[tuple[Metric | Ratio, str]]:
        """Every metric with its role; a ratio brings its numerator and denominator, unless already listed."""
        lists = (("primary", self.primary), ("guardrail", self.guardrails), ("secondary", self.secondary))
        declared = [(m, role) for role, metrics in lists for m in metrics]
        if not any(role == "primary" for _, role in declared):
            raise ValueError("name at least one primary metric")
        for m, role in declared:
            if not isinstance(m, Metric | Ratio):
                raise TypeError(f"metrics are Metric(column) or Ratio(numerator, denominator), not {m!r}")
            has_margin = m.margin is not None or m.relative_margin is not None
            if role == "guardrail" and not has_margin:
                raise ValueError(
                    f"guardrail {m.name!r} needs a margin or relative_margin, the largest harm you would accept: "
                    "without one, a small test passes a harmful variant because it finds nothing"
                )
            if role != "guardrail" and has_margin:
                raise ValueError(f"{m.name!r} has a margin, so list it under guardrails")
            if role != "primary" and m.smallest_effect is not None:
                raise ValueError(f"{m.name!r} has a smallest_effect, which is for primary metrics")
        names = [m.name for m, _ in declared]
        if len(set(names)) < len(names):
            raise ValueError("a metric is listed twice")
        out = []
        for m, role in declared:
            out.append((m, role))
            if isinstance(m, Ratio):
                for part in map(Metric, m.columns):
                    if part.name not in names:
                        names.append(part.name)
                        out.append((part, "component"))
        return out

    def _group_levels(self, frame: pd.DataFrame) -> list:
        """The groups in the data, control first."""
        col = frame[self.group]
        if col.isna().any():
            raise ValueError(f"{int(col.isna().sum())} rows have no group in {self.group!r}")
        levels = sorted(pd.Index(col).unique(), key=str)  # as the result's index shows them, dates included
        if self.control not in levels:
            raise ValueError(f"control {self.control!r} is not a value of {self.group!r}")
        if len(levels) < 2:
            raise ValueError(f"{self.group!r} holds only the control group")
        if self.planned_shares is not None:
            if set(self.planned_shares) != set(levels):
                raise ValueError(f"planned_shares needs one share for each of the groups {levels}")
            shares = list(self.planned_shares.values())
            if min(shares) <= 0 or not np.isclose(sum(shares), 1):
                raise ValueError("planned_shares must be positive and add up to 1")
        return [self.control] + [g for g in levels if g != self.control]

    def _outcomes(self, frame: pd.DataFrame) -> np.ndarray:
        Y = np.empty((len(frame), len(self.columns_)))
        for j, c in enumerate(self.columns_):
            Y[:, j] = frame[c].to_numpy(dtype=float)
            bad = ~np.isfinite(Y[:, j])
            if bad.any():
                n = np.bincount(self.code_[bad], minlength=len(self.groups_))
                per_group = ", ".join(f"{g}: {k}" for g, k in zip(self.groups_, n, strict=True))
                raise ValueError(
                    f"metric {c!r} has missing values ({per_group}). If a customer without activity counts as zero, "
                    "fill in the zeros; do not drop the rows"
                )
        for m, _ in self.metrics_:
            if isinstance(m, Ratio):
                x = Y[:, self.columns_.index(m.denominator)]
                if (x < 0).any():
                    raise ValueError(f"the denominator {m.denominator!r} has negative values")
                for k, g in enumerate(self.groups_):
                    if not x[self.code_ == k].any():
                        raise TooFewError(f"the denominator {m.denominator!r} is zero for all of group {g!r}")
        return Y

    def _check_segment(self, frame: pd.DataFrame, column: Hashable) -> None:
        if column not in frame.columns:
            raise KeyError(f"segment {column!r} is not a column of the data")
        if column == self.group or column in self.columns_:
            raise ValueError(f"segment {column!r} is the group or a metric; segments are known before the test")
        if frame[column].isna().any():
            raise ValueError(f"segment {column!r} has missing values; give those customers a value of their own")
        if frame[column].nunique() > MAX_SEGMENTS:
            raise ValueError(f"segment {column!r} has more than {MAX_SEGMENTS} values; put them into fewer bands")

    def _cluster_codes(self, frame: pd.DataFrame) -> np.ndarray | None:
        name = self.cluster_name_
        if name is None:
            size, unit = np.bincount(self.code_), "rows"
            codes = None
        else:
            col = frame[name]
            if col.isna().any():
                raise ValueError(f"{int(col.isna().sum())} rows have no {name!r}")
            codes, _ = pd.factorize(col)
            pairs = np.unique(np.column_stack([codes, self.code_]), axis=0)
            if len(pairs) > codes.max() + 1:
                raise ValueError(f"some values of {name!r} appear in several groups, so it was not randomised")
            size, unit = np.bincount(pairs[:, 1]), f"{name!r} clusters"
        if size.min() < 2:
            raise TooFewError(f"group {self.groups_[int(size.argmin())]!r} has fewer than 2 {unit}")
        self.size_ = size  # randomised units per group
        self.worth_ = size  # how many units of equal size would do as well
        if codes is not None:
            self.factors_, free = np.empty(len(codes)), np.empty(len(size))
            for g in range(len(size)):
                rows = self.code_ == g
                self.factors_[rows], free[g] = cluster_factors(pd.factorize(codes[rows])[0])
            self.worth_ = free + 1
        return codes

    def _adjusters(self, data: CausalData) -> list[np.ndarray]:
        """Per outcome column, the covariates to adjust it for, centred and scaled."""
        if self.adjust == "lin":
            A, kept = self._usable(self.X_)
            self.dropped_ = [c for j, c in enumerate(self.cov_names_) if j not in kept]
            return [A] * len(self.columns_)
        learner = self.adjust_learner
        if learner is None:
            learner = HistGradientBoostingRegressor(max_iter=200, random_state=self.random_state)
        source = data
        if self.cluster_ is not None:  # rows of one cluster are alike: keep them out of each other's training rows
            source = CausalData(pd.DataFrame({"cluster": self.cluster_}), unit="cluster")
        folds = list(source.folds(self.n_folds, random_state=self.random_state))
        predictions = [predict_out_of_fold(learner, self.X_, y, folds, proba=False)[0] for y in self.Y_.T]
        return [self._usable(p[:, None])[0] for p in predictions]

    def _usable(self, A: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Covariates centred and scaled to unit variance, and which of them can be used.

        Each group has its own fit. A column that is constant there, or a
        combination of the others, would take over part of the group's mean,
        so it is dropped for all groups.
        """
        sd = A.std(axis=0)
        kept = [j for j in range(A.shape[1]) if sd[j] > 0]
        A = (A - A.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        for g in range(len(self.groups_)):
            if kept:
                within = A[np.ix_(self.code_ == g, kept)]
                _, R, order = linalg.qr(within - within.mean(axis=0), mode="economic", pivoting=True)
                size = np.abs(np.diag(R)) / np.sqrt(len(within))
                kept = sorted(kept[k] for k in order[: len(size)][size > 1e-6])
        units = "customers" if self.cluster_ is None else "clusters"
        if self.size_.min() <= len(kept) + 1:
            raise TooFewError(
                f"group {self.groups_[int(self.size_.argmin())]!r} has {self.size_.min()} {units}, too few to adjust "
                f"for {len(kept)} covariate columns"
            )
        return A[:, kept], kept

    def _group_means(self, Y: np.ndarray, adjusters: list[np.ndarray] | None = None) -> list[_Means]:
        """Per group, the columns' means at the covariate means of all customers, and their covariance.

        One least squares fit per group and column, on a constant and the
        covariates. Together the groups' fits are the regression with a full
        set of group interactions, and give the same HC2 errors.
        """
        ones = np.ones((len(Y), 1))
        designs = [ones] * Y.shape[1] if adjusters is None else [np.column_stack([ones, A]) for A in adjusters]
        out = []
        for g in range(len(self.groups_)):
            rows = self.code_ == g
            mean = np.empty(Y.shape[1])
            weights, resid, leverage = (np.empty((rows.sum(), Y.shape[1])) for _ in range(3))
            for j in range(Y.shape[1]):
                D, y = designs[j][rows], Y[rows, j]
                bread = np.linalg.inv(D.T @ D)
                beta = bread @ (D.T @ y)
                mean[j], weights[:, j], resid[:, j] = beta[0], D @ bread[0], y - D @ beta
                leverage[:, j] = np.einsum("ij,jk,ik->i", D, bread, D)
                rounding = 1e-14 * np.abs(y).max()
                if y.std() <= rounding:  # no conversions, say: exactly 0, also next to a customer with leverage 1
                    leverage[:, j] = resid[:, j] = 0.0
                elif np.sqrt((resid[:, j] ** 2).mean()) <= max(1e-9 * y.std(), rounding):
                    resid[:, j] = np.nan  # the covariates explain it exactly: what is left is rounding, not an error
            if self.cluster_ is None:
                V = hc2(np.hsplit(weights, Y.shape[1]), list(resid.T), list(leverage.T))
                k = max(D.shape[1] for D in designs)
            else:  # counts each coefficient against the clusters as far as only they tell it, and else against the rows
                codes = pd.factorize(self.cluster_[rows])[0]
                own = np.array([1 + between_clusters(D[rows][:, 1:], codes) for D in designs])
                rest = np.array([D.shape[1] for D in designs]) - own
                more = (self.size_[g] - 1) / (self.size_[g] - own) * (rows.sum() - 1) / (rows.sum() - 1 - rest)
                more, k = np.sqrt(self.factors_[rows, None] * more), own.max()
                scores = np.zeros((self.cluster_.max() + 1, Y.shape[1]))
                np.add.at(scores, self.cluster_[rows], weights * resid * more)
                V = scores.T @ scores
            out.append(_Means(mean, V, k))
        return out

    # ------------------------------------------------------------------ estimate
    def _default_query(self) -> Query:
        return ABEffects()

    def _estimate(self, query: Query) -> Result:
        if not isinstance(query, ABEffects):
            raise TypeError("ABTest answers ABEffects queries")
        rows, tests, checks = [], [], [self._group_size_check()]
        checks += [self._balance_check(v) for v in range(1, len(self.groups_))]
        if self.cluster_ is not None:
            checks.append(self._cluster_check())
        if self.dropped_:
            left_out = ", ".join(self.dropped_)
            message = f"not adjusted for {left_out}: constant within a group, or a combination of other covariates"
            checks.append(Check("adjustment", "warn", self.dropped_, message=message))
        for m, role in self.metrics_:
            idx = self._positions(m)
            for v in range(1, len(self.groups_)):
                rows.append({"metric": m.name, "variant": self.groups_[v], "role": role, **self._effect(idx, v)})
                _, va, _, vb = self._compare(idx, v)
                (se, dof), (se_equal, dof_equal) = self._tests(va, vb, v)
                tests.append((m.name, self.groups_[v], se, dof, se_equal, dof_equal))
            checks.append(self._relative_error_check(m, idx))
            if isinstance(m, Ratio):
                checks += [self._denominator_check(m, v) for v in range(1, len(self.groups_))]
            if self.adjusted_:
                checks.append(self._variance_reduction_check(m, idx))
        table = self._with_findings(pd.DataFrame(rows).set_index(["metric", "variant"]))
        guardrails = self._guardrail_table()
        if guardrails is not None:
            table.loc[guardrails.index, "finding"] = guardrails["finding"]
        segments, segment_checks = self._segment_effects()
        checks += segment_checks

        diag = Diagnostics()
        for c in checks:
            diag.add(c)
        sizes = np.bincount(self.code_)
        groups = pd.DataFrame({"rows": sizes, "share": sizes / sizes.sum()}, index=pd.Index(self.groups_, name="group"))
        if self.cluster_ is not None:
            groups["clusters"] = self.size_
            groups["share"] = self.size_ / self.size_.sum()
        if self.planned_shares is not None:
            groups["planned_share"] = [self.planned_shares[g] for g in self.groups_]
        unit = "row" if self.cluster_ is None else f"{self.cluster_name_!r}"
        assumptions = (
            Assumption(
                f"random assignment: each {unit} was put in its group at random",
                testable=True,
                status="see group_sizes and balance",
            ),
            Assumption("no interference: one customer's variant does not change another's outcome", testable=False),
            Assumption(
                "everyone who was assigned is in the data, active or not",
                testable=False,
                note="the group-size check notices only a loss that differs between groups",
            ),
            Assumption("one analysis, at the planned end of the test", testable=False),
        )
        return ABResult(
            groups=groups,
            guardrails=guardrails,
            segments=segments,
            level=self.level,
            tests=pd.DataFrame(tests, columns=["metric", "variant", "se", "dof", "se_equal", "dof_equal"]).set_index(
                ["metric", "variant"]
            ),
            rates=tuple(m.name for m, _ in self.metrics_ if isinstance(m, Metric) and m.column in self.yes_no_),
            query=query,
            estimate=table,
            uncertainty=None,
            diagnostics=diag,
            assumptions=assumptions,
            provenance=self._provenance(),
        )

    def _with_findings(self, table: pd.DataFrame) -> pd.DataFrame:
        """Adjusted p-values, joint intervals of the primary metrics, and what was found."""
        metrics = {m.name: m for m, _ in self.metrics_}
        role, alpha = table["role"].to_numpy(), 1 - self.level
        n_primary = int((role == "primary").sum())
        p = np.full(len(table), np.nan)
        for r, method in (("primary", "holm"), ("secondary", "bh")):
            p[role == r] = adjust(table["p_value"].to_numpy()[role == r], method)
        rows = []
        for (name, v), r, estimate, p_adjusted in zip(table.index, role, table["estimate"], p, strict=True):
            lo = hi = np.nan
            finding = note = ""
            if r in ("primary", "secondary"):
                finding = _finding(estimate, p_adjusted, metrics[name].better, alpha)
            if r == "primary":
                e = self._effect(self._positions(metrics[name]), self.groups_.index(v), 1 - alpha / n_primary)
                lo, hi = e["ci_low"], e["ci_high"]
                if finding != "unclear" and lo <= 0 <= hi:
                    note = "a finding by Holm's method; the adjusted interval (Bonferroni) touches zero"
            rows.append((p_adjusted, lo, hi, finding, note))
        cols = ["p_adjusted", "ci_adjusted_low", "ci_adjusted_high", "finding", "note"]
        return table.join(pd.DataFrame(rows, columns=cols, index=table.index))

    def _guardrail_table(self) -> pd.DataFrame | None:
        """How far each variant is from each guardrail's margin, on the safe side if positive.

        A variant passes only if every guardrail holds, so the level is
        divided by the number of variants but not by the number of guardrails.
        A relative margin is tested on ``variant - (1 +- margin) * control``: the
        interval of the lift passes harmful variants too often.

        A group that shows few events by luck also gets too small an error. So
        for a 0/1 metric each group gets at least the spread it would have if the
        harm were exactly the margin, given the other group's rate. This keeps
        the promised level for rare events, for "holds" and "breached" alike.
        Other metrics have to pass with equal spread too, as findings do.
        """
        rows = []
        level = 1 - (1 - self.level) / (len(self.groups_) - 1)
        for m, role in self.metrics_:
            if role != "guardrail":
                continue
            for v in range(1, len(self.groups_)):
                g = self._guardrail(m, v)
                half = np.max([stats.t.ppf(0.5 + level / 2, dof) * se for se, dof in g["tests"]])
                lo, hi = g["distance"] - half, g["distance"] + half
                finding = "holds" if lo > 0 and g["known"] else "breached" if hi < 0 and g["varies"] else "unclear"
                rows.append(
                    {
                        "metric": m.name,
                        "variant": self.groups_[v],
                        "margin": g["margin"],
                        "distance": g["distance"],
                        "ci_low": lo,
                        "ci_high": hi,
                        "level": level,
                        "finding": finding,
                    }
                )
        return pd.DataFrame(rows).set_index(["metric", "variant"]) if rows else None

    def _guardrail(self, m: Metric | Ratio, v: int) -> dict[str, Any]:
        """The distance of variant ``v`` to the margin, and the tests it has to pass: standard errors with their dof."""
        idx = self._positions(m)
        sign = 1.0 if m.better == "higher" else -1.0
        a, va, b, vb = self._compare(idx, v)
        if m.margin is not None:
            margin, weight = m.margin, 1.0
        else:  # margin = relative_margin * |a| moves with the control value
            margin, weight = m.relative_margin * abs(a), 1 - sign * (-1 if a < 0 else 1) * m.relative_margin
        # Without spread in a group, its error is not known: too little to call anything safe.
        known = min(self.means_[g].value(idx)[1] for g in (0, v)) > 0
        spreads = [(va, vb, None), self._equal_spread(va, vb, v)]
        if m.columns[0] in self.yes_no_ and isinstance(m, Metric):
            known = True
            control_rate = b + sign * margin if m.margin is not None else b / max(weight, 1e-12)
            at_margin = (
                self._spread_at(control_rate, idx[0], 0, v),
                self._spread_at(a - sign * margin, idx[0], v, 0),
            )
            spreads = [(*np.maximum((va, vb), at_margin), None)]
        tests = []
        for x, y, dof in spreads:
            x = weight**2 * x
            tests.append((float(np.sqrt(x + y)), dof or self._dof(x, y, v)))
        distance = sign * (b - a) + margin
        return {"margin": margin, "distance": distance, "tests": tests, "known": known, "varies": va + vb > 0}

    def _spread_at(self, rate: float, column: int, g: int, other: int) -> float:
        """The variance group ``g``'s value of a 0/1 column would have if its rate were ``rate``.

        Scaled from the variances of this group and the ``other`` together, so
        that it allows for clusters and covariates. A group with a few
        scattered events counts little: it cannot show how much clusters
        differ when events are common.
        """
        target = np.clip(rate, 0, 1)
        rates = np.array([self.Y_[self.code_ == k, column].mean() for k in (g, other)])
        spread = (rates * (1 - rates)).sum()
        if spread == 0:
            return target * (1 - target) / self._free(g, None)[1]
        observed = sum(self.means_[k].cov[column, column] * self.worth_[k] for k in (g, other))
        return observed / spread * target * (1 - target) / self.worth_[g]

    def _segment_fits(self) -> list[tuple[Hashable, Any, ABTest | str]]:
        """The same analysis on each segment's customers, or why it is not possible: (column, value, test)."""
        primary = [m for m, role in self.metrics_ if role == "primary"]
        params = {**self.get_params(deep=False), "secondary": (), "guardrails": (), "segments": ()}
        params |= {"primary": primary, "planned_shares": None, "cluster": self.cluster_name_}
        out = []
        for c in self.segments_:
            values = self.data_[c]
            for value in sorted(values.unique(), key=str):
                part = ABTest(**params)
                try:
                    part._fit(self.data_.subset((values == value).to_numpy()), None)
                    if part.groups_ != self.groups_:
                        raise ValueError("a group has no customers")
                except ValueError as error:
                    part = str(error)
                out.append((c, value, part))
        return out

    def _segment_effects(self) -> tuple[pd.DataFrame | None, list[Check]]:
        """The primary metrics' effects within each segment, and whether they differ between segments."""
        primary = [m for m, role in self.metrics_ if role == "primary"]
        rows, left_out, weak = [], [], {}
        for c, value, part in self.parts_:
            if isinstance(part, str):
                left_out.append(f"{c} = {value}: {part}")
                continue
            own = []
            if self.cluster_ is not None and round(part.worth_.min(), 6) < MIN_CLUSTERS:
                own.append(
                    f"fewer than {MIN_CLUSTERS} (equal) clusters in a group, so intervals are somewhat too narrow"
                )
            own += [  # the segment's own column is constant in it
                f"not adjusted for {name}"
                for name in part.dropped_
                if name not in self.dropped_ and name != str(c) and not name.startswith(f"{c}=")
            ]
            for m in primary:
                idx = part._positions(m)
                if part._relative_error_check(m, idx).status is Status.WARN:
                    own.append(f"{m.name} is too rare or too spread out for a reliable lift or ratio")
                for v in range(1, len(self.groups_)):
                    key = {"segment": str(c), "value": value, "metric": m.name, "variant": self.groups_[v]}
                    _, va, _, vb = part._compare(idx, v)
                    var = np.maximum(va + vb, sum(part._equal_spread(va, vb, v)[:2]))
                    rows.append({**key, **part._effect(idx, v), "dof": part._dof(va, vb, v), "var": var})
            for problem in own:
                weak.setdefault(problem, []).append(f"{c} = {value}")
        checks = []
        if left_out or weak:
            message = [f"{problem}: {', '.join(where)}" for problem, where in weak.items()]
            if left_out:
                message.insert(0, "not estimated: " + "; ".join(left_out))
            value = {"not_estimated": left_out, **weak}
            checks.append(Check("segments", "warn", value, message="; ".join(message)))
        if not rows:
            return None, checks
        better = {m.name: m.better for m in primary}
        table = pd.DataFrame(rows)
        table["p_adjusted"] = adjust(table["p_value"], "bh")
        table["finding"] = [
            _finding(e, p, better[m], 1 - self.level)
            for m, e, p in zip(table["metric"], table["estimate"], table["p_adjusted"], strict=True)
        ]
        checks += self._segment_differences(table)
        return table.drop(columns=["dof", "var"]).set_index(["segment", "value", "metric", "variant"]), checks

    def _segment_differences(self, table: pd.DataFrame) -> list[Check]:
        """Per segment column, metric and variant: is the effect the same in every segment?

        Cochran's Q, with Welch's (1951) correction for standard errors that
        are themselves estimated, which matters in small segments.
        """
        found, not_run, without = {}, [], {}
        for key, part in table.groupby(["segment", "metric", "variant"], sort=False):
            name = f"segment_difference[{', '.join(map(str, key))}]"
            column = next(c for c in self.segments_ if str(c) == key[0])
            if self.cluster_ is not None and (self.data_[column].groupby(self.cluster_).nunique() > 1).any():
                why = f"some {self.cluster_name_!r} clusters span several segments, so their effects are related"
                not_run.append(Check(name, "not_run", None, message=why))
                continue
            empty = part.loc[~(part["var"] > 0), "value"]
            if len(empty):
                without[name] = f"; not compared, because the error there is not known: {', '.join(map(str, empty))}"
            part, k = part[part["var"] > 0], len(part) - len(empty)
            if k < 2:
                why = "fewer than two segments to compare" + without.get(name, "")
                not_run.append(Check(name, "not_run", None, message=why))
                continue
            w = 1 / part["var"]
            q = float((w * (part["estimate"] - (w * part["estimate"]).sum() / w.sum()) ** 2).sum())
            extra = float(((1 - w / w.sum()) ** 2 / part["dof"]).sum())
            f = q / (k - 1) / (1 + 2 * (k - 2) / (k**2 - 1) * extra)
            found[name] = float(stats.f.sf(f, k - 1, (k**2 - 1) / (3 * extra)))
        checks = []
        for name, p in adjust(pd.Series(found, dtype=float), "bh").items():
            differs = p <= 1 - self.level
            message = "the effect differs between segments" if differs else "no clear difference between segments"
            message += without.get(name, "")
            status = "warn" if differs else "pass"
            checks.append(Check(name, status, {"p_value": found[name], "p_adjusted": p}, message=message))
        return checks + not_run

    def _positions(self, m: Metric | Ratio) -> tuple[int, ...]:
        return tuple(self.columns_.index(c) for c in m.columns)

    def _compare(
        self, idx: tuple[int, ...], v: int, means: list[_Means] | None = None
    ) -> tuple[float, float, float, float]:
        """Value and variance of a metric in the control and in variant ``v``.

        A group without any spread, such as no events, has a variance of 0,
        but that does not mean its rate is known exactly: it gets the other
        group's spread. If neither has any but they differ, both get the spread
        of all their customers together.
        """
        (a, va), (b, vb) = ((means or self.means_)[g].value(idx) for g in (0, v))
        if va == vb == 0:
            rounding = 1e-12 if len(idx) == 1 else 1e-6  # as in _Means.value
            if abs(b - a) <= rounding * max(abs(a), abs(b)):
                return a, 0.0, a, 0.0  # the same constant
            n, m = self.worth_[0], self.worth_[v]
            return a, (b - a) ** 2 * m / (n + m) ** 2, b, (b - a) ** 2 * n / (n + m) ** 2
        ratio = self.worth_[v] / self.worth_[0]
        return a, vb * ratio if va == 0 else va, b, va / ratio if vb == 0 else vb

    def _dof(self, va: float, vb: float, v: int, n_coef: int | None = None) -> float:
        """Welch's degrees of freedom for variant ``v`` against the control, given their variances.

        They count what was randomised, customers or clusters, so that a
        small group counts as such, and clusters of unequal size as fewer.
        """
        if va + vb == 0:
            return np.inf
        dof = self._free(v, n_coef)
        return (va + vb) ** 2 / (va**2 / dof[0] + vb**2 / dof[1])

    def _free(self, v: int, n_coef: int | None) -> np.ndarray:
        """Degrees of freedom of the control group and of variant ``v``."""
        size, worth = self.size_[[0, v]], self.worth_[[0, v]]
        free = size - ([self.means_[g].n_coef for g in (0, v)] if n_coef is None else n_coef)
        return free if self.cluster_ is None else np.maximum(free * (worth - 1) / (size - 1), 1.0)

    def _effect(self, idx: tuple[int, ...], v: int, level: float | None = None) -> dict[str, float]:
        a, va, b, vb = self._compare(idx, v)
        q = stats.t.ppf(0.5 + (self.level if level is None else level) / 2, self._dof(va, vb, v))
        est, se = b - a, float(np.sqrt(va + vb))
        lift = lift_se = float("nan")
        if a != 0:
            lift, lift_se = est / abs(a), float(np.sqrt(vb + va * (b / a) ** 2) / abs(a))
        return {
            "control_value": a,
            "variant_value": b,
            "estimate": est,
            "se": se,
            "ci_low": est - q * se,
            "ci_high": est + q * se,
            "p_value": self._p_value(est, va, vb, v),
            "lift": lift,
            "lift_ci_low": lift - q * lift_se,
            "lift_ci_high": lift + q * lift_se,
        }

    def _p_value(self, difference: float, va: float, vb: float, v: int, n_coef: int | None = None) -> float:
        """The larger p-value of Welch's t test and Student's, which assumes equal spread."""
        if not va + vb > 0:
            return float("nan")
        return max(float(2 * stats.t.sf(abs(difference) / se, dof)) for se, dof in self._tests(va, vb, v, n_coef))

    def _tests(self, va: float, vb: float, v: int, n_coef: int | None = None) -> list[tuple[float, float]]:
        """Standard error and degrees of freedom of Welch's and of Student's t test."""
        x, y, dof = self._equal_spread(va, vb, v, n_coef)
        return [(np.sqrt(va + vb), self._dof(va, vb, v, n_coef)), (np.sqrt(x + y), dof)]

    def _equal_spread(self, va: float, vb: float, v: int, n_coef: int | None = None) -> tuple[float, float, float]:
        """The two variances and the degrees of freedom if every customer had the same spread: Student's t test.

        By luck a small group can show few events or active customers. Its own
        variance is then too small. This one is too small if it shows more than
        its share. So a finding has to pass with both.
        """
        n, m = self.worth_[0], self.worth_[v]
        spread = (n**2 * va + m**2 * vb) / (n + m)
        return spread / n, spread / m, self._free(v, n_coef).sum()

    # ------------------------------------------------------------------ while the test runs
    def monitor(
        self,
        data: CausalData,
        entered: Hashable,
        outcome_days: int,
        start: Any,
        end: Any,
        as_of: Any,
        looks: Iterable[Any] | None = None,
    ) -> MonitorResult:
        """Look at a running test, as often as you like, without more false findings (docs/design.md, 10.14).

        Every look up to ``as_of`` is analysed again, from the customers who
        were final on that day, so nothing has to be stored between days.
        Needs ``planned_shares``. A primary metric may have a
        ``smallest_effect``: the test can then also stop because the effect is
        too small to be worth having.

        Parameters
        ----------
        data
            One row per customer who has entered, with everything measured up to
            ``as_of``. Metrics may be missing for customers who are not final.
        entered : column
            The day each customer (or cluster) was assigned.
        outcome_days : int
            Days from entering until an outcome is final. A metric must count
            these days and no more: "took the product within 14 days" is 14.
        start, end : dates
            First and last day on which customers enter, fixed before the
            test. The last look is ``outcome_days`` after ``end``. Moving
            ``end`` because the result is nearly there breaks the promise.
            ``end=None`` is for a test without an end: the promise then holds
            for any number of looks, but it needs about 1.7 times the
            customers, and it never stops in the first week.
        as_of : date
            The last day that the data cover completely, such as yesterday.
        looks : dates, optional
            The planned days to look. Default: every day. The last day of a test with an end is always added.

        Returns
        -------
        MonitorResult
            ``decision()`` says per variant whether to stop and why, and
            ``path()`` shows every look.
        """
        return monitor(self, data, entered, outcome_days, start, end, as_of, looks)

    # ------------------------------------------------------------------ checks
    def _group_size_check(self) -> Check:
        if self.planned_shares is None:
            return Check("group_sizes", "not_run", None, message="give planned_shares to check the group sizes")
        n = self.size_.sum()
        planned = np.array([self.planned_shares[g] for g in self.groups_])
        p = float(stats.chisquare(self.size_, planned * n / planned.sum()).pvalue)
        bad = p < self.srm_alpha
        shares = ", ".join(
            f"{g}: {k / n:.2%} (planned {s:.2%})" for g, k, s in zip(self.groups_, self.size_, planned, strict=True)
        )
        return Check(
            "group_sizes",
            "warn" if bad else "pass",
            {"p_value": p},
            threshold=self.srm_alpha,
            message=f"{shares}; chi-square p = {p:.2g}"
            + ("; a mismatch suggests an assignment or data problem" if bad else ""),
        )

    def _balance_check(self, v: int) -> Check:
        name = f"balance[{self.groups_[v]}]"
        if not self.X_.shape[1]:
            return Check(name, "not_run", None, message="no covariates to compare")
        smd = standardized_mean_differences(self.X_, self.cov_names_, self.code_ == v, self.code_ == 0)
        means = self._group_means(self.X_)
        p_values = []
        for j in range(self.X_.shape[1]):
            a, va, b, vb = self._compare((j,), v, means)
            p_values.append(1.0 if va + vb == 0 else self._p_value(b - a, va, vb, v, n_coef=1))
        p_values = np.nan_to_num(p_values, nan=0.0) * len(p_values)  # Bonferroni over the covariates
        p = min(1.0, float(p_values.min()))
        bad = p < self.srm_alpha
        value = {**balance_check(smd, name, weighted=False).value, "p_value": p}
        value["clear_smd"] = float(smd.abs()[p_values < self.srm_alpha].max()) if bad else 0.0  # no accident
        return Check(
            name,
            "warn" if bad else "pass",
            value,
            threshold=self.srm_alpha,
            message=f"largest standardised difference {value['max_abs_smd']:.3f}, for {value['worst']!r} (p = {p:.2g})"
            + ("; the groups differed before the test" if bad else ", as random assignment allows"),
        )

    def _cluster_check(self) -> Check:
        worth = self.worth_.min()
        few = round(worth, 6) < MIN_CLUSTERS
        return Check(
            "clusters",
            "warn" if few else "pass",
            {str(g): int(k) for g, k in zip(self.groups_, self.size_, strict=True)},
            threshold=MIN_CLUSTERS,
            message=f"{self.size_.min()} to {self.size_.max()} clusters per group"
            + (f"; their sizes differ, so a group is worth about {worth:.0f}" if worth < 0.9 * self.size_.min() else "")
            + ("; with so few in a group, intervals are somewhat too narrow" if few else ""),
        )

    def _relative_error_check(self, m: Metric | Ratio, idx: tuple[int, ...]) -> Check:
        """Lifts and ratios divide by a value that must be known; few events make a group's own error unsure."""
        values = [g.value(idx) for g in self.means_]
        errors = [np.sqrt(var) / abs(value) if value != 0 else np.inf for value, var in values]
        if isinstance(m, Ratio):
            errors += [np.sqrt(g.cov[idx[1], idx[1]]) / g.mean[idx[1]] for g in self.means_]
        worst = float(np.max(errors))  # NaN if one is not known
        bad = not worst <= MAX_RELATIVE_ERROR  # also when it is not known
        return Check(
            f"relative_error[{m.name}]",
            "warn" if bad else "pass",
            worst,
            threshold=MAX_RELATIVE_ERROR,
            message=f"the largest standard error is {worst:.1%} of its group's value"
            + (" or the denominator" if isinstance(m, Ratio) else "")
            + ("; too few events or too much spread for a reliable lift or ratio" if bad else ""),
        )

    def _denominator_check(self, m: Ratio, v: int) -> Check:
        e = self._effect((self.columns_.index(m.denominator),), v)
        moved = not e["ci_low"] <= 0 <= e["ci_high"]  # also when the error is not known
        change = f"the variant changed {m.denominator} per customer, so {m.name} compares different {m.denominator}"
        if np.isnan(e["se"]):
            change = f"the error of the change in {m.denominator} per customer is not known"
        return Check(
            f"denominator[{m.name}, {self.groups_[v]}]",
            "warn" if moved else "pass",
            {k: e[k] for k in ("estimate", "ci_low", "ci_high")},
            message=(
                f"{change}; read the numerator and denominator rows"
                if moved
                else f"no clear change in {m.denominator} per customer"
            ),
        )

    def _variance_reduction_check(self, m: Metric | Ratio, idx: tuple[int, ...]) -> Check:
        adj, raw = (sum(g.value(idx)[1] for g in means) for means in (self.means_, self.raw_))
        ratio = float(np.sqrt(adj / raw)) if raw > 0 else float("nan")
        worse = ratio > 1.02
        return Check(
            f"variance_reduction[{m.name}]",
            "warn" if worse else "pass",
            {"se_ratio": ratio, "variance_reduction": 1 - ratio**2},
            threshold=1.02,
            message=(
                f"the adjustment made the standard error larger (ratio {ratio:.2f}); use fewer covariates"
                if worse
                else f"the adjustment cut the variance by {max(1 - ratio**2, 0):.0%} (standard error ratio {ratio:.2f})"
            ),
        )
