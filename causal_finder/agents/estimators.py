# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Direct, spillover, total and overall effects from one randomised experiment on a network.

Both estimators answer :class:`~causal_finder.core.query.NetworkEffects`:
the Hudgens-Halloran effects under a Bernoulli allocation at ``saturation``
against ``baseline``. Write ``m(t, s)`` for the mean outcome when a unit's
own treatment is ``t`` and every other unit is treated with probability
``s``. Then

- direct ``= m(1, s) - m(0, s)``: own treatment, neighbours as under ``s``;
- spillover ``= m(0, s) - m(0, b)``: neighbours' treatment, own treatment held at 0;
- total ``= m(1, s) - m(0, b)``;
- overall ``= [s m(1, s) + (1 - s) m(0, s)] - [b m(1, b) + (1 - b) m(0, b)]``.

:class:`HajekExposure` weights each unit by how likely its observed exposure
is under the target allocation relative to the design (Aronow and Samii,
2017, with the design's own exposure probabilities), so it needs no outcome
model but needs the design to produce the exposures the target allocation
would. :class:`ExposureRegression` fits ``Y ~ T + G + T:G (+ covariates)``,
with ``G`` the share of treated neighbours, and needs that model to be right.

Standard errors allow for dependence between units whose exposures share a
randomisation block (a unit's treatment, or its cluster under cluster
designs): the variance sums ``psi_i psi_j`` over every such pair (a
dependency-graph variance; Aronow and Samii, 2017, Section 5; Leung, 2022).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse, stats

from ..core.base import Estimator
from ..core.data import CausalData
from ..core.design import centred, design_matrix, orthonormal
from ..core.graph import Graph
from ..core.query import NetworkEffects, Query
from ..core.result import Assumption, Check, Diagnostics, Result, Uncertainty
from .designs import Design
from .exposure import ExposureMapping, NeighbourCount

__all__ = ["HajekExposure", "ExposureRegression", "NetworkEffectsResult", "dependency_matrix"]

EFFECTS = ("direct", "spillover", "total", "overall")
#: Warn when the target allocation puts more than this share of its mass on exposures the design never produces.
UNSUPPORTED_SHARE = 0.01
#: Warn when an arm's weights have an effective sample size below this share of the arm.
ESS_SHARE = 0.1
#: Cluster designs: warn when more than this share of edges join different clusters (their dependence is ignored).
CROSS_SHARE = 0.3
#: Cluster designs: warn below this many clusters.
MIN_CLUSTERS = 20
#: warn when shared neighbours leave the residuals less than this share of the errors' variance
INDEPENDENT_SHARE = 0.7
#: below this share the data cannot give a standard error
NO_ERROR_SHARE = 0.1
#: warn when less than this share of a target allocation's exposures appears in the data
SEEN_SHARE = 0.8


@dataclass(frozen=True)
class NetworkEffectsResult(Result):
    """Direct, spillover, total and overall effects (``estimate`` is a Series), each with a standard error.

    ``means`` holds the estimated ``m(t, s)`` for the allocations used.
    """

    means: pd.DataFrame | None = field(default=None, repr=False)

    def table(self, level: float = 0.95) -> pd.DataFrame:
        z = stats.norm.ppf(0.5 + level / 2)
        est, se = self.estimate, self.uncertainty.se
        return pd.DataFrame({"estimate": est, "se": se, "lo": est - z * se, "hi": est + z * se})

    def interval(self, effect: str, level: float = 0.95) -> tuple[float, float]:
        row = self.table(level).loc[effect]
        return float(row["lo"]), float(row["hi"])

    def summary(self) -> str:
        lines = [f"{type(self).__name__}: {self.query.query_type} by {self.provenance.method}"]
        q = self.query
        lines.append(f"  allocation: saturation {q.saturation} against baseline {q.baseline}")
        for name, row in self.table().iterrows():
            lines.append(f"  {name}: {row['estimate']:.4g} [{row['lo']:.4g}, {row['hi']:.4g}]")
        lines += [f"  [{c.status.value}] {c.name}: {c.message}" for c in self.diagnostics]
        lines += [f"  assumes {a.name} ({a.status})" for a in self.assumptions]
        return "\n".join(lines)


def dependency_matrix(adjacency, blocks: np.ndarray) -> sparse.csr_matrix:
    """Units ``i`` and ``j`` are dependent when their closed neighbourhoods touch a common randomisation block."""
    a = sparse.csr_matrix(adjacency, dtype=np.float64)
    n = a.shape[0]
    _, b = np.unique(np.asarray(blocks), return_inverse=True)
    M = sparse.csr_matrix((np.ones(n), (np.arange(n), b)), shape=(n, b.max() + 1))
    B = ((a + sparse.identity(n, format="csr")) @ M).astype(bool).astype(np.float64)
    dep = (B @ B.T).astype(bool).astype(np.float64)
    return dep.tocsr()


def _quad(dep: sparse.csr_matrix, psi: np.ndarray) -> float:
    return float(psi @ (dep @ psi))


def _null_space(gram: np.ndarray) -> np.ndarray:
    """Orthonormal columns spanning the directions in which ``gram`` (``X'X``) has no information."""
    w, V = np.linalg.eigh((gram + gram.T) / 2)
    return V[:, w <= 1e-12 * max(w.max(), 0.0)]


class _NetworkEstimator(Estimator):
    """Shared input handling: binary treatment, the network from the data, and the design."""

    def _inputs(self, data: CausalData) -> None:
        t, y = data.treatment, data.outcome
        if t is None or y is None:
            raise ValueError("the data needs treatment= and outcome= roles")
        if data.network is None:
            raise ValueError("network effects need the network: CausalData(..., network=adjacency)")
        a = sparse.csr_matrix(data.network)
        if (a != a.T).nnz or a.diagonal().any():
            raise ValueError("the network must be undirected without self-loops")
        if a.nnz and not np.all(a.data == 1):
            raise ValueError("the network must be 0/1 (weighted networks are not supported)")
        spec = data.specs[t]
        col = data.frame[t].to_numpy()
        if spec.levels is not None and len(spec.levels) == 2 and set(spec.levels) != {0, 1}:
            tv = (col == spec.levels[1]).astype(np.int64)
        else:
            tv = np.asarray(col, dtype=float)
            if not np.isin(tv, (0.0, 1.0)).all():
                raise ValueError(f"treatment {t!r} must be 0/1 for network effects")
            tv = tv.astype(np.int64)
        yv = data.frame[y].to_numpy(dtype=float)
        if np.isnan(yv).any():
            raise ValueError("the outcome has missing values")
        self.design_check_ = None
        if self.design is not None:
            if not isinstance(self.design, Design):
                raise TypeError("design must be a cf.agents design (Bernoulli, ClusterRandomization, ...)")
            if self.design.n != len(data):
                raise ValueError(f"the design is for {self.design.n} units; the data has {len(data)}")
            blocks = self.design.blocks()
            if self.design.describe().startswith("ClusterRandomization"):
                per = pd.Series(tv).groupby(blocks).nunique()
                if (per > 1).any():
                    raise ValueError("under cluster randomisation every unit in a cluster has the same treatment")
        else:
            blocks = np.arange(len(data))
        self.t_, self.y_, self.adj_ = tv, yv, a
        self.deg_ = np.asarray(a.sum(axis=1)).ravel().astype(np.int64)
        self.k_ = np.asarray(a @ tv).ravel().astype(np.int64)
        _, self.blocks_ = np.unique(np.asarray(blocks), return_inverse=True)
        self.n_blocks_ = int(self.blocks_.max()) + 1
        # cluster designs: leave-one-cluster-out jackknife; unit designs: dependency-graph variance
        self.clustered_ = self.n_blocks_ < len(data)
        self.dep_ = None if self.clustered_ else dependency_matrix(a, blocks)
        self.cross_share_ = 0.0
        if self.clustered_:
            coo = sparse.triu(a, 1).tocoo()
            self.cross_share_ = float(np.mean(self.blocks_[coo.row] != self.blocks_[coo.col])) if coo.nnz else 0.0
        self.treatment_, self.outcome_ = t, y
        self.n_ = len(data)

    def _default_query(self) -> Query:
        p = float(np.mean(self.design.treated_probability())) if getattr(self, "design", None) is not None else 0.5
        return NetworkEffects(self.treatment_, self.outcome_, saturation=round(p, 6), baseline=0.0)

    def _check_query(self, query: Query) -> NetworkEffects:
        if not isinstance(query, NetworkEffects):
            raise TypeError(f"{type(self).__name__} answers NetworkEffects queries")
        if query.treatment != self.treatment_ or query.outcome != self.outcome_:
            raise ValueError(
                f"fitted for {self.treatment_!r} -> {self.outcome_!r}, but the query asks about "
                f"{query.treatment!r} -> {query.outcome!r}"
            )
        return query

    @staticmethod
    def _contrasts(s: float, b: float) -> dict[str, dict[tuple[int, float], float]]:
        """Coefficients of each effect on the means ``m(t, allocation)``."""
        out = {
            "direct": {(1, s): 1.0, (0, s): -1.0},
            "spillover": {(0, s): 1.0, (0, b): -1.0},
            "total": {(1, s): 1.0, (0, b): -1.0},
            "overall": {(1, s): s, (0, s): 1 - s, (1, b): -b, (0, b): -(1 - b)},
        }
        merged = {}
        for name, coef in out.items():
            acc: dict = {}
            for key, c in coef.items():
                acc[key] = acc.get(key, 0.0) + c
            merged[name] = {k: v for k, v in acc.items() if v != 0}
        return merged

    def _assumptions(self, mapping: str) -> list[Assumption]:
        return [
            Assumption(
                "treatment assigned by the stated design" if self.design is not None else "treatment as if Bernoulli",
                testable=False,
                status="asserted by user",
                note=self.design.describe() if self.design is not None else "no design given",
            ),
            Assumption(
                "interference only through the exposure mapping",
                testable=False,
                status="assumed",
                note=f"{mapping}; outcomes that depend on neighbours further away (contagion) break it",
            ),
        ]

    def _widened(self, var: float, share: float) -> float:
        """The standard error for a variance whose residuals keep only ``share`` of the errors' variance.

        Never narrower: units that depend on each other with opposite signs can put the share above 1.
        """
        return float(np.sqrt(var / min(share, 1.0))) if share >= NO_ERROR_SHARE else float("nan")

    def _variance_check(self, shares: dict[str, float], unknown: list[str], negative: list[str]) -> Check:
        if not self.clustered_:
            worst = min(shares.values())
            msg = "units are dependent when their neighbourhoods share a randomised unit (distance <= 2)"
            if worst < INDEPENDENT_SHARE:
                name = min(shares, key=shares.get)
                msg += (
                    f"; for {name} the residuals keep {max(worst, 0):.0%} of the errors' variance, "
                    "because few units carry the estimate or many share a neighbour: "
                    + (
                        "no standard error can be given"
                        if worst < NO_ERROR_SHARE
                        else "standard errors are widened for it, but intervals are unreliable"
                    )
                )
            if negative:
                msg += f"; that variance came out negative for {', '.join(negative)}, so independent units were assumed"
            return Check(
                "variance",
                "warn" if worst < INDEPENDENT_SHARE or negative else "pass",
                {"method": "dependency graph", "blocks": self.n_blocks_, "residual_share": worst},
                threshold={"residual_share": INDEPENDENT_SHARE},
                message=msg,
            )
        warn = self.cross_share_ > CROSS_SHARE or self.n_blocks_ < MIN_CLUSTERS or bool(unknown)
        msg = (
            f"leave-one-cluster-out jackknife over {self.n_blocks_} clusters; "
            f"{self.cross_share_:.1%} of edges join different clusters"
        )
        if self.cross_share_ > CROSS_SHARE:
            msg += "; dependence across clusters is ignored, so intervals may be too narrow"
        if self.n_blocks_ < MIN_CLUSTERS:
            msg += f"; with fewer than {MIN_CLUSTERS} clusters intervals are unreliable"
        if unknown:
            msg += f"; one cluster alone carries {', '.join(unknown)}: no standard error can be given"
        return Check(
            "variance",
            "warn" if warn else "pass",
            {"method": "cluster jackknife", "clusters": self.n_blocks_, "share_edges_across": self.cross_share_},
            threshold={"share_edges_across": CROSS_SHARE, "clusters": MIN_CLUSTERS},
            message=msg,
        )

    @staticmethod
    def _jackknife_se(reps: np.ndarray) -> float:
        G = len(reps)
        return float(np.sqrt((G - 1) / G * np.sum((reps - reps.mean()) ** 2)))

    def _result(
        self, query, est: dict, se: dict, means: pd.DataFrame, checks, assumptions, kind: str, shares: dict, negative=()
    ):
        se = {k: v if np.isfinite(est[k]) else float("nan") for k, v in se.items()}
        unknown = [k for k in EFFECTS if np.isfinite(est[k]) and np.isnan(se[k])]
        checks = [*checks, self._variance_check(shares, unknown, list(negative))]
        if self.clustered_:
            kind = "cluster jackknife"
        diag = Diagnostics()
        for c in checks:
            if c is not None:
                diag.add(c)
        est_s = pd.Series({k: float(est[k]) for k in EFFECTS}, name="estimate")
        se_s = pd.Series({k: float(se[k]) for k in EFFECTS}, name="se")
        return NetworkEffectsResult(
            query=query,
            estimate=est_s,
            uncertainty=Uncertainty(se=se_s, kind=kind, estimate=est_s),
            diagnostics=diag,
            assumptions=tuple(assumptions),
            provenance=self._provenance(),
            means=means,
        )


class HajekExposure(_NetworkEstimator):
    """Hajek (ratio) inverse-probability estimator of network effects, reweighted to the target allocation.

    For own treatment ``t`` and target saturation ``s``, each unit with
    ``T_i = t`` gets weight ``P_s(L_i) / P_design(T_i = t, L_i)``, where
    ``L_i`` is its exposure level. The design's probabilities come from the
    design (exact for Bernoulli and complete randomisation, Monte Carlo with
    ``n_draws`` otherwise). Needs the design to give every exposure the
    target allocation would give; the ``overlap`` check reports how much of
    the target lies outside the design's support. A Bernoulli design with
    moderate ``p`` rarely leaves a well-connected unit with no treated
    neighbour, so spillover against ``baseline=0`` needs a design with
    untreated clusters (``TwoStageSaturation``).
    """

    def __init__(
        self,
        design: Design,
        exposure: ExposureMapping | None = None,
        n_draws: int = 10_000,
        random_state: int | None = 0,
    ) -> None:
        self.design = design
        self.exposure = exposure
        self.n_draws = n_draws
        self.random_state = random_state

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        if self.design is None:
            raise ValueError("HajekExposure needs the design that assigned the treatment")
        self._inputs(data)
        self.mapping_ = self.exposure if self.exposure is not None else NeighbourCount()
        key = (self.adj_.indptr.tobytes(), self.adj_.indices.tobytes(), self.n_draws, self.random_state)
        cache = getattr(self, "_table_cache", None)
        # refits on the same design and network reuse the probabilities
        if cache is not None and cache[0] is self.design and cache[1] == key:
            tab = cache[2]
        else:
            tab = self.design.exposure_probabilities(self.adj_, self.n_draws, self.random_state)
            self._table_cache = (self.design, key, tab)
        self.table_method_ = tab.method
        D = tab.prob.shape[2] - 1
        self.D_ = D
        self.pd_ = self.mapping_.aggregate(tab.prob, self.deg_)  # n x 2 x L
        self.support_ = self.mapping_.aggregate(tab.support.astype(float), self.deg_) > 0
        self.level_ = self.mapping_.level(self.k_, self.deg_)

    def _mean(self, t: int, s: float) -> tuple[float, np.ndarray, dict]:
        n = self.n_
        target = self.mapping_.target(self.deg_, s, self.D_)  # n x L
        rows = np.arange(n)
        p_obs = self.pd_[rows, t, self.level_]
        own = self.t_ == t
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(own & (p_obs > 0), target[rows, self.level_] / p_obs, 0.0)
        abar = a.mean()
        unsupported = float(np.sum(np.where(~self.support_[:, t, :], target, 0.0)) / n)
        info = {"unsupported_target_mass": unsupported, "n_arm": int(own.sum())}
        chance = self.pd_[own, t, :].sum(axis=1)  # of this own treatment, whatever the exposure
        info["target_mass_seen"] = float(a.sum() / np.sum(1 / chance)) if own.any() else 0.0
        if abar <= 0:
            info["ess"] = 0.0
            if self.clustered_:
                info["reps"] = np.full(self.n_blocks_, np.nan)
            return float("nan"), np.zeros(n), info
        centre = self.y_.mean()  # keeps the digits of an outcome far from zero
        y = self.y_ - centre
        m = float(np.sum(a * y) / np.sum(a))
        psi = a * (y - m) / abar
        w = a[own]
        info["ess"] = float(w.sum() ** 2 / np.sum(w**2)) if np.any(w > 0) else 0.0
        if self.clustered_:
            A = np.bincount(self.blocks_, weights=a, minlength=self.n_blocks_)
            AY = np.bincount(self.blocks_, weights=a * y, minlength=self.n_blocks_)
            rest = A.sum() - A
            alone = rest <= 1e-12 * A.sum()  # one cluster holds every unit of this mean: no jackknife
            info["reps"] = np.where(alone, np.nan, (AY.sum() - AY) / np.where(alone, 1.0, rest))
        info["weights"], info["target"] = a, target
        return m + centre, psi, info

    def _residual_share(self, coef: dict, infos: dict, dep: sparse.csr_matrix) -> float:
        """Expected variance estimate under the dependency pattern ``dep`` over the true one.

        Taken as if the errors were independent with equal variance.
        Residuals are taken from each weighted mean, so they are smaller than the errors and sum to zero over any
        set of units that all depend on each other.
        """
        ks = [k for k in coef if "weights" in infos[k]]
        W = np.column_stack([infos[k]["weights"] / infos[k]["weights"].sum() for k in ks])
        U = W * np.array([coef[k] for k in ks])
        c = U.sum(axis=1)
        DU = dep @ U
        expected = c @ c - 2 * np.sum((W * c[:, None]) * DU) + np.sum((W.T @ W) * (U.T @ DU))
        return float(expected / (c @ c)) if c @ c > 0 else 1.0

    def _estimate(self, query: Query) -> Result:
        q = self._check_query(query)
        s, b = float(q.saturation), float(q.baseline)
        coefs = self._contrasts(s, b)
        keys = sorted({k for c in coefs.values() for k in c})
        means, psis_m, infos = {}, {}, {}
        for key in keys:
            means[key], psis_m[key], infos[key] = self._mean(*key)
        est, se, shares, untold, negative = {}, {}, {}, [], []
        n = self.n_
        for name, c in coefs.items():
            est[name] = sum(v * means[k] for k, v in c.items())
            if np.isfinite(est[name]) and self._untold(c, infos):
                est[name] = float("nan")
                untold.append(name)
            if not c or not np.isfinite(est[name]):  # nothing to compare, or a mean that cannot be estimated
                se[name], shares[name] = 0.0, 1.0
                continue
            if self.clustered_:
                se[name] = self._jackknife_se(sum(v * infos[k]["reps"] for k, v in c.items()))
            else:
                psi = sum(v * psis_m[k] for k, v in c.items())
                shares[name] = share = self._residual_share(c, infos, self.dep_)
                var = _quad(self.dep_, psi) / n**2
                if var < 0 and share >= NO_ERROR_SHARE:  # the pattern is not positive semi-definite: use independence
                    alone = sparse.identity(n, format="csr")
                    var, share = _quad(alone, psi) / n**2, self._residual_share(c, infos, alone)
                    negative.append(name)
                se[name] = self._widened(var, share)
        checks = self._overlap_checks(infos, untold)
        table = pd.DataFrame(
            [
                {"own_treatment": k[0], "allocation": k[1], "mean": means[k]}
                | {a: b for a, b in infos[k].items() if a not in ("reps", "weights", "target")}
                for k in keys
            ]
        )
        return self._result(
            q,
            est,
            se,
            table,
            checks,
            self._assumptions(self.mapping_.describe()),
            "design-based (dependency graph)",
            shares,
            negative,
        )

    def _untold(self, coef: dict, infos: dict) -> bool:
        """True if the data say nothing about an effect because all units of an own treatment have one exposure.

        They then have one mean for every allocation: it says nothing about the difference between two allocations
        (spillover), nor about an allocation that rarely gives that exposure. Nothing is lost if both allocations give
        every unit the same exposures (when no unit has neighbours).
        """
        for t in (0, 1):
            ks = [k for k in coef if k[0] == t]
            if not ks or np.ptp(self.level_[self.t_ == t]) > 0:
                continue
            if min(infos[k]["target_mass_seen"] for k in ks) < SEEN_SHARE:
                return True
            differ = any(not np.allclose(infos[k]["target"], infos[ks[0]]["target"]) for k in ks)
            if differ and {k[0] for k in coef} == {t}:
                return True
        return False

    def _overlap_checks(self, infos: dict, untold: list[str]) -> list[Check]:
        worst_unsup = max(v["unsupported_target_mass"] for v in infos.values())
        empty = [k for k, v in infos.items() if v["ess"] == 0]
        seen = min(v["target_mass_seen"] for v in infos.values())
        ess_ratio = min((v["ess"] / v["n_arm"]) if v["n_arm"] else 0.0 for v in infos.values())
        out = []
        if empty:
            status, msg = (
                "fail",
                (
                    f"no unit has an exposure the target allocation gives for {sorted(empty)} (own treatment, "
                    "allocation); that mean cannot be estimated from this design"
                ),
            )
        elif untold:
            status = "fail"
            msg = (
                "all units with the same own treatment have the same exposure in these data, which say nothing about "
                f"an allocation with other exposures: no estimate of {', '.join(untold)}; at least {seen:.0%} of each "
                "allocation's exposures appear"
            )
        elif worst_unsup > UNSUPPORTED_SHARE:
            status, msg = (
                "warn",
                (
                    f"{worst_unsup:.1%} of the target allocation's exposure mass is never produced by the design; "
                    "the estimate leaves those exposures out and is biased if outcomes differ there"
                ),
            )
        elif seen < SEEN_SHARE:
            status, msg = (
                "warn",
                (
                    f"only {seen:.0%} of a target allocation's exposures appear in these data; the estimate leaves "
                    "the rest out and is biased if outcomes differ there"
                ),
            )
        else:
            status, msg = "pass", f"at most {worst_unsup:.2%} of the target exposure mass lies outside the design"
        out.append(
            Check(
                "network_overlap",
                status,
                {f"{k[0]}@{k[1]}": v["unsupported_target_mass"] for k, v in infos.items()},
                threshold=UNSUPPORTED_SHARE,
                message=msg + f" (design probabilities: {self.table_method_})",
            )
        )
        out.append(
            Check(
                "effective_sample_size",
                "warn" if ess_ratio < ESS_SHARE else "pass",
                {f"{k[0]}@{k[1]}": v["ess"] for k, v in infos.items()},
                threshold=ESS_SHARE,
                message=(
                    f"the weights leave as few as {ess_ratio:.1%} of an arm's units effectively; intervals may be "
                    "unreliable"
                    if ess_ratio < ESS_SHARE
                    else f"the weights keep at least {ess_ratio:.1%} of each arm's units effectively"
                ),
            )
        )
        return out


class ExposureRegression(_NetworkEstimator):
    """Least squares on own treatment, the share of treated neighbours and their interaction.

    ``Y = b0 + b1 T + b2 G + b3 T G + gamma' (X - mean X) + e``, with ``G``
    the share of treated neighbours (0 for units without neighbours). Under
    a Bernoulli allocation at ``s`` the expected share is ``s`` for every
    unit with neighbours, so ``m(t, s) = b0 + b1 t + (b2 + b3 t) s q`` with
    ``q`` the share of units with neighbours. Right when the outcome is
    linear in the share; covariates only add precision. The design (if
    given) sets the dependence used in the standard errors.

    An effect the data do not identify is NaN, and the ``identification``
    check fails: when whole clusters without outside links are treated, a
    unit's own treatment and its neighbours' always move together, so only
    everyone treated against nobody treated can be compared.
    """

    def __init__(self, design: Design | None = None, covariates=None) -> None:
        self.design = design
        self.covariates = covariates

    def _fit(self, data: CausalData, graph: Graph | None) -> None:
        self._inputs(data)
        covs = tuple(self.covariates) if self.covariates is not None else tuple(data.covariates)
        Xc, names = design_matrix(data, covs)
        Xc = centred(Xc)
        g = np.divide(self.k_, self.deg_, out=np.zeros(self.n_), where=self.deg_ > 0)
        t = self.t_.astype(float)
        X = np.column_stack([np.ones(self.n_), t, g, t * g, Xc])
        # An orthonormal basis of the covariates: large units or near-copies would hide the other columns. The first
        # four columns can be equal by design, as when whole clusters are treated: see `unidentified_`.
        T = np.eye(X.shape[1])
        T[4:, 4:] = orthonormal(Xc)[1] * np.sqrt(self.n_)
        Xs = X @ T
        bread = np.linalg.pinv(Xs.T @ Xs)
        centre = self.y_.mean()  # keeps the digits of an outcome far from zero
        yc = self.y_ - centre
        beta = bread @ Xs.T @ yc
        resid = yc - Xs @ beta
        self.unidentified_ = _null_space(Xs.T @ Xs)
        self.fragile_ = self.unidentified_  # directions no longer identified once some cluster is left out
        if self.clustered_:
            G = self.n_blocks_
            XtX, Xty = Xs.T @ Xs, Xs.T @ yc
            reps = np.empty((G, X.shape[1]))
            lost = [self.unidentified_]
            for g in range(G):
                m = self.blocks_ == g
                left = XtX - Xs[m].T @ Xs[m]
                reps[g] = np.linalg.lstsq(left, Xty - Xs[m].T @ yc[m], rcond=None)[0]
                lost.append(_null_space(left))
            self.fragile_ = np.hstack(lost)
            dev = reps - reps.mean(axis=0)
            cov = (G - 1) / G * dev.T @ dev
        else:
            Xe = Xs * resid[:, None]
            meat = Xe.T @ (self.dep_ @ Xe)
            w, V = np.linalg.eigh((meat + meat.T) / 2)  # the dependency pattern is not positive semi-definite
            cov = bread @ ((V * np.clip(w, 0, None)) @ V.T) @ bread
        beta[0] += centre
        self.beta_, self.beta_cov_, self.bread_, self.Xs_, self.T_ = beta, cov, bread, Xs, T
        self.coef_ = T @ beta
        self.cov_ = T @ cov @ T.T
        self.feature_names_ = ["intercept", "treated", "share_treated_neighbours", "treated:share", *names]
        self.q_ = float(np.mean(self.deg_ > 0))
        self.X_, self.resid_ = X, resid

    def _contrast(self, vec: np.ndarray) -> tuple[float, float, float]:
        """Estimate, standard error and residual share of ``vec @ coef_``; NaN where the data do not identify it."""
        v = self.T_.T @ vec

        def moves(directions: np.ndarray) -> bool:
            return bool(np.any(np.abs(v @ directions) > 1e-6 * np.linalg.norm(v)))

        if not v.any():
            return 0.0, 0.0, 1.0
        if moves(self.unidentified_):
            return float("nan"), float("nan"), 1.0
        est, var = float(v @ self.beta_), max(float(v @ self.beta_cov_ @ v), 0.0)
        if self.clustered_:
            return est, float("nan") if moves(self.fragile_) else float(np.sqrt(var)), 1.0
        # Residuals are smaller than the errors: compare the two if the errors were independent with equal variance.
        c = self.Xs_ @ (self.bread_ @ v)
        A = self.Xs_ * c[:, None]
        share = 1.0 - float(np.sum(self.bread_ * (A.T @ (self.dep_ @ A)))) / float(c @ c)
        return est, self._widened(var, share), share

    def _mean_coef(self, t: int, s: float) -> np.ndarray:
        c = np.zeros(len(self.coef_))
        c[0] = 1.0
        c[1] = t
        c[2] = s * self.q_
        c[3] = t * s * self.q_
        return c

    def _estimate(self, query: Query) -> Result:
        q = self._check_query(query)
        s, b = float(q.saturation), float(q.baseline)
        coefs = self._contrasts(s, b)
        est, se, shares = {}, {}, {}
        keys = sorted({k for c in coefs.values() for k in c})
        for name, c in coefs.items():
            vec = sum((v * self._mean_coef(*k) for k, v in c.items()), np.zeros(len(self.coef_)))
            est[name], se[name], shares[name] = self._contrast(vec)
        means = pd.DataFrame(
            [{"own_treatment": k[0], "allocation": k[1], "mean": self._contrast(self._mean_coef(*k))[0]} for k in keys]
        )
        lost = [k for k in EFFECTS if np.isnan(est[k])]
        if lost:
            told = (
                f"the data do not identify: {', '.join(lost)}; own treatment and the neighbours' treated share do not "
                "vary separately (or not at all). A two-stage design, or links between clusters, would"
            )
        else:
            told = "own treatment and the neighbours' treated share vary separately enough for every effect"
        g = self.X_[:, 2]
        checks = [
            Check(
                "share_range",
                "warn" if not (g.min() <= s <= g.max() and g.min() <= b <= g.max()) else "pass",
                {"min_share": float(g.min()), "max_share": float(g.max())},
                message="the allocations lie within the observed shares of treated neighbours"
                if g.min() <= s <= g.max() and g.min() <= b <= g.max()
                else "an allocation lies outside the observed shares of treated neighbours; the linear model "
                "extrapolates",
            ),
            Check("identification", "fail" if lost else "pass", {"not_identified": lost}, message=told),
        ]
        assumptions = self._assumptions("share of treated neighbours, linear") + [
            Assumption("the outcome is linear in the share of treated neighbours", testable=True, status="assumed")
        ]
        kind = "model-based (dependency-graph sandwich)"
        return self._result(q, est, se, means, checks, assumptions, kind, shares)

    def coefficients(self) -> pd.DataFrame:
        self._check_fitted()
        rows = [self._contrast(e)[:2] for e in np.eye(len(self.coef_))]
        return pd.DataFrame(rows, columns=["coef", "se"], index=self.feature_names_)
