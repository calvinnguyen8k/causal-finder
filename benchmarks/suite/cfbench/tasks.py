# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The tasks of the suite: data, roles and truth for one seed.

Version 2 holds every version 1 task unchanged and adds ``ato-weak-overlap``
(the data of ``ate-weak-overlap``, scored against the overlap-weighted effect).

Every task returns a :class:`TaskData` in one canonical, numeric layout
(covariates, treatment ``t`` coded 0 for control, outcome ``y``), so that every
library sees exactly the same numbers. A change to a task's data or scoring
makes a new suite version; ``v1`` stays reproducible (``snapshot.py`` keeps
checksums).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

import causal_finder as cf
from causal_finder.simulate import SCM, Bernoulli, Custom, Gaussian, Linear, Logistic, simulate
from causal_finder.simulate.worlds import campaign_2x2, churn, nba_nbo
from causal_finder.simulate.worlds.nba_nbo import OFFERS, expected_outcomes


@dataclass
class TaskData:
    """One seed of one task.

    ``frame``: the observed data in the canonical layout (plus ``split`` =
    ``"train"``/``"test"`` where scoring is on held-out rows). ``truth``:
    scalars (true effects) and, for CATE and uplift tasks, a per-row frame
    under ``"rows"``. ``graph``: the true graph of a discovery task.
    """

    task: str
    seed: int
    family: str
    frame: pd.DataFrame
    covariates: list[str]
    arms: list[str] = field(default_factory=lambda: ["control", "treated"])
    truth: dict[str, Any] = field(default_factory=dict)
    graph: cf.Graph | None = None

    @property
    def train(self) -> np.ndarray:
        if "split" not in self.frame:
            return np.arange(len(self.frame))
        return np.flatnonzero(self.frame["split"].to_numpy() == "train")

    @property
    def test(self) -> np.ndarray:
        if "split" not in self.frame:
            return np.arange(len(self.frame))
        return np.flatnonzero(self.frame["split"].to_numpy() == "test")


@dataclass(frozen=True)
class Task:
    name: str
    family: str  # "ate", "ato", "cate", "uplift", "campaign", "discovery"
    description: str
    primary: str  # the metric the leaderboard ranks on
    lower_is_better: bool
    make: Callable[[int], TaskData]
    # real-data track: seed 0 is the full dataset (reported, not averaged), other seeds are subsamples
    full_data: bool = False
    # correlation between two seeds' scores for the same method, used to widen the paired interval
    # (Nadeau and Bengio, 2003); 0 when seeds are independent draws, as in the simulated tasks
    seed_correlation: float = 0.0


def _split(n: int, seed: int, test_share: float = 0.3) -> np.ndarray:
    rng = np.random.default_rng([seed, 7])
    s = np.full(n, "train", dtype=object)
    s[rng.permutation(n)[: int(round(test_share * n))]] = "test"
    return s


def _one_hot(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    levels = sorted(pd.unique(frame[col]), key=str)
    out = frame.drop(columns=col)
    for lv in levels[1:]:
        out[f"{col}={lv}"] = (frame[col] == lv).astype(float)
    return out


# ---------------------------------------------------------------------- ATE
def _churn_ate(seed: int, hidden: float) -> TaskData:
    ds = churn(n=4_000, offers=("none", "fee_waiver"), hidden_confounding=hidden, random_state=seed)
    f = ds.data.frame
    po = ds.truth.potential_outcomes("offer", "churned_6m", arms=["fee_waiver", "none"])
    covs = ["tenure", "segment", "log_balance", "engagement"]
    X = _one_hot(f[covs], "segment")
    frame = X.assign(t=(f["offer"] == "fee_waiver").astype(int).to_numpy(), y=f["churned_6m"].astype(float).to_numpy())
    truth = {"ate": float((po["fee_waiver"] - po["none"]).mean())}
    return TaskData("", seed, "ate", frame.reset_index(drop=True), list(X.columns), ["none", "fee_waiver"], truth)


def ate_churn_confounded(seed: int) -> TaskData:
    td = _churn_ate(seed, 0.0)
    td.task = "ate-churn-confounded"
    return td


def ate_hidden_confounder(seed: int) -> TaskData:
    td = _churn_ate(seed, 0.5)
    td.task = "ate-hidden-confounder"
    return td


WEAK_OVERLAP_K = 3.0


def _weak_overlap_world(seed: int):
    k = WEAK_OVERLAP_K
    mechs = {
        "x1": Linear({}, noise=Gaussian(1.0)),
        "x2": Linear({}, noise=Gaussian(1.0)),
        "x3": Bernoulli(0.4),
        "x4": Linear({}, noise=Gaussian(1.0)),
    }
    mechs["t"] = Custom(
        lambda pa, e: (k * (0.8 * pa["x1"] - 0.5 * pa["x2"]) + 0.5 * pa["x3"] - 0.3 + e > 0).astype(np.int64),
        parents=("x1", "x2", "x3"),
        noise=Logistic(1.0),
        kind="binary",
    )

    def y_fn(pa, e):
        t, x1, x2, x3 = pa["t"], pa["x1"], pa["x2"], pa["x3"]
        return 1 + t * (2 + x1) + x1 + 0.5 * x2 - x3 + np.sin(2 * x1) + x2**2 / 2 + e

    mechs["y"] = Custom(y_fn, parents=("t", "x1", "x2", "x3"), noise=Gaussian(1.0))
    ds = simulate(SCM(mechs), 4_000, seed, treatment="t", outcome="y", covariates=["x1", "x2", "x3", "x4"])
    f = ds.data.frame
    covs = ["x1", "x2", "x3", "x4"]
    frame = f[covs].astype(float).assign(t=f["t"].astype(int), y=f["y"].astype(float))
    propensity = special.expit(k * (0.8 * f["x1"] - 0.5 * f["x2"]) + 0.5 * f["x3"] - 0.3).to_numpy()
    return ds, frame, covs, propensity


def ate_weak_overlap(seed: int) -> TaskData:
    """Propensities pushed towards 0 and 1 (overlap factor 3), outcome non-linear in the covariates."""
    ds, frame, covs, propensity = _weak_overlap_world(seed)
    truth = {
        "ate": float(ds.truth.ate(cf.ATE("t", "y"))),
        "propensity_min": float(propensity.min()),
    }
    return TaskData("ate-weak-overlap", seed, "ate", frame.reset_index(drop=True), covs, ["control", "treated"], truth)


def ato_weak_overlap(seed: int) -> TaskData:
    """The data of ``ate-weak-overlap``; truth: the sample overlap-weighted effect (ATO, suite v2).

    ``ATO = sum h (Y(1) - Y(0)) / sum h`` with ``h = e (1 - e)`` and ``e`` the true propensity, in closed
    form (the treatment mechanism is logistic); it equals ``Truth.ate(ATE(population="overlap"))`` up to
    that method's Monte Carlo error.
    """
    ds, frame, covs, e = _weak_overlap_world(seed)
    po = ds.truth.potential_outcomes("t", "y", (1, 0))
    h = e * (1 - e)
    truth = {
        "ato": float(np.sum(h * (po[1] - po[0]).to_numpy()) / np.sum(h)),
        "ate": float(ds.truth.ate(cf.ATE("t", "y"))),
        "propensity_min": float(e.min()),
    }
    return TaskData("ato-weak-overlap", seed, "ato", frame.reset_index(drop=True), covs, ["control", "treated"], truth)


# ---------------------------------------------------------------------- CATE and uplift
NBO_COVS = ["age", "log_income", "digital", "products_held"]


def cate_nbo_multiarm(seed: int) -> TaskData:
    ds = nba_nbo(n=8_000, random_state=seed)
    f = ds.data.frame
    code = {o: i for i, o in enumerate(OFFERS)}
    frame = (
        f[NBO_COVS]
        .astype(float)
        .assign(t=f["offer"].map(code).astype(int).to_numpy(), y=f["converted"].astype(float).to_numpy())
    )
    frame["split"] = _split(len(frame), seed)
    exp = expected_outcomes(f[NBO_COVS], outcome="converted")
    rows = pd.DataFrame({f"cate_{o}": (exp[o] - exp["none"]).to_numpy() for o in OFFERS[1:]})
    rows["p_none"] = exp["none"].to_numpy()
    td = TaskData("cate-nbo-multiarm", seed, "cate", frame.reset_index(drop=True), list(NBO_COVS), list(OFFERS))
    td.truth = {"rows": rows}
    return td


def uplift_random_campaign(seed: int) -> TaskData:
    ds = nba_nbo(n=16_000, randomized=True, random_state=seed)
    f = ds.data.frame
    keep = f["offer"].isin(["none", "credit_card"]).to_numpy()
    f = f[keep]
    frame = (
        f[NBO_COVS]
        .astype(float)
        .assign(t=(f["offer"] == "credit_card").astype(int).to_numpy(), y=f["converted"].astype(float).to_numpy())
    )
    frame = frame.reset_index(drop=True)
    frame["split"] = _split(len(frame), seed)
    exp = expected_outcomes(f[NBO_COVS], outcome="converted")
    rows = pd.DataFrame({"uplift": (exp["credit_card"] - exp["none"]).to_numpy()})
    td = TaskData("uplift-random-campaign", seed, "uplift", frame, list(NBO_COVS), ["none", "credit_card"])
    td.truth = {"rows": rows}
    return td


# ---------------------------------------------------------------------- campaign
CAMPAIGN_COVS = ["value", "tenure", "engagement", "activity"]


def campaign_2x2_contaminated(seed: int) -> TaskData:
    """Rule versus model, 30% holdouts; 10% (rule) and 15% (model) of holdouts contacted anyway,
    mostly customers likely to convert."""
    ds = campaign_2x2(
        n_base=40_000,
        volume=4_000,
        holdout_share=0.3,
        contamination={"rule": 0.10, "model": 0.15},
        contamination_by="baseline",
        random_state=seed,
    )
    f = ds.data.frame
    frame = (
        f[CAMPAIGN_COVS]
        .astype(float)
        .assign(
            arm=f["selection_arm"].to_numpy(),
            z=(f["group"] == "campaign").astype(int).to_numpy(),
            t=f["contacted"].astype(int).to_numpy(),
            y=f["converted"].astype(float).to_numpy(),
        )
    )
    pa = ds.truth.per_arm
    truth = {
        "itt_rule": float(pa.loc["rule", "itt"]),
        "itt_model": float(pa.loc["model", "itt"]),
        "cace_rule": float(pa.loc["rule", "cace"]),
        "cace_model": float(pa.loc["model", "cace"]),
        "model_effect": float(ds.truth.interaction["itt"]),
    }
    return TaskData(
        "campaign-2x2-contaminated",
        seed,
        "campaign",
        frame.reset_index(drop=True),
        CAMPAIGN_COVS,
        ["not contacted", "contacted"],
        truth,
    )


# ---------------------------------------------------------------------- discovery
def _discovery(seed: int, noise: str, name: str, target: str) -> TaskData:
    dag = cf.simulate.random_dag(10, 2.0, random_state=seed)
    scm = cf.simulate.linear_gaussian_scm(dag, noise=noise, random_state=seed)
    ds = simulate(scm, 1_000, random_state=seed + 10_000)
    # rename the nodes in a random order: their names (x0, x1, ...) follow the causal order
    old = list(dag.nodes) if not isinstance(dag.nodes, frozenset) else sorted(dag.nodes)
    perm = np.random.default_rng([seed, 3]).permutation(len(old))
    rename = {o: f"v{perm[i]}" for i, o in enumerate(sorted(old))}
    frame = ds.data.frame[sorted(old)].rename(columns=rename)
    frame = frame[sorted(frame.columns, key=lambda c: int(c[1:]))].astype(float)
    truth_graph = dag.to_cpdag() if target == "cpdag" else dag
    edges = [(rename[e.u], rename[e.v], e.type) for e in truth_graph.edges]
    graph = cf.Graph(list(frame.columns), edges)
    td = TaskData(name, seed, "discovery", frame.reset_index(drop=True), list(frame.columns), arms=[], graph=graph)
    td.truth = {"target": target}
    return td


def discovery_linear_gaussian(seed: int) -> TaskData:
    return _discovery(seed, "gaussian", "discovery-linear-gaussian", "cpdag")


def discovery_linear_nongaussian(seed: int) -> TaskData:
    return _discovery(seed, "uniform", "discovery-linear-nongaussian", "dag")


TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "ate-churn-confounded",
            "ate",
            "churn world, fee waiver versus nothing, observed confounding; ATE on the 6-month churn rate",
            "abs_error",
            True,
            ate_churn_confounded,
        ),
        Task(
            "ate-weak-overlap",
            "ate",
            "propensities near 0 and 1, outcome non-linear in the covariates; ATE (true value about 2)",
            "abs_error",
            True,
            ate_weak_overlap,
        ),
        Task(
            "ato-weak-overlap",
            "ato",
            "the data of ate-weak-overlap; overlap-weighted effect (ATO), weights e (1 - e) (suite v2)",
            "abs_error",
            True,
            ato_weak_overlap,
        ),
        Task(
            "ate-hidden-confounder",
            "ate",
            "churn world with a hidden confounder (strength 0.5): every backdoor method is biased",
            "abs_error",
            True,
            ate_hidden_confounder,
        ),
        Task(
            "cate-nbo-multiarm",
            "cate",
            "next-best-offer world, four arms, observational; CATE of each offer versus none on held-out rows",
            "pehe",
            True,
            cate_nbo_multiarm,
        ),
        Task(
            "uplift-random-campaign",
            "uplift",
            "next-best-offer world, credit card versus nothing, randomised; uplift ranking on held-out rows",
            "qini_true",
            False,
            uplift_random_campaign,
        ),
        Task(
            "campaign-2x2-contaminated",
            "campaign",
            "rule versus model campaign test with targeted holdout contamination; ITT, CACE and model effect",
            "abs_error_model_effect",
            True,
            campaign_2x2_contaminated,
        ),
        Task(
            "discovery-linear-gaussian",
            "discovery",
            "random linear-Gaussian SCM, 10 nodes, 1,000 rows; CPDAG",
            "shd",
            True,
            discovery_linear_gaussian,
        ),
        Task(
            "discovery-linear-nongaussian",
            "discovery",
            "random linear SCM with uniform noise, 10 nodes, 1,000 rows; DAG",
            "shd",
            True,
            discovery_linear_nongaussian,
        ),
    )
}


def all_tasks() -> dict[str, Task]:
    """The simulated tasks (this suite version) and the real-data track's tasks."""
    from .real.tasks import REAL_TASKS

    return {**TASKS, **REAL_TASKS}


def make(task: str, seed: int) -> TaskData:
    return all_tasks()[task].make(seed)
