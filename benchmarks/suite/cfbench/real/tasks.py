# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The real-data track's tasks (r1): data, roles and truth for one seed, in the suite's canonical layout.

Seeds are draws of something random by design (docs/design.md, Section 9.2.2):

- LaLonde and Sachs: seed 0 is the full dataset, other seeds a stratified
  80% subsample without replacement (with replacement would put copies of one
  person into both halves of a cross-fitting split);
- IHDP: seed ``s`` is outcome realisation ``s - 999`` (1000 is realisation
  1); realisations 51 to 100 (seeds 1050 to 1099) are held back;
- Hillstrom: a different 70/30 split, or a different draw of the observational
  sample (OSRCT), per seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special

from ..tasks import Task, TaskData, _split
from . import data

SUBSAMPLE = 0.8


def _subsample(groups: np.ndarray, seed: int) -> np.ndarray:
    """Row indices of a stratified ``SUBSAMPLE`` share of each group, in their original order (seed 0: all)."""
    if seed == 0:
        return np.arange(len(groups))
    rng = np.random.default_rng([seed, 13])
    keep = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        keep.append(rng.choice(idx, size=int(round(SUBSAMPLE * len(idx))), replace=False))
    return np.sort(np.concatenate(keep))


# ---------------------------------------------------------------------- LaLonde
def _lalonde(task: str, treated_group: str, controls: str, seed: int) -> TaskData:
    g = data.lalonde()
    a, b = g[treated_group], g[controls]
    frame = pd.concat([a.assign(t=1), b.assign(t=0)], ignore_index=True).rename(columns={"re78": "y"})
    source = pd.DataFrame(
        {"file": [data.LALONDE_FILES[treated_group]] * len(a) + [data.LALONDE_FILES[controls]] * len(b)}
    ).assign(row=np.r_[np.arange(len(a)), np.arange(len(b))])
    keep = _subsample(frame["t"].to_numpy(), seed)
    frame = frame[[*data.LALONDE_COVARIATES, "t", "y"]].iloc[keep].reset_index(drop=True)
    if treated_group == "treated":
        truth = data.lalonde_experiment()
    else:  # experimental controls against survey controls: no one was trained, the effect is 0
        truth = {"att": 0.0, "att_se": 0.0}
    arms = ["survey control", "NSW treated" if treated_group == "treated" else "NSW control"]
    truth["source_rows"] = source.iloc[keep].reset_index(drop=True)
    return TaskData(task, seed, "att", frame, list(data.LALONDE_COVARIATES), arms, truth)


def lalonde_att_cps(seed: int) -> TaskData:
    return _lalonde("lalonde-att-cps", "treated", "cps", seed)


def lalonde_att_psid(seed: int) -> TaskData:
    return _lalonde("lalonde-att-psid", "treated", "psid", seed)


def lalonde_zero_cps(seed: int) -> TaskData:
    return _lalonde("lalonde-zero-cps", "control", "cps", seed)


def lalonde_zero_psid(seed: int) -> TaskData:
    return _lalonde("lalonde-zero-psid", "control", "psid", seed)


# ---------------------------------------------------------------------- IHDP
IHDP_FIRST_SEED = 1000
IHDP_HELD_BACK = tuple(range(1050, 1100))


def _ihdp_frame(seed: int) -> pd.DataFrame:
    r = seed - IHDP_FIRST_SEED + 1
    if not 1 <= r <= data.IHDP_REALISATIONS:
        raise ValueError(f"IHDP seeds run from {IHDP_FIRST_SEED} to {IHDP_FIRST_SEED + 99}")
    return data.ihdp(r)


def ihdp_cate(seed: int) -> TaskData:
    """CATE on the held-out children (the files' own test split, 75 per realisation)."""
    f = _ihdp_frame(seed)
    frame = f[[*data.IHDP_COVARIATES, "t", "y", "split"]].copy()
    rows = pd.DataFrame({"cate_treated": (f["mu1"] - f["mu0"]).to_numpy(), "p_none": f["mu0"].to_numpy()})
    td = TaskData("ihdp-cate", seed, "cate", frame, list(data.IHDP_COVARIATES), ["control", "treated"])
    td.truth = {"rows": rows}
    return td


def ihdp_ate(seed: int) -> TaskData:
    """The sample ATE of all 747 children, mean of ``mu1 - mu0`` (no split: estimating it is not training)."""
    f = _ihdp_frame(seed)
    frame = f[[*data.IHDP_COVARIATES, "t", "y"]].copy()
    truth = {"ate": float((f["mu1"] - f["mu0"]).mean()), "att": float((f["mu1"] - f["mu0"])[f["t"] == 1].mean())}
    return TaskData("ihdp-ate", seed, "ate", frame, list(data.IHDP_COVARIATES), ["control", "treated"], truth)


# ---------------------------------------------------------------------- Hillstrom
HILLSTROM_OUTCOME = "visit"


def _hillstrom_two_arm() -> pd.DataFrame:
    """Men's e-mail (t = 1) against no e-mail (t = 0); ``row`` is the customer's row in the source file."""
    f = data.hillstrom()
    f = f[f["arm"].isin([0, 1])].rename_axis("row").reset_index()
    return f.assign(t=f["arm"], y=f[HILLSTROM_OUTCOME])


def _source_rows(rows, split=None) -> pd.DataFrame:
    out = pd.DataFrame({"row": np.asarray(rows, int)})
    if split is not None:
        out["split"] = split
    return out


def hillstrom_experiment() -> dict[str, float]:
    """The randomised benchmark: difference in mean visit rate, men's e-mail minus none, with its SE."""
    f = _hillstrom_two_arm()
    a, b = f.loc[f["t"] == 1, "y"], f.loc[f["t"] == 0, "y"]
    return {
        "ate": float(a.mean() - b.mean()),
        "ate_se": float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))),
    }


def hillstrom_uplift(seed: int) -> TaskData:
    f = _hillstrom_two_arm()
    frame = f[[*data.HILLSTROM_COVARIATES, "t", "y"]].copy()
    frame["split"] = _split(len(frame), seed)
    td = TaskData("hillstrom-uplift", seed, "uplift_obs", frame, list(data.HILLSTROM_COVARIATES), ["none", "mens"])
    td.truth = {"p_treated": 0.5, "source_rows": _source_rows(f["row"], frame["split"].to_numpy())}
    return td


def hillstrom_nbo(seed: int) -> TaskData:
    f = data.hillstrom()
    frame = f[data.HILLSTROM_COVARIATES].assign(t=f["arm"], y=f[HILLSTROM_OUTCOME])
    frame["split"] = _split(len(frame), seed)
    td = TaskData("hillstrom-nbo", seed, "nbo", frame, list(data.HILLSTROM_COVARIATES), ["none", "mens", "womens"])
    td.truth = {
        "assignment_probability": 1 / 3,
        "source_rows": _source_rows(np.arange(len(frame)), frame["split"].to_numpy()),
    }
    return td


def osrct_probability(f: pd.DataFrame) -> np.ndarray:
    """The frozen selection function: P(offered the e-mail) = expit(z(log(1 + history)) - 0.5 z(recency)),
    ``z`` standardising over all 64,000 customers."""
    full = data.hillstrom()

    def z(x, ref):
        return (x - ref.mean()) / ref.std(ddof=0)

    lh = np.log1p(f["history"].to_numpy(float))
    return special.expit(z(lh, np.log1p(full["history"].to_numpy(float))) - 0.5 * z(f["recency"], full["recency"]))


def _osrct(task: str, seed: int, drop: tuple[str, ...]) -> TaskData:
    """Sampling from the experiment (Gentzel, Pruthi and Jensen 2021): draw an arm with the selection
    probability and keep the customer only if it is the arm they were randomised to."""
    f = _hillstrom_two_arm()
    p = np.asarray(osrct_probability(f), float)
    rng = np.random.default_rng([seed, 17])
    offered = rng.random(len(f)) < p
    keep = offered == (f["t"].to_numpy() == 1)
    covs = [c for c in data.HILLSTROM_COVARIATES if c not in drop]
    frame = f.loc[keep, [*covs, "t", "y"]].reset_index(drop=True)
    truth = hillstrom_experiment()
    truth.update(propensity_min=float(p[keep].min()), propensity_max=float(p[keep].max()))
    truth["source_rows"] = _source_rows(f.loc[keep, "row"])
    return TaskData(task, seed, "ate", frame, covs, ["none", "mens"], truth)


def hillstrom_confounded(seed: int) -> TaskData:
    return _osrct("hillstrom-confounded", seed, ())


def hillstrom_hidden(seed: int) -> TaskData:
    return _osrct("hillstrom-hidden", seed, ("history",))


# ---------------------------------------------------------------------- Sachs
def sachs_graph(seed: int) -> TaskData:
    f = data.sachs()
    keep = _subsample(np.zeros(len(f), int), seed)
    frame = f.iloc[keep].reset_index(drop=True)
    alt, both = data.sachs_groundtruth()
    td = TaskData("sachs-graph", seed, "discovery", frame, list(frame.columns), arms=[], graph=data.sachs_consensus())
    td.truth = {"target": "dag", "graph_alt": alt, "two_way_pairs": both, "source_rows": _source_rows(keep)}
    return td


# ---------------------------------------------------------------------- registry
LALONDE_RHO = SUBSAMPLE  # two 80% subsamples share most rows: estimates correlate about as much
HOLDOUT_RHO = 0.3 / 0.7 / (1 + 0.3 / 0.7)  # Nadeau-Bengio: rho / (1 - rho) = n_test / n_train
OSRCT_RHO = 0.5  # each customer is kept with probability about 1/2, independently per seed

REAL_TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "lalonde-att-cps",
            "att",
            "NSW treated (Dehejia-Wahba, 185) with CPS-1 survey controls (15,992); ATT on 1978 earnings, "
            "against the experimental benchmark ($1,794, SE $671)",
            "abs_error",
            True,
            lalonde_att_cps,
            full_data=True,
            seed_correlation=LALONDE_RHO,
        ),
        Task(
            "lalonde-att-psid",
            "att",
            "NSW treated (185) with PSID-1 survey controls (2,490, poor overlap); ATT on 1978 earnings, against "
            "the experimental benchmark ($1,794, SE $671)",
            "abs_error",
            True,
            lalonde_att_psid,
            full_data=True,
            seed_correlation=LALONDE_RHO,
        ),
        Task(
            "lalonde-zero-cps",
            "att",
            "NSW experimental controls (260) against CPS-1 survey controls; no one was trained, so the true "
            "effect is 0: any estimate is selection bias left over",
            "abs_error",
            True,
            lalonde_zero_cps,
            full_data=True,
            seed_correlation=LALONDE_RHO,
        ),
        Task(
            "lalonde-zero-psid",
            "att",
            "NSW experimental controls (260) against PSID-1 survey controls; true effect 0",
            "abs_error",
            True,
            lalonde_zero_psid,
            full_data=True,
            seed_correlation=LALONDE_RHO,
        ),
        Task(
            "ihdp-cate",
            "cate",
            "IHDP response surface B (real covariates and assignment, simulated outcome); CATE on the held-out "
            "children of each realisation (seed 1000 = realisation 1)",
            "pehe",
            True,
            ihdp_cate,
        ),
        Task(
            "ihdp-ate",
            "ate",
            "IHDP response surface B; sample ATE of all 747 children",
            "abs_error",
            True,
            ihdp_ate,
        ),
        Task(
            "hillstrom-uplift",
            "uplift_obs",
            "Hillstrom e-mail test, men's e-mail versus none (randomised), outcome visit; uplift ranking scored "
            "from observed outcomes on 30% held-out rows",
            "qini_observed",
            False,
            hillstrom_uplift,
            seed_correlation=HOLDOUT_RHO,
        ),
        Task(
            "hillstrom-nbo",
            "nbo",
            "Hillstrom e-mail test, three randomised arms (none, men's, women's), outcome visit; value of "
            "'give each customer the arm with the highest estimated effect' on 30% held-out rows, by inverse "
            "probability weighting with the known 1/3",
            "policy_value",
            False,
            hillstrom_nbo,
            seed_correlation=HOLDOUT_RHO,
        ),
        Task(
            "hillstrom-confounded",
            "ate",
            "Hillstrom men's e-mail versus none made observational by sampling from the experiment (selection on "
            "past spend and recency); ATE on visit against the randomised benchmark",
            "abs_error",
            True,
            hillstrom_confounded,
            seed_correlation=OSRCT_RHO,
        ),
        Task(
            "hillstrom-hidden",
            "ate",
            "as hillstrom-confounded with past spend (history) removed from the covariates: every backdoor "
            "method should be biased",
            "abs_error",
            True,
            hillstrom_hidden,
            seed_correlation=OSRCT_RHO,
        ),
        Task(
            "sachs-graph",
            "discovery",
            "Sachs protein signalling, CD3/CD28 condition (853 cells, log scale); scored against the 17-arc "
            "consensus graph (primary) and the 20-edge Zenodo GroundTruth.csv",
            "adjacency_f1",
            False,
            sachs_graph,
            full_data=True,
            seed_correlation=SUBSAMPLE,
        ),
    )
}
