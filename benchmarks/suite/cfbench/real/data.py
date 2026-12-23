# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Loaders for the real-data track: each reads the fetched files and checks published facts.

A loader that finds the wrong number of rows, or arm means that differ from
the published ones, raises: the checksums in ``sources.py`` should make that
impossible, so it means a loader bug. Files are read as numbers only (``.npz``
with ``allow_pickle=False``).
"""

from __future__ import annotations

import io
import zipfile
from functools import cache

import numpy as np
import pandas as pd

import causal_finder as cf

from . import sources

# ---------------------------------------------------------------------- LaLonde / NSW
LALONDE_COLUMNS = ["treat", "age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "re78"]
LALONDE_COVARIATES = ["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "u74", "u75"]
LALONDE_SIZES = {"treated": 185, "control": 260, "cps": 15_992, "psid": 2_490}
LALONDE_FILES = {
    "treated": "nswre74_treated.txt",
    "control": "nswre74_control.txt",
    "cps": "cps_controls.txt",
    "psid": "psid_controls.txt",
}


@cache
def lalonde() -> dict[str, pd.DataFrame]:
    """The four groups (``treated``, ``control``: the experiment; ``cps``, ``psid``: survey controls), with
    the standard covariates and the indicators ``u74``/``u75`` of zero earnings in 1974/1975."""
    out = {}
    for group, name in LALONDE_FILES.items():
        f = pd.read_csv(sources.path("lalonde", name), sep=r"\s+", header=None, names=LALONDE_COLUMNS)
        if len(f) != LALONDE_SIZES[group]:
            raise ValueError(f"LaLonde {group}: {len(f)} rows, expected {LALONDE_SIZES[group]}")
        f = f.assign(u74=(f["re74"] == 0).astype(float), u75=(f["re75"] == 0).astype(float))
        out[group] = f[[*LALONDE_COVARIATES, "re78"]].astype(float).reset_index(drop=True)
    return out


def lalonde_experiment() -> dict[str, float]:
    """The experimental benchmark: difference in mean 1978 earnings (treated minus experimental controls) and
    its unpooled standard error. Published: $1,794 (Dehejia and Wahba 1999), SE about $671 (Imbens and Xu)."""
    g = lalonde()
    t, c = g["treated"]["re78"], g["control"]["re78"]
    att = float(t.mean() - c.mean())
    se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
    return {"att": att, "att_se": se}


# ---------------------------------------------------------------------- IHDP
IHDP_COVARIATES = [f"x{i}" for i in range(1, 26)]
IHDP_REALISATIONS = 100


@cache
def _ihdp_arrays() -> tuple[dict, dict]:
    def load(name):
        with np.load(sources.path("ihdp", name), allow_pickle=False) as z:
            return {k: z[k] for k in ("x", "t", "yf", "mu0", "mu1")}

    return load("ihdp_npci_1-100.train.npz"), load("ihdp_npci_1-100.test.npz")


def ihdp(realisation: int) -> pd.DataFrame:
    """Realisation ``realisation`` (1 to 100) as one frame: covariates ``x1``..``x25``, ``t``, ``y`` (the
    observed outcome), the true expected outcomes ``mu0``/``mu1`` and ``split`` (the files' own train/test)."""
    if not 1 <= realisation <= IHDP_REALISATIONS:
        raise ValueError("IHDP realisations are numbered 1 to 100")
    k = realisation - 1
    parts = []
    for split, arr in zip(("train", "test"), _ihdp_arrays(), strict=True):
        f = pd.DataFrame(arr["x"][:, :, k], columns=IHDP_COVARIATES)
        f["t"] = arr["t"][:, k].astype(int)
        f["y"] = arr["yf"][:, k]
        f["mu0"] = arr["mu0"][:, k]
        f["mu1"] = arr["mu1"][:, k]
        f["split"] = split
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    if len(out) != 747 or int(out["t"].sum()) != 139:
        raise ValueError(f"IHDP realisation {realisation}: {len(out)} rows, {out['t'].sum()} treated")
    return out


# ---------------------------------------------------------------------- Hillstrom
HILLSTROM_ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]  # coded 0, 1, 2
HILLSTROM_SIZES = {"No E-Mail": 21_306, "Mens E-Mail": 21_307, "Womens E-Mail": 21_387}
HILLSTROM_VISIT = {"No E-Mail": 0.106167, "Mens E-Mail": 0.182757, "Womens E-Mail": 0.151400}  # Hillstrom (2008)
# history_segment is a banded copy of history, so it is left out; categorical columns are one-hot coded
HILLSTROM_COVARIATES = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "zip_code=Surburban",
    "zip_code=Urban",
    "channel=Phone",
    "channel=Web",
]


@cache
def hillstrom() -> pd.DataFrame:
    """The 64,000 customers: covariates, ``arm`` (0 none, 1 men's e-mail, 2 women's e-mail), and the outcomes
    ``visit``, ``conversion`` and ``spend``. ``mens``/``womens`` are past purchases, not the arms."""
    raw = pd.read_csv(sources.path("hillstrom", "hillstorm_no_indices.csv.gz"))
    sizes = raw["segment"].value_counts().to_dict()
    if sizes != HILLSTROM_SIZES:
        raise ValueError(f"Hillstrom arm sizes {sizes}, expected {HILLSTROM_SIZES}")
    visit = raw.groupby("segment")["visit"].mean()
    for arm, v in HILLSTROM_VISIT.items():
        if abs(visit[arm] - v) > 5e-7:
            raise ValueError(f"Hillstrom visit rate of {arm} is {visit[arm]:.6f}, published {v}")
    f = raw[["recency", "history", "mens", "womens", "newbie"]].astype(float)
    for col, levels in (("zip_code", ("Surburban", "Urban")), ("channel", ("Phone", "Web"))):
        for lv in levels:
            f[f"{col}={lv}"] = (raw[col] == lv).astype(float)
    f["arm"] = raw["segment"].map({a: i for i, a in enumerate(HILLSTROM_ARMS)}).astype(int)
    f[["visit", "conversion", "spend"]] = raw[["visit", "conversion", "spend"]].astype(float)
    return f


# ---------------------------------------------------------------------- Criteo (opt-in, non-commercial licence)
CRITEO_ROWS = 13_979_592
CRITEO_VISIT, CRITEO_TREATED = 0.046992, 0.85  # published with the data
CRITEO_FEATURES = [f"f{i}" for i in range(12)]


def criteo() -> pd.DataFrame:
    """The users: ``f0`` to ``f11``, ``treatment`` (randomly assigned to advertising), ``exposure`` (an ad was
    really shown), ``visit`` and ``conversion``. About 1 GB in memory, so it is not cached."""
    flags = ["treatment", "exposure", "visit", "conversion"]
    df = pd.read_csv(
        sources.path("criteo", "criteo-research-uplift-v2.1.csv.gz"),
        dtype=dict.fromkeys(CRITEO_FEATURES, "float32") | dict.fromkeys(flags, "int8"),
    )
    if len(df) != CRITEO_ROWS:
        raise ValueError(f"Criteo has {len(df)} rows, expected {CRITEO_ROWS}")
    for col, published, digits in (("visit", CRITEO_VISIT, 6), ("treatment", CRITEO_TREATED, 2)):
        if round(float(df[col].mean()), digits) != published:
            raise ValueError(f"Criteo's mean {col} is {df[col].mean():.6f}, published {published}")
    if df.loc[df["treatment"] == 0, "exposure"].any():
        raise ValueError("Criteo has exposed users in the control group")
    return df


# ---------------------------------------------------------------------- Sachs
SACHS_VARIABLES = ["Raf", "Mek", "Plcg", "PIP2", "PIP3", "Erk", "Akt", "PKA", "PKC", "P38", "Jnk"]
# The 17-arc consensus graph of Sachs et al. (2005), as distributed by bnlearn (dag.sachs):
# [PKC][PKA|PKC][Raf|PKC:PKA][Mek|PKC:PKA:Raf][Erk|Mek:PKA][Akt|Erk:PKA][P38|PKC:PKA][Jnk|PKC:PKA][Plcg][PIP3|Plcg]
# [PIP2|Plcg:PIP3]
SACHS_CONSENSUS = (
    ("PKC", "PKA"),
    ("PKC", "Raf"),
    ("PKA", "Raf"),
    ("PKC", "Mek"),
    ("PKA", "Mek"),
    ("Raf", "Mek"),
    ("Mek", "Erk"),
    ("PKA", "Erk"),
    ("Erk", "Akt"),
    ("PKA", "Akt"),
    ("PKC", "P38"),
    ("PKA", "P38"),
    ("PKC", "Jnk"),
    ("PKA", "Jnk"),
    ("Plcg", "PIP3"),
    ("Plcg", "PIP2"),
    ("PIP3", "PIP2"),
)


@cache
def _sachs_zip() -> dict[str, bytes]:
    with zipfile.ZipFile(sources.path("sachs", "sachs.zip")) as z:
        return {n: z.read(n) for n in ("Data Files/cd3cd28.csv", "GroundTruth.csv")}


def sachs() -> pd.DataFrame:
    """The CD3/CD28 condition (no inhibitor): 853 cells, 11 variables, natural log of the measurements."""
    f = pd.read_csv(io.BytesIO(_sachs_zip()["Data Files/cd3cd28.csv"]))
    if list(f.columns) != SACHS_VARIABLES or len(f) != 853:
        raise ValueError(f"Sachs cd3cd28: columns {list(f.columns)}, {len(f)} rows")
    if (f <= 0).any().any():
        raise ValueError("Sachs cd3cd28 has non-positive values; the log transform needs positive ones")
    return np.log(f.astype(float))


def sachs_consensus() -> cf.Graph:
    """The 17-arc consensus DAG (bnlearn's ``dag.sachs``): the primary reference."""
    return cf.Graph(SACHS_VARIABLES, [(a, b, "->") for a, b in SACHS_CONSENSUS])


def sachs_groundtruth() -> tuple[cf.Graph, list[tuple[str, str]]]:
    """The 20-edge ``GroundTruth.csv`` of the Zenodo copy, the second reference. A pair listed in both
    directions (PKA and PIP3) becomes an undirected edge: adjacent, direction not stated. Returns the graph and
    the pairs listed both ways."""
    g = pd.read_csv(io.BytesIO(_sachs_zip()["GroundTruth.csv"]))
    pairs = [(str(a), str(b)) for a, b in g[["from", "to"]].itertuples(index=False)]
    unknown = {v for p in pairs for v in p} - set(SACHS_VARIABLES)
    if unknown:
        raise ValueError(f"Sachs GroundTruth.csv names unknown variables {sorted(unknown)}")
    directed = set(pairs)
    both = sorted({tuple(sorted(p)) for p in directed if (p[1], p[0]) in directed})
    edges = []
    for a, b in pairs:
        if tuple(sorted((a, b))) in both:
            if a < b:
                edges.append((a, b, "--"))
        else:
            edges.append((a, b, "->"))
    return cf.Graph(SACHS_VARIABLES, edges), both
