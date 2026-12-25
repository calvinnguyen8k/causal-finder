# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Draw many campaign tests from a fixed population of customers, and read each one several ways.

With a yes/no outcome and no covariates, everything ``CampaignEstimator``
computes depends only on how many customers fall in each cell (group, contact,
outcome). So a world is reduced to its cell probabilities, a test is one
multinomial draw per arm, and thousands of large tests are cheap. The rollout
effect, its interval and the first-stage check are computed by the library's
own code; :func:`check_against_estimator` runs the full estimator on the same
customers written out row by row and compares.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cache

import numpy as np
import pandas as pd
from scipy import stats

import causal_finder as cf
from causal_finder.experiments import CampaignEstimator, FactorialCampaign
from causal_finder.experiments._rollout import ArmContact, RolloutFit, cace_value, check_contact_errors

ARMS = ("rule", "model")
READINGS = ("rollout", "rollout_at_1", "itt", "cace", "per_protocol", "as_treated", "campaign_groups")
WEAK_F = 10.0


@dataclass(frozen=True)
class Arm:
    """One selection arm: cell probabilities, indexed ``[contact, outcome]``, and the true effects.

    ``campaign`` and ``holdout`` are for customers *assigned* to each group;
    ``moved`` is the part of ``holdout`` that the records show in the campaign
    group. ``leak`` is the true share of holdouts contacted, if the records are wrong.
    """

    campaign: np.ndarray
    holdout: np.ndarray
    rollout: float
    moved: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    leak: float | None = None

    def cells(self, holdout_share: float) -> np.ndarray:
        """Probabilities ``[recorded group, contact, outcome]``."""
        out = np.empty((2, 2, 2))
        out[0] = holdout_share * (self.holdout - self.moved)
        out[1] = (1 - holdout_share) * self.campaign + holdout_share * self.moved
        return out

    @property
    def itt(self) -> float:
        return float(self.campaign[:, 1].sum() - self.holdout[:, 1].sum())

    @property
    def response(self) -> float:
        """The contacted holdouts' response that makes ``ITT (1 + r p0 / (p1 - p0))`` the true rollout effect."""
        p1, p0 = self.campaign[1].sum(), self.holdout[1].sum() if self.leak is None else self.leak
        return float((self.rollout / self.itt - 1) * (p1 - p0) / p0) if p0 > 0 else 1.0


def draw(arm: Arm, n: int, holdout_share: float, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Counts ``[test, group, contact, outcome]`` of ``reps`` tests with ``n`` customers in the arm."""
    p = arm.cells(holdout_share).ravel()
    return rng.multinomial(n, p / p.sum(), size=reps).reshape(reps, 2, 2, 2)


def _group_moments(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Means and their covariance, for one group's counts ``[contact, outcome]``, of outcome, contact,
    and the outcome without contact at its highest and lowest possible value."""
    d, y = np.array([0, 0, 1, 1.0]), np.array([0, 1, 0, 1.0])
    values = np.column_stack([y, d, np.where(d == 1, 1.0, y), np.where(d == 1, 0.0, y)])
    w = c.ravel()
    n = w.sum()
    m = w @ values / n
    dev = values - m
    return m, (dev * w[:, None]).T @ dev / (n * (n - 1))  # unbiased variance: HC2 for a difference in means


def rollout_fit(tests: dict[str, np.ndarray], response=(0.0, 2.0), contact_errors=None) -> RolloutFit:
    """The library's joint fit for one test, from its counts per arm."""
    k = 5  # per arm: ITT, holdout and campaign contact rates, lower and upper no-assumption bounds
    theta, V = np.zeros(k * len(tests)), np.zeros((k * len(tests),) * 2)
    errors = check_contact_errors(contact_errors, list(tests))
    arms = {}
    from_holdout = np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1.0]])
    from_campaign = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0.0]])
    for i, (name, c) in enumerate(tests.items()):
        (m0, S0), (m1, S1) = _group_moments(c[0]), _group_moments(c[1])
        at = slice(k * i, k * (i + 1))
        theta[at] = from_holdout @ m0 + from_campaign @ m1
        V[at, at] = from_holdout @ S0 @ from_holdout.T + from_campaign @ S1 @ from_campaign.T
        s = k * i
        arms[name] = ArmContact(
            itt=s,
            rates={"holdout": (s + 1, s + 1), "campaign": (s + 2, s + 2)},
            errors=errors[name],
            response=response,
            free=(s + 3, s + 4),
        )
    smallest = {a: int(c.sum(axis=(1, 2)).min()) for a, c in tests.items()}
    return RolloutFit(theta, V, arms, lambda *used: t95(min(smallest[a] for a in used) - 1))


@cache
def t95(dof: float) -> float:
    return float(stats.t.ppf(0.975, dof))


def _difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Difference in outcome rates between two sets of customers (counts ``[outcome]``) and its variance."""
    (n1, n0), (p1, p0) = (a.sum(), b.sum()), (a[1] / a.sum(), b[1] / b.sum())
    return p1 - p0, p1 * (1 - p1) / (n1 - 1) + p0 * (1 - p0) / (n0 - 1)


def _welch_dof(a: np.ndarray, b: np.ndarray) -> float:
    sizes = np.array([a.sum(), b.sum()])
    v = np.array([a.prod(), b.prod()]) / sizes**2 / (sizes - 1)
    return float(v.sum() ** 2 / (v**2 / (sizes - 1)).sum()) if v.any() else np.inf


def read(tests: dict[str, np.ndarray], response=(0.0, 2.0), contact_errors=None) -> dict[str, tuple]:
    """Each reading of the model effect in one test: estimate, interval low, interval high."""
    f = rollout_fit(tests, response, contact_errors)
    det = f.details("model", "rule")
    out = {
        "rollout": (det["estimate"], det["ci_low"], det["ci_high"]),
        "rollout_at_1": (det["estimate"], det["ci_low_at_1"], det["ci_high_at_1"]),
    }
    est, se = f.point(cace_value, "model", "rule")
    z = f.reach("model", "rule")
    out["cace"] = (est, est - z * se, est + z * se)
    m, r = tests["model"], tests["rule"]
    pairs = {
        "itt": lambda c: _difference(c[1].sum(0), c[0].sum(0)),
        "per_protocol": lambda c: _difference(c[1, 1], c[0, 0]),
        "as_treated": lambda c: _difference(c[:, 1].sum(0), c[:, 0].sum(0)),
    }
    for name, one in pairs.items():
        (e1, v1), (e0, v0) = one(m), one(r)
        h = z * np.sqrt(v1 + v0)
        out[name] = (e1 - e0, e1 - e0 - h, e1 - e0 + h)
    a, b = m[1].sum(0), r[1].sum(0)
    e, v = _difference(a, b)
    h = t95(_welch_dof(a, b)) * np.sqrt(v)
    out["campaign_groups"] = (e, e - h, e + h)
    out["weak"] = det["first_stage_F"] < WEAK_F
    return out


def score(arms: dict[str, Arm], n: int, holdout_share: float, reps: int, rng, response=(0.0, 2.0), contact_errors=None):
    """Share of tests in which each reading covers the true rollout model effect, says "adds" or says "reduces"."""
    truth = arms["model"].rollout - arms["rule"].rollout
    counts = {a: draw(arms[a], n, holdout_share, reps, rng) for a in ARMS}
    results = [read({a: counts[a][i] for a in ("rule", "model")}, response, contact_errors) for i in range(reps)]
    weak = np.array([r["weak"] for r in results])
    rows = {}
    for k in READINGS:
        est, lo, hi = np.array([r[k] for r in results]).T
        usable = ~weak if k == "rollout" else np.ones(reps, dtype=bool)  # the verdict refuses a weak first stage
        rows[k] = {
            "mean": float(np.mean(est)),
            "covers": float(np.mean((lo <= truth) & (truth <= hi))),
            "adds": float(np.mean((lo > 0) & usable)),
            "reduces": float(np.mean((hi < 0) & usable)),
            "width": float(np.mean(hi - lo)),
        }
    return truth, rows, {a: counts[a][0] for a in ARMS}


def write_out(tests: dict[str, np.ndarray]) -> tuple[cf.CausalData, FactorialCampaign]:
    """The counts as one row per customer."""
    parts = []
    for name, c in tests.items():
        g, d, y = np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")
        w = c.ravel()
        cols = {"group": g, "contacted": d, "converted": y}
        parts.append(pd.DataFrame({k: np.repeat(v.ravel(), w) for k, v in cols.items()}).assign(arm=name))
    design = FactorialCampaign("arm", "group", "contacted", holdout=0, campaign=1, reference_arm="rule")
    return cf.CausalData(pd.concat(parts, ignore_index=True), "contacted", "converted"), design


def check_against_estimator(tests, response=(0.0, 2.0), contact_errors=None) -> None:
    """The counts and the full estimator must give the same numbers and the same verdict."""
    data, design = write_out(tests)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = CampaignEstimator(design, naive=True, leaked_response=response, contact_errors=contact_errors)
        res = est.fit(data).estimate()
    ours, tab = read(tests, response, contact_errors), res.table()
    name = "model effect (model - rule)"
    for key, row in (("rollout", f"{name}, rollout"), ("itt", f"{name}, ITT"), ("campaign_groups", None)):
        row = row or "campaign groups (model - rule)"
        np.testing.assert_allclose(ours[key], tab.loc[row, ["estimate", "ci_low", "ci_high"]].astype(float), atol=1e-9)
    np.testing.assert_allclose(ours["cace"][0], tab.loc[f"{name}, CACE", "estimate"], atol=1e-9)
    for key, row in (("per_protocol", "per-protocol"), ("as_treated", "as-treated")):
        diff = tab.loc[f"{row} (model)", "estimate"] - tab.loc[f"{row} (rule)", "estimate"]
        np.testing.assert_allclose(ours[key][0], diff, atol=1e-9)
    _, lo, hi = ours["rollout"]
    expected = "do not use" if ours["weak"] else "adds" if lo > 0 else "reduces" if hi < 0 else "cannot say"
    got = res.verdict().loc[name, "verdict"]
    if not got.startswith(expected):
        raise AssertionError(f"verdict {got!r}, expected {expected!r}")
