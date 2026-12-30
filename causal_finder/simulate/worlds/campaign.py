# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""A factorial campaign test (selection method x holdout/campaign, with actual contact) with known truth.

A campaign test checks whether a marketing campaign (for example a call or
message promoting a product) works. Two selection methods each pick
customers, a business rule (or random selection) and a model; within each, a
random holdout group is not contacted. The campaign effect is the difference
in the outcome (``converted`` by default) between campaign and holdout
within an arm; the model effect is how much more the campaign gains on the
model's picks than on the rule's.

Invented customers and an invented campaign; no real bank data. See
docs/design.md, Section 10.7. Every customer has a baseline probability of
the outcome without contact, an uplift from contact, a compliance type
(complier, always-taker, never-taker, defier) and potential outcomes under
each assignment and contact, so every estimand is known exactly: per-arm ITT
and CACE, the rollout effect (the campaign as delivered against contacting
nobody), the contact effect over everyone (not identified from the data), the
model effect on each scale, and what per-protocol and as-treated
comparisons converge to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ...core.campaign import FactorialCampaign
from ...core.data import CausalData
from ...core.random import check_random_state

ARMS = ("rule", "model")


@dataclass(frozen=True)
class CampaignTruth:
    """True values for each selection arm, and for the model effect (model minus rule).

    Values are means of each customer's expected outcomes (probabilities for
    a binary outcome), over the customers in the arm; expectations over the
    random holdout assignment where it matters (per-protocol, as-treated).
    """

    per_arm: pd.DataFrame  # one row per arm
    interaction: dict[str, float]

    def __getitem__(self, key: tuple[str, str]) -> float:
        arm, quantity = key
        return float(self.per_arm.loc[arm, quantity])


@dataclass(frozen=True)
class CampaignDataset:
    """Observed data, the design, the latent per-customer quantities and the truth."""

    data: CausalData
    design: FactorialCampaign
    full: pd.DataFrame
    truth: CampaignTruth

    def __len__(self) -> int:
        return len(self.data)


def _rate(value: Any, arm: str) -> float:
    if isinstance(value, dict):
        return float(value.get(arm, 0.0))
    return float(value)


def _weights(mechanism: str, f: pd.DataFrame) -> np.ndarray:
    if mechanism == "random":
        return np.ones(len(f))
    if mechanism == "score":
        return expit(2 * (f["model_score"] - f["model_score"].mean()) / f["model_score"].std())
    if mechanism == "value":
        return expit(2 * f["value"].to_numpy())
    if mechanism == "baseline":
        return f["baseline"].to_numpy()
    if mechanism == "low_engagement":
        return expit(-2 * f["engagement"].to_numpy())
    raise ValueError(f"unknown mechanism {mechanism!r}")


def _targeted(rate: float, w: np.ndarray) -> np.ndarray:
    """Per-customer probabilities with mean ``rate``, proportional to ``w`` (capped at 1)."""
    if rate <= 0:
        return np.zeros(len(w))
    p = rate * w / w.mean()
    for _ in range(50):  # redistribute the excess above 1
        over = p > 1
        if not over.any():
            break
        excess = (p[over] - 1).sum()
        p[over] = 1
        free = ~over
        p[free] += excess * w[free] / w[free].sum()
    return np.clip(p, 0, 1)


def campaign_2x2(
    n_base: int = 200_000,
    volume: int = 20_000,
    holdout_share: float = 0.1,
    arms: str = "split",
    rule: str = "rule",
    model: str = "responders",
    outcome: str = "binary",
    base_rate: float = 0.08,
    uplift_scale: float = 0.10,
    sleeping_dogs: bool = True,
    contamination: float | dict = 0.0,
    contamination_by: str = "random",
    non_delivery: float | dict = 0.0,
    non_delivery_by: str = "random",
    defiers: float = 0.0,
    exclusion: float = 0.0,
    actual_holdout_share: float | None = None,
    always_taker_effect: float = 1.0,
    pre_period: float | None = None,
    unrecorded: float | dict = 0.0,
    moved_holdouts: float | dict = 0.0,
    late_contact: float = 0.0,
    random_state: int | None = None,
) -> CampaignDataset:
    """Simulate a rule-versus-model campaign test with holdouts, contamination and non-delivery.

    Parameters
    ----------
    n_base, volume
        Eligible base size and the number of customers each selection method
        picks.
    holdout_share
        Planned share of holdouts within each arm (recorded in the design).
    arms : "split" or "overlap"
        ``"split"`` splits the base at random into a rule half and a model
        half, each method selecting within its half (assumption A2 holds).
        ``"overlap"`` lets both methods pick from the whole base; a customer
        picked by both goes to one arm at random and is flagged.
    rule : "rule" or "random"
        How the reference arm selects: the top ``volume`` by ``value`` (a
        business rule), or at random (which makes it the clean arm for
        evaluating the model's ranking).
    model : "responders", "sure_things" or "rule_like"
        What the selection model's score tracks: true uplift, baseline
        propensity, or the same thing as the rule.
    outcome : "binary" or "continuous"
        A conversion (probability ``baseline + uplift``) or a spend amount
        (``100 x`` that probability plus noise).
    base_rate, uplift_scale, sleeping_dogs
        Mean baseline probability; size of the largest uplift; whether some
        long-tenure, disengaged customers react badly to contact.
    contamination, non_delivery : float or ``{arm: rate}``
        Share of always-takers (holdouts contacted anyway) and never-takers
        (campaign customers never reached), per arm.
    contamination_by, non_delivery_by
        ``"random"``, ``"score"``, ``"value"``, ``"baseline"`` or
        ``"low_engagement"``: who is more likely to be contaminated or missed.
    defiers
        Share contacted only if put in holdout (violates monotonicity).
    exclusion
        Effect of being in the holdout group itself, beyond contact (for
        example if the holdout flag also suppresses other communications);
        violates the exclusion restriction when not zero.
    actual_holdout_share
        The share actually used, if it differs from the plan (sample ratio
        mismatch).
    always_taker_effect
        Multiplies the contact effect for always-takers (effect
        heterogeneity across compliance types).
    pre_period : float, optional
        Adds a ``pre_period`` column (and covariate): the same metric before
        the test, with correlation ``pre_period`` with each customer's
        outcome without contact, within each arm. Adjusting for it alone
        (CUPED) cuts the holdouts' outcome variance by about
        ``pre_period ** 2``. ``None`` (default) leaves the data as before.
    unrecorded : float or ``{arm: share}``
        Share of contacted holdouts whose contact is missing from the
        records: the data say 0.
    moved_holdouts : float or ``{arm: share}``
        Share of contacted holdouts whom the data show in the campaign
        group, as if they had been assigned to it. Breaks randomisation.
    late_contact : float
        Share of the outcome window already over when holdouts were
        contacted: their contact has ``1 - late_contact`` of its effect.
        Customers in the campaign group are contacted on time.

    Notes
    -----
    With the last three, ``full`` keeps what really happened; the recorded
    versions are ``recorded_group`` and ``recorded_contact``.
    """
    if arms not in ("split", "overlap"):
        raise ValueError("arms is 'split' or 'overlap'")
    if outcome not in ("binary", "continuous"):
        raise ValueError("outcome is 'binary' or 'continuous'")
    if pre_period is not None and not -1 < pre_period < 1:
        raise ValueError("pre_period is a correlation between -1 and 1")
    if not 0 <= late_contact <= 1:
        raise ValueError("late_contact is a share of the window, between 0 and 1")
    rng = check_random_state(random_state)
    n = n_base
    f = pd.DataFrame(
        {
            "value": rng.standard_normal(n),
            "tenure": rng.standard_normal(n),
            "engagement": rng.standard_normal(n),
            "activity": rng.standard_normal(n),
        }
    )
    eta = logit(base_rate) - 0.35 + 0.9 * f["engagement"] + 0.4 * f["value"]
    baseline = expit(eta.to_numpy())
    uplift = uplift_scale * expit(2 * f["activity"].to_numpy() - 1) * (1 - baseline)
    if sleeping_dogs:
        dogs = (f["tenure"].to_numpy() > 1.2) & (f["engagement"].to_numpy() < -0.3)
        uplift = np.where(dogs, -0.5 * uplift_scale * (1 - baseline), uplift)
    f["baseline"], f["uplift"] = baseline, uplift
    noise = rng.standard_normal(n)
    if model == "responders":
        score = 4 * f["activity"].to_numpy() + noise
    elif model == "sure_things":
        score = 4 * eta.to_numpy() + noise
    elif model == "rule_like":
        score = 4 * f["value"].to_numpy() + noise
    else:
        raise ValueError("model is 'responders', 'sure_things' or 'rule_like'")
    f["model_score"] = score

    # selection
    rule_key = f["value"].to_numpy() if rule == "rule" else rng.random(n)
    if rule not in ("rule", "random"):
        raise ValueError("rule is 'rule' or 'random'")
    both = np.zeros(n, dtype=bool)
    if arms == "split":
        half = rng.random(n) < 0.5
        rule_pool, model_pool = np.flatnonzero(half), np.flatnonzero(~half)
        if min(len(rule_pool), len(model_pool)) < volume:
            raise ValueError("volume is larger than half the base")
        rule_sel = rule_pool[np.argsort(-rule_key[rule_pool], kind="stable")[:volume]]
        model_sel = model_pool[np.argsort(-score[model_pool], kind="stable")[:volume]]
    else:
        rule_sel = np.argsort(-rule_key, kind="stable")[:volume]
        model_sel = np.argsort(-score, kind="stable")[:volume]
        common = np.intersect1d(rule_sel, model_sel)
        both[common] = True
        to_rule = common[rng.random(len(common)) < 0.5]
        model_sel = np.setdiff1d(model_sel, to_rule)
        rule_sel = np.setdiff1d(rule_sel, np.setdiff1d(common, to_rule))
    arm = np.full(n, "", dtype=object)
    arm[rule_sel], arm[model_sel] = "rule", "model"
    sel = f.loc[arm != ""].copy()
    sel["selection_arm"] = arm[arm != ""]
    sel["selected_by_both"] = both[arm != ""]
    m = len(sel)

    # assignment
    share = holdout_share if actual_holdout_share is None else actual_holdout_share
    z = (rng.random(m) >= share).astype(int)

    # compliance types
    ctype = np.full(m, "complier", dtype=object)
    u_type = rng.random(m)
    for a in ARMS:
        rows = sel["selection_arm"].to_numpy() == a
        sub = sel.loc[rows]
        p_at = _targeted(_rate(contamination, a), _weights(contamination_by, sub))
        p_nt = _targeted(_rate(non_delivery, a), _weights(non_delivery_by, sub))
        p_nt = np.minimum(p_nt, 1 - p_at)
        p_df = np.minimum(defiers, 1 - p_at - p_nt)
        ua = u_type[rows]
        t = np.full(rows.sum(), "complier", dtype=object)
        t[ua < p_at] = "always_taker"
        t[(ua >= p_at) & (ua < p_at + p_nt)] = "never_taker"
        t[(ua >= p_at + p_nt) & (ua < p_at + p_nt + p_df)] = "defier"
        ctype[rows] = t
    d1 = np.isin(ctype, ["complier", "always_taker"]).astype(int)  # contacted if assigned to campaign
    d0 = np.isin(ctype, ["always_taker", "defier"]).astype(int)  # contacted if assigned to holdout
    d = np.where(z == 1, d1, d0)

    b = sel["baseline"].to_numpy()
    upl = sel["uplift"].to_numpy() * np.where(ctype == "always_taker", always_taker_effect, 1.0)

    def p(zz, dd):
        return np.clip(b + dd * upl * (1 - late_contact * (1 - zz)) + exclusion * (1 - zz), 0, 1)

    # potential outcomes under (assignment, contact), as probabilities
    p_z1 = p(1, d1)
    p_z0 = p(0, d0)
    p_obs = p(z, d)
    scale = 1.0 if outcome == "binary" else 100.0
    if outcome == "binary":
        u = rng.random(m)
        y = (u < p_obs).astype(int)
        y_none = (u < p(0, 0)).astype(float)  # the outcome without contact, same draw
        yname = "converted"
    else:
        noise = 10 * rng.standard_normal(m)
        y = scale * p_obs + noise
        y_none = scale * p(0, 0) + noise
        yname = "spend"
    extra = {}
    if pre_period is not None:  # drawn last, so the other columns match runs without it
        eta = rng.standard_normal(m)
        pre = np.empty(m)
        for a in ARMS:
            rows = sel["selection_arm"].to_numpy() == a
            v = y_none[rows]
            sd = v.std()
            std = (v - v.mean()) / sd if sd > 0 else np.zeros(rows.sum())
            pre[rows] = pre_period * std + np.sqrt(1 - pre_period**2) * eta[rows]
        extra["pre_period"] = pre
    # what the records say; drawn last, for the same reason
    seen_z, seen_d = z.copy(), d.copy()
    if unrecorded != 0 or moved_holdouts != 0:
        u_rec, u_move = rng.random(m), rng.random(m)
        in_arm = sel["selection_arm"].to_numpy()
        leaked = (z == 0) & (d == 1)
        for a in ARMS:
            rows = leaked & (in_arm == a)
            seen_d[rows & (u_rec < _rate(unrecorded, a))] = 0
            moved = rows & (u_move < _rate(moved_holdouts, a))
            seen_z[moved], seen_d[moved] = 1, 1

    response = np.where(
        sel["uplift"] < -0.005,
        "sleeping_dog",
        np.where(sel["uplift"] > 0.02, "persuadable", np.where(b > 0.3, "sure_thing", "lost_cause")),
    )
    full = sel.assign(
        group=np.where(z == 1, "campaign", "holdout"),
        contacted=d,
        recorded_group=np.where(seen_z == 1, "campaign", "holdout"),
        recorded_contact=seen_d,
        compliance=ctype,
        response_type=response,
        d_if_campaign=d1,
        d_if_holdout=d0,
        p_if_campaign=p_z1 * scale,
        p_if_holdout=p_z0 * scale,
        contact_effect=(p(1, 1) - p(1, 0)) * scale,
        **{yname: y},
        **extra,
    ).reset_index(drop=True)
    full.index.name = "customer"

    # truth per arm
    rows = []
    for a in ARMS:
        g = full[full["selection_arm"] == a]
        comp = g["compliance"] == "complier"
        p11 = scale * p(1, 1)[full["selection_arm"].to_numpy() == a]
        p00 = scale * p(0, 0)[full["selection_arm"].to_numpy() == a]
        p01 = scale * p(0, 1)[full["selection_arm"].to_numpy() == a]
        p10 = scale * p(1, 0)[full["selection_arm"].to_numpy() == a]
        d1a, d0a = g["d_if_campaign"].to_numpy() == 1, g["d_if_holdout"].to_numpy() == 1
        h = share
        # per-protocol: E[Y | Z=1, D=1] - E[Y | Z=0, D=0]
        pp = p11[d1a].mean() - p00[~d0a].mean() if d1a.any() and (~d0a).any() else np.nan
        # as-treated: E[Y | D=1] - E[Y | D=0], pooling the arms of Z with their shares
        w1 = (1 - h) * d1a + h * d0a
        w0 = (1 - h) * ~d1a + h * ~d0a
        ey_d1 = ((1 - h) * d1a * p11 + h * d0a * p01).sum() / w1.sum()
        ey_d0 = ((1 - h) * ~d1a * p10 + h * ~d0a * p00).sum() / w0.sum()
        itt = float((g["p_if_campaign"] - g["p_if_holdout"]).mean())
        itt_d = float(d1a.mean() - d0a.mean())
        rows.append(
            {
                "arm": a,
                "n": len(g),
                "n_campaign": int((g["group"] == "campaign").sum()),
                "itt": itt,
                "itt_contact": itt_d,
                "cace": float(g.loc[comp, "contact_effect"].mean()) if comp.any() else np.nan,
                "wald_limit": itt / itt_d if itt_d != 0 else np.nan,
                "rollout": float((p11 - p10)[d1a].sum() / len(g)),  # as delivered, against contacting nobody
                "contact_effect_all": float(g["contact_effect"].mean()),
                "holdout_mean": float(g["p_if_holdout"].mean()),
                "campaign_mean": float(g["p_if_campaign"].mean()),
                "per_protocol": float(pp),
                "as_treated": float(ey_d1 - ey_d0),
                "contamination": float(d0a.mean()),
                "non_delivery": float(1 - d1a.mean()),
                "complier_share": float(comp.mean()),
                "incremental_total": float((g["p_if_campaign"] - g["p_if_holdout"])[g["group"] == "campaign"].sum()),
            }
        )
    per_arm = pd.DataFrame(rows).set_index("arm")
    inter = {
        "itt": float(per_arm.loc["model", "itt"] - per_arm.loc["rule", "itt"]),
        "cace": float(per_arm.loc["model", "cace"] - per_arm.loc["rule", "cace"]),
        "rollout": float(per_arm.loc["model", "rollout"] - per_arm.loc["rule", "rollout"]),
        "selection_difference": float(per_arm.loc["model", "holdout_mean"] - per_arm.loc["rule", "holdout_mean"]),
        "campaign_group_difference": float(
            per_arm.loc["model", "campaign_mean"] - per_arm.loc["rule", "campaign_mean"]
        ),
    }
    observed = [
        "selection_arm",
        "group",
        "contacted",
        yname,
        "value",
        "tenure",
        "engagement",
        "activity",
        "model_score",
        "selected_by_both",
        *extra,
    ]
    design = FactorialCampaign(
        selection="selection_arm",
        assigned="group",
        contacted="contacted",
        reference_arm="rule",
        planned_holdout_share=holdout_share,
        score="model_score",
        selected_by_both="selected_by_both" if arms == "overlap" else None,
    )
    seen = full[observed].copy()
    seen["group"], seen["contacted"] = full["recorded_group"], full["recorded_contact"]
    data = CausalData(
        seen,
        treatment="contacted",
        outcome=yname,
        covariates=["value", "tenure", "engagement", "activity", *extra],
    )
    return CampaignDataset(data=data, design=design, full=full, truth=CampaignTruth(per_arm, inter))
