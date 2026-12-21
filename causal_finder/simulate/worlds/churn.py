# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""A synthetic retail-banking churn world with retention offers.

**Churn** is a customer leaving the bank: closing their accounts or moving
their money elsewhere. Banks try to keep customers with retention offers.
This world asks whether an offer (``fee_waiver``: fees waived, or
``rate_bump``: a better savings rate) reduces churn compared with no offer
(``none``), and for whom. Offers are targeted on engagement and balance, as
a bank would target them, so a naive comparison of offered and non-offered
customers is confounded.

Fully synthetic: the variables, effect sizes and functional forms are
invented to exercise the methods, not taken from any bank.

Churn is generated as an event time, so the same world gives exact truth for
both views of churn:

- yes/no: ``churned_6m`` (churned within the horizon), and
- time to churn: the ``churn`` time-to-event variable (``months_observed``,
  ``churned``), censored at the end of each customer's follow-up and, when
  ``dropout > 0``, by drop-out (for example account migration).

Offers change the churn hazard, with effects that depend on balance; an
optional hidden "financial stress" variable confounds offer assignment and
churn.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...core.random import RandomState
from ...core.variables import VariableSpec
from ..dataset import SimulatedDataset, simulate
from ..mechanisms import Categorical, Custom, Deterministic, Gaussian, Linear, Uniform01, WeibullTime
from ..scm import SCM

OFFERS = ("none", "fee_waiver", "rate_bump")


def _nz(coefs: dict) -> dict:
    """Drop zero coefficients, so a switched-off effect is also absent from the graph."""
    return {k: v for k, v in coefs.items() if isinstance(v, dict) or v != 0}


def churn_scm(
    offers: Sequence[str] = OFFERS,
    horizon: float = 6.0,
    max_follow_up: float = 24.0,
    dropout: float = 0.0,
    hidden_confounding: float = 0.0,
    randomized: bool = False,
    effect_scale: float = 1.0,
    dropout_by: float = 0.0,
) -> SCM:
    """The model behind :func:`churn`. Offer effects are log hazard ratios (negative reduces churn)."""
    offers = tuple(offers)
    if offers[0] != "none" or len(offers) < 2:
        raise ValueError("offers must start with 'none' and have at least one real offer")
    if horizon <= 0 or max_follow_up < horizon:
        raise ValueError("need 0 < horizon <= max_follow_up")
    hc = float(hidden_confounding)
    code = {o: i for i, o in enumerate(offers)}

    def offer_effect(pa):
        o = np.asarray(pa["offer"], dtype=int)
        lb = pa["log_balance"]
        eff = np.zeros(len(o))
        # A fee waiver helps low-balance customers most; a rate bump helps high-balance customers.
        if "fee_waiver" in code:
            eff = np.where(o == code["fee_waiver"], -0.2 - 0.5 / (1 + np.exp(2.0 * (lb - 2.0))), eff)
        if "rate_bump" in code:
            eff = np.where(o == code["rate_bump"], -0.7 / (1 + np.exp(-2.0 * (lb - 2.5))), eff)
        for extra in offers[1:]:
            if extra not in ("fee_waiver", "rate_bump"):
                eff = np.where(o == code[extra], -0.3, eff)
        return effect_scale * eff

    mechs = {
        "tenure": Custom(lambda pa, u: -4.0 * np.log(u), parents=(), noise=Uniform01()),
        "segment": Categorical.from_probs(("mass", "affluent", "sme"), (0.6, 0.3, 0.1)),
        "log_balance": Linear(
            {"tenure": 0.05, "segment": {"affluent": 1.5, "sme": 0.8}}, intercept=1.8, noise=Gaussian(0.8)
        ),
        "engagement": Linear({"tenure": 0.08}, intercept=-0.3, noise=Gaussian(1.0)),
        "stress": Linear({}, noise=Gaussian(1.0)),
    }
    if randomized:
        mechs["offer"] = Categorical.from_probs(offers, [1 / len(offers)] * len(offers))
    else:
        scores, intercepts = {}, {}
        for o in offers[1:]:
            if o == "fee_waiver":
                scores[o] = _nz({"engagement": -0.6, "stress": 0.8 * hc})
                intercepts[o] = -0.4
            elif o == "rate_bump":
                scores[o] = _nz({"log_balance": 0.7, "stress": 0.5 * hc})
                intercepts[o] = -2.0
            else:
                scores[o] = _nz({"engagement": 0.3, "stress": 0.3 * hc})
                intercepts[o] = -1.0
        mechs["offer"] = Categorical(offers, scores=scores, intercepts=intercepts)
    mechs["churn_time"] = WeibullTime(
        _nz({"tenure": -0.08, "engagement": -0.35, "log_balance": -0.15, "segment": {"sme": 0.3}, "stress": 0.7 * hc}),
        scale=0.03,
        shape=1.2,
        f=offer_effect,
        parents=("offer", "log_balance"),
    )
    span = max_follow_up - horizon
    mechs["follow_up"] = Custom(lambda pa, u: horizon + span * u, parents=(), noise=Uniform01())
    if dropout > 0:
        if dropout_by:
            # drop-out depends on engagement (less engaged customers leave the data more often): censoring is
            # informative marginally but independent of churn given the covariates
            mechs["dropout_time"] = Custom(
                lambda pa, u: -np.log(u) / (dropout * np.exp(-dropout_by * pa["engagement"])),
                parents=("engagement",),
                noise=Uniform01(),
            )
        else:
            mechs["dropout_time"] = Custom(lambda pa, u: -np.log(u) / dropout, parents=(), noise=Uniform01())
        cens = ("follow_up", "dropout_time")
    else:
        cens = ("follow_up",)
    mechs["censor_time"] = Deterministic(
        lambda pa: np.min(np.column_stack([pa[c] for c in cens]), axis=1), parents=cens
    )
    mechs["months_observed"] = Deterministic(
        lambda pa: np.minimum(pa["churn_time"], pa["censor_time"]), parents=("churn_time", "censor_time")
    )
    mechs["churned"] = Deterministic(
        lambda pa: (pa["churn_time"] <= pa["censor_time"]).astype(np.int64),
        parents=("churn_time", "censor_time"),
        kind="binary",
    )
    h = horizon
    label = _label(h)
    mechs[label] = Deterministic(
        lambda pa: (pa["churn_time"] <= h).astype(np.int64), parents=("churn_time",), kind="binary"
    )
    hidden = {"stress", "churn_time", "follow_up", "censor_time"} | ({"dropout_time"} if dropout > 0 else set())
    if dropout > 0:
        mechs[label + "_obs"] = Deterministic(
            lambda pa: np.where(pa["churn_time"] <= h, 1.0, np.where(pa["censor_time"] >= h, 0.0, np.nan)),
            parents=("churn_time", "censor_time"),
        )
        hidden.add(label)
    return SCM(mechs, hidden=hidden)


def _label(h: float) -> str:
    return f"churned_{h:g}m"


def churn(
    n: int = 20_000,
    offers: Sequence[str] = OFFERS,
    horizon: float = 6.0,
    max_follow_up: float = 24.0,
    dropout: float = 0.0,
    hidden_confounding: float = 0.0,
    randomized: bool = False,
    effect_scale: float = 1.0,
    dropout_by: float = 0.0,
    random_state: RandomState = None,
) -> SimulatedDataset:
    """Simulate the churn world.

    Observed: ``tenure``, ``segment``, ``log_balance``, ``engagement``,
    ``offer``, ``months_observed``, ``churned`` and ``churned_{horizon}m``
    (with ``dropout > 0`` the yes/no column is ``churned_{horizon}m_obs`` and is
    missing for customers censored before the horizon). Hidden: ``stress``,
    the uncensored ``churn_time`` and the censoring times.

    ``dropout`` is the monthly drop-out rate; ``dropout_by`` makes it depend on
    engagement (rate ``dropout * exp(-dropout_by * engagement)``), so that
    censoring is independent of churn only given the covariates.

    Each row is a customer: ``tenure`` (time with the bank), ``segment``
    (``mass``, ``affluent`` or ``sme`` for small businesses),
    ``log_balance``, ``engagement`` (how actively they use the bank) and the
    retention ``offer`` they got. ``churned_{horizon}m`` is 1 if they left
    within ``horizon`` months; ``months_observed`` and ``churned`` record
    time to churn, censored at the end of follow-up (``horizon`` to
    ``max_follow_up`` months).

    Roles: treatment ``offer``, outcome the yes/no churn column, covariates
    the four pre-treatment variables. The ``churn`` time-to-event variable is
    declared with ``latent_time="churn_time"``, so
    ``truth.answer(SurvivalEffect("offer", "churn", ...))`` works.

    The truth of the yes/no view is ``churned_{horizon}m``, defined for every
    customer whether or not it was observed.

    True effects are exact for the customers drawn: the simulator keeps each
    customer's noise, so it knows their churn under every offer. For example
    ``truth.answer(cf.ATE("offer", "churned_6m", ("fee_waiver", "none")))``
    is how the 6-month churn rate would change if every customer got a fee
    waiver instead of nothing (about 14% to 10% with the defaults).
    """
    if dropout_by and not dropout:
        raise ValueError("dropout_by needs dropout > 0")
    scm = churn_scm(offers, horizon, max_follow_up, dropout, hidden_confounding, randomized, effect_scale, dropout_by)
    label = _label(horizon)
    outcome = label if dropout == 0 else label + "_obs"
    tte = VariableSpec("churn", "time_to_event", duration="months_observed", event="churned", latent_time="churn_time")
    return simulate(
        scm,
        n,
        random_state,
        treatment="offer",
        outcome=outcome,
        covariates=["tenure", "segment", "log_balance", "engagement"],
        extra_specs=[tte],
        name="churn",
    )
