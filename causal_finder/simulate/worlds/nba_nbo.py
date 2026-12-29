# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""A synthetic next-best-offer world: several offers, heterogeneous uptake, a legacy targeting rule.

**Next best action (NBA)** or **next best offer (NBO)** means choosing, for
each customer, the action or product offer that does the most good compared
with doing nothing, or choosing nothing. NBA is the general term (any
action); NBO is the case where the actions are product offers, which is what
this world simulates. Causally it is an uplift question (how much does each
offer change this customer's chance of buying?) followed by a policy (who
gets which offer, within a budget).

Fully synthetic: variables, effects and costs are invented to exercise the
methods, not taken from any bank.

Each customer receives one of ``none``, ``credit_card``, ``personal_loan``
or ``savings_plus``. The outcome ``converted`` is any new product taken up
within the window; ``margin`` is its value net of the offer's cost. Who
responds to which offer depends on age, income and digital use, so the best
offer differs between customers. With ``randomized=False`` offers follow a
legacy rule that uses the same covariates (observed confounding), plus an
optional hidden "intent" that drives both targeting and conversion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special

from ...core.random import RandomState
from ..dataset import SimulatedDataset, simulate
from ..mechanisms import Categorical, Custom, Deterministic, Gaussian, Linear, Poisson, Threshold, Uniform01
from ..scm import SCM

OFFERS = ("none", "credit_card", "personal_loan", "savings_plus")
"""The offers of the ``nba_nbo`` world; ``"none"`` is the control."""
#: Value of a conversion and cost of making each offer, in arbitrary currency units.
VALUE = {"none": 0.0, "credit_card": 120.0, "personal_loan": 300.0, "savings_plus": 80.0}
COST = {"none": 0.0, "credit_card": 15.0, "personal_loan": 25.0, "savings_plus": 5.0}


def _arm_logits(age, inc, dig) -> list:
    """Each offer's shift of the conversion log-odds, in OFFERS order."""
    age, inc, dig = (np.asarray(v, dtype=float) for v in (age, inc, dig))
    cc = 1.2 - 0.04 * (age - 30) + 0.5 * dig  # young, digital customers
    pl = 0.9 - 0.8 * (inc - 3.2) ** 2  # middle incomes
    sp = -0.3 + 0.9 * (inc - 3.2) + 0.02 * (age - 40)  # higher income, older
    return [np.zeros_like(age), cc, pl, sp]


def expected_outcomes(
    covariates: pd.DataFrame,
    outcome: str = "margin",
    hidden_confounding: float = 0.0,
    effect_scale: float = 1.0,
) -> pd.DataFrame:
    """Exact ``E[outcome(offer) | covariates]`` for every offer (columns: OFFERS).

    ``covariates`` has ``age``, ``log_income``, ``digital`` and
    ``products_held``. The hidden intent is independent of them, so it is
    integrated out (Gauss-Hermite). Used for the true optimal policy and
    true policy values; ``outcome`` is ``"margin"`` or ``"converted"``.
    """
    if outcome not in ("margin", "converted"):
        raise ValueError("outcome is 'margin' or 'converted'")
    hc = float(hidden_confounding)
    age, inc = covariates["age"].to_numpy(float), covariates["log_income"].to_numpy(float)
    dig, ph = covariates["digital"].to_numpy(float), covariates["products_held"].to_numpy(float)
    base = 0.15 * ph + 0.3 * dig - 3.0
    nodes, weights = np.polynomial.hermite_e.hermegauss(40) if hc else (np.zeros(1), np.ones(1))
    weights = weights / weights.sum()
    out = {}
    for o, eff in zip(OFFERS, _arm_logits(age, inc, dig), strict=True):
        eta = (effect_scale * eff + base)[:, None] + 0.9 * hc * nodes[None, :]
        p = special.expit(eta) @ weights
        out[o] = p * VALUE[o] - COST[o] if outcome == "margin" else p
    return pd.DataFrame(out, index=covariates.index)


def nba_scm(hidden_confounding: float = 0.0, randomized: bool = False, effect_scale: float = 1.0) -> SCM:
    """The model behind :func:`nba_nbo`."""
    hc = float(hidden_confounding)

    def uplift_logit(pa):
        o = np.asarray(pa["offer"], dtype=int)
        logits = _arm_logits(pa["age"], pa["log_income"], pa["digital"])
        return effect_scale * np.choose(o, logits)

    mechs = {
        "age": Custom(lambda pa, u: 20.0 + 50.0 * u, parents=(), noise=Uniform01()),
        "log_income": Linear({"age": 0.012}, intercept=2.7, noise=Gaussian(0.45)),
        "digital": Threshold({"age": -0.06}, intercept=2.4),
        "products_held": Poisson({"age": 0.01, "log_income": 0.2}, intercept=-0.5),
        "intent": Linear({}, noise=Gaussian(1.0)),
    }
    if randomized:
        mechs["offer"] = Categorical.from_probs(OFFERS, [0.25] * 4)
    else:
        nz = lambda d: {k: v for k, v in d.items() if v != 0}  # noqa: E731
        mechs["offer"] = Categorical(
            OFFERS,
            scores={
                "credit_card": nz({"digital": 1.0, "age": -0.03, "intent": 0.6 * hc}),
                "personal_loan": nz({"log_income": 0.8, "products_held": 0.2, "intent": 0.8 * hc}),
                "savings_plus": nz({"log_income": 1.2, "intent": 0.3 * hc}),
            },
            intercepts={"credit_card": 0.5, "personal_loan": -2.5, "savings_plus": -3.5},
        )
    base = {"products_held": 0.15, "digital": 0.3}
    if hc:
        base["intent"] = 0.9 * hc
    mechs["converted"] = Threshold(
        f=lambda pa: uplift_logit(pa) + sum(c * pa[k] for k, c in base.items()),
        parents=("offer", "age", "log_income", "digital", *base),
        intercept=-3.0,
    )
    value = np.array([VALUE[o] for o in OFFERS])
    cost = np.array([COST[o] for o in OFFERS])
    mechs["margin"] = Deterministic(
        lambda pa: (
            pa["converted"] * value[np.asarray(pa["offer"], dtype=int)] - cost[np.asarray(pa["offer"], dtype=int)]
        ),
        parents=("converted", "offer"),
    )
    hidden = {"intent"}
    return SCM(mechs, hidden=hidden)


def nba_nbo(
    n: int = 20_000,
    hidden_confounding: float = 0.0,
    randomized: bool = False,
    effect_scale: float = 1.0,
    random_state: RandomState = None,
) -> SimulatedDataset:
    """Simulate the next-best-offer world.

    Each row is a customer: ``age``, ``log_income``, ``digital`` (1 if they
    use digital banking), ``products_held``, the ``offer`` they got,
    ``converted`` (1 if they took up a new product in the window) and
    ``margin`` (the product's value if converted, minus the offer's cost, in
    made-up units; see ``VALUE`` and ``COST``).

    True effects are exact for the customers drawn: each offer's uplift
    against ``none``, per customer (``cf.ITE``, ``cf.Uplift``) and on average
    (a credit card offer raises conversion from about 7% to 17%), and the
    value of any policy. :func:`expected_outcomes` gives each customer's
    exact expected outcome under every offer, for the true best policy.

    Roles: treatment ``offer`` (four arms, ``none`` is control), outcome
    ``converted``, covariates ``age``, ``log_income``, ``digital``,
    ``products_held``. ``margin`` is a second outcome for value-based policies.
    """
    scm = nba_scm(hidden_confounding, randomized, effect_scale)
    return simulate(
        scm,
        n,
        random_state,
        treatment="offer",
        outcome="converted",
        covariates=["age", "log_income", "digital", "products_held"],
        name="nba_nbo",
    )
