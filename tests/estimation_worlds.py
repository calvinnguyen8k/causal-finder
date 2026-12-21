"""Small worlds with known truth for the effect estimators' tests.

Each is built so that a stated set of models is correctly specified, which
makes "the estimator recovers the truth" and "the interval covers at the
nominal rate" sharp checks.
"""

import numpy as np
from scipy import special

from causal_finder.simulate import SCM, Bernoulli, Custom, Gaussian, Linear, Logistic, Threshold, Uniform01, simulate


def confounded_binary(
    n=2_000,
    seed=0,
    overlap=1.0,
    hidden=0.0,
    nonlinear=False,
    binary_outcome=False,
):
    """Binary treatment ``t``, confounders ``x1``, ``x2`` (continuous) and ``x3`` (binary).

    - Propensity: logistic in ``overlap * (0.8 x1 - 0.5 x2) + 0.5 x3 - 0.3 (+ hidden * u)``,
      so a logistic propensity model is correctly specified (without ``hidden``).
    - Outcome (continuous): ``1 + t (2 + x1) + x1 + 0.5 x2 - x3 (+ hidden * u) + N(0, 1)``,
      linear within each arm; ``nonlinear=True`` adds ``sin(2 x1) + x2^2 / 2`` (same in both arms).
    - Outcome (``binary_outcome=True``): logistic in ``-2.2 + 0.8 t + 0.6 x1 - 0.5 x3 (+ hidden * u)``.

    True ATE (continuous outcome) is 2.
    """
    mechs = {
        "x1": Linear({}, noise=Gaussian(1.0)),
        "x2": Linear({}, noise=Gaussian(1.0)),
        "x3": Bernoulli(0.4),
    }
    # the hidden confounder is in the model (and its graph) only when it has an effect
    u = ("u",) if hidden else ()
    if hidden:
        mechs["u"] = Linear({}, noise=Gaussian(1.0))

    def h(pa):
        return hidden * pa["u"] if hidden else 0.0

    def t_eta(pa):
        return overlap * (0.8 * pa["x1"] - 0.5 * pa["x2"]) + 0.5 * pa["x3"] + h(pa)

    mechs["t"] = Custom(
        lambda pa, e: (t_eta(pa) - 0.3 + e > 0).astype(np.int64),
        parents=("x1", "x2", "x3", *u),
        noise=Logistic(1.0),
        kind="binary",
    )
    if binary_outcome:
        mechs["y"] = Custom(
            lambda pa, e: (-2.2 + 0.8 * pa["t"] + 0.6 * pa["x1"] - 0.5 * pa["x3"] + h(pa) + e > 0).astype(np.int64),
            parents=("t", "x1", "x3", *u),
            noise=Logistic(1.0),
            kind="binary",
        )
    else:

        def y_fn(pa, e):
            t, x1, x2, x3 = pa["t"], pa["x1"], pa["x2"], pa["x3"]
            out = 1 + t * (2 + x1) + x1 + 0.5 * x2 - x3 + h(pa) + e
            if nonlinear:
                out = out + np.sin(2 * x1) + x2**2 / 2
            return out

        mechs["y"] = Custom(y_fn, parents=("t", "x1", "x2", "x3", *u), noise=Gaussian(1.0))
    scm = SCM(mechs, hidden=set(u))
    return simulate(scm, n, seed, treatment="t", outcome="y", covariates=["x1", "x2", "x3"], name="confounded")


def overlap_world(n=4_000, seed=0, overlap=3.0, constant_effect=False):
    """``confounded_binary(nonlinear=True)`` with a ``Threshold`` treatment, so the true propensity is exact.

    Propensity: ``expit(overlap * (0.8 x1 - 0.5 x2) + 0.5 x3 - 0.3)``; with
    ``overlap=3`` about 11% of units have a propensity below 1% or above 99%.
    Outcome: ``1 + t * tau + x1 + 0.5 x2 - x3 + sin(2 x1) + x2^2 / 2 + N(0, 1)``,
    ``tau = 2 + x1`` (or ``2``). Covariate ``x4`` is pure noise.
    """
    mechs = {
        "x1": Linear({}, noise=Gaussian(1.0)),
        "x2": Linear({}, noise=Gaussian(1.0)),
        "x3": Bernoulli(0.4),
        "x4": Linear({}, noise=Gaussian(1.0)),
        "t": Threshold({"x1": 0.8 * overlap, "x2": -0.5 * overlap, "x3": 0.5}, intercept=-0.3),
    }

    def y_fn(pa, e):
        t, x1, x2, x3 = pa["t"], pa["x1"], pa["x2"], pa["x3"]
        tau = 2.0 if constant_effect else 2 + x1
        return 1 + t * tau + x1 + 0.5 * x2 - x3 + np.sin(2 * x1) + x2**2 / 2 + e

    mechs["y"] = Custom(y_fn, parents=("t", "x1", "x2", "x3"), noise=Gaussian(1.0))
    covs = ["x1", "x2", "x3", "x4"]
    return simulate(SCM(mechs), n, seed, treatment="t", outcome="y", covariates=covs, name="overlap")


def true_propensity(ds, overlap=1.0):
    f = ds.full
    return special.expit(overlap * (0.8 * f["x1"] - 0.5 * f["x2"]) + 0.5 * f["x3"] - 0.3).to_numpy()


def continuous_treatment(n=2_000, seed=0, heterogeneous=True):
    """Continuous treatment ``d`` with ``Var(d | x)`` and the effect both depending on binary ``x3``.

    ``d = 0.5 x1 + (1 + x3) e``, ``y = tau(x3) d + x1 + 0.5 x2 + N(0, 1)`` with
    ``tau = 1 + 2 x3`` (heterogeneous) or ``1.8`` (constant). ``P(x3 = 1) = 0.4``.

    ATE of one unit of ``d``: 1.8 either way. The partially linear model's
    estimand is ``E[Var(d|x) tau] / E[Var(d|x)] = (0.6 * 1 + 0.4 * 4 * 3) / (0.6 + 0.4 * 4) = 5.4 / 2.2``
    when heterogeneous.
    """
    mechs = {
        "x1": Linear({}, noise=Gaussian(1.0)),
        "x2": Linear({}, noise=Gaussian(1.0)),
        "x3": Bernoulli(0.4),
        "d": Custom(lambda pa, u: 0.5 * pa["x1"] + (1 + pa["x3"]) * u, parents=("x1", "x3"), noise=Gaussian(1.0)),
    }
    if heterogeneous:
        tau = lambda pa: 1 + 2 * pa["x3"]  # noqa: E731
    else:
        tau = lambda pa: 1.8  # noqa: E731
    mechs["y"] = Custom(
        lambda pa, u: tau(pa) * pa["d"] + pa["x1"] + 0.5 * pa["x2"] + u,
        parents=("d", "x1", "x2", "x3"),
        noise=Gaussian(1.0),
    )
    return simulate(SCM(mechs), n, seed, treatment="d", outcome="y", covariates=["x1", "x2", "x3"], name="continuous")


PLR_HETEROGENEOUS_ESTIMAND = 5.4 / 2.2


def randomized_binary(n=1_000, seed=0, p=0.5):
    """Randomised binary treatment; outcome ``2 + 1.5 t + x + t x / 2 + N(0, 1)``; ATE 1.5."""
    mechs = {
        "x": Linear({}, noise=Gaussian(1.0)),
        "t": Custom(lambda pa, u: (u < p).astype(np.int64), parents=(), noise=Uniform01(), kind="binary"),
    }
    mechs["y"] = Custom(
        lambda pa, u: 2 + 1.5 * pa["t"] + pa["x"] + 0.5 * pa["t"] * pa["x"] + u,
        parents=("t", "x"),
        noise=Gaussian(1.0),
    )
    return simulate(SCM(mechs), n, seed, treatment="t", outcome="y", covariates=["x"], name="randomized")
