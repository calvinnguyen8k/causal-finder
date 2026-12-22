# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Overlap (positivity) diagnostics from propensity scores and weights.

Weighting and doubly robust estimators divide by propensity scores, so a few
units with scores near 0 or 1 can dominate an estimate and make its interval
unreliable. These checks say how much of the sample is affected.
"""

from __future__ import annotations

import numpy as np

from ..core.result import Check

#: A propensity below this counts as extreme (Crump et al., 2009 suggest trimming at 0.1; 0.05 is milder).
EXTREME = 0.05
#: Warn when more than this share of the target population has an extreme propensity.
EXTREME_SHARE = 0.05
#: Warn when more than this share of propensities had to be clipped.
CLIPPED_SHARE = 0.01
#: Warn when an arm's effective sample size is below this share of its size.
ESS_SHARE = 0.25


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's effective sample size ``(sum w)^2 / sum w^2``."""
    w = np.asarray(weights, dtype=float)
    s2 = float(np.sum(w**2))
    return float(np.sum(w) ** 2 / s2) if s2 > 0 else 0.0


def overlap_weights(e_a: np.ndarray, e_b: np.ndarray) -> np.ndarray:
    """Overlap weights ``h = e_a e_b / (e_a + e_b)``: ``e (1 - e)`` for two arms (Li, Morgan and Zaslavsky, 2018).

    For more than two arms this is the pairwise version of the generalised
    overlap weights (Li and Li, 2019). They lie in ``[0, 1/4]`` when
    ``e_a + e_b <= 1``.
    """
    e_a, e_b = np.asarray(e_a, float), np.asarray(e_b, float)
    return e_a * e_b / np.maximum(e_a + e_b, 1e-12)


def overlap_arm_weights(e_a: np.ndarray, e_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``h / e_a`` and ``h / e_b``: the weight of a unit observed in each arm, bounded by 1."""
    e_a, e_b = np.asarray(e_a, float), np.asarray(e_b, float)
    s = np.maximum(e_a + e_b, 1e-12)
    return e_b / s, e_a / s


def overlap_population_check(X: np.ndarray, names, h: np.ndarray) -> Check:
    """Who the overlap-weighted effect is about: covariate means under the weights ``h`` against the sample.

    Informational (never warns): the overlap population is chosen, not
    estimated, but a reader needs to see how it differs from everyone.
    Differences are standardised by the sample standard deviation.
    """
    X = np.asarray(X, float)
    h = np.asarray(h, float)
    names = list(names)
    ess = effective_sample_size(h)
    value: dict = {"effective_n": ess, "n": int(len(h))}
    if X.shape[1] == 0 or h.sum() <= 0:
        return Check("overlap_population", "pass", value, message="the effect is weighted by e_a e_b / (e_a + e_b)")
    mw = np.average(X, axis=0, weights=h)
    m, sd = X.mean(axis=0), X.std(axis=0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        smd = np.where(sd > 0, (mw - m) / sd, 0.0)
    worst = int(np.argmax(np.abs(smd)))
    value.update(
        {
            "weighted_mean": dict(zip(names, np.round(mw, 4).tolist(), strict=True)),
            "sample_mean": dict(zip(names, np.round(m, 4).tolist(), strict=True)),
            "smd_vs_sample": dict(zip(names, np.round(smd, 4).tolist(), strict=True)),
        }
    )
    return Check(
        "overlap_population",
        "pass",
        value,
        message=(
            f"the overlap-weighted population (effective size {ess:.0f} of {len(h)}) differs most from the sample in "
            f"{names[worst]!r} (weighted mean {mw[worst]:.3g} vs {m[worst]:.3g}, {smd[worst]:+.2f} SD); the effect "
            "describes the units who could have received either arm"
        ),
    )


def overlap_checks(
    e_a: np.ndarray,
    e_b: np.ndarray,
    in_a: np.ndarray,
    in_b: np.ndarray,
    population: str = "all",
    clip: float = 0.0,
    n_clipped: int = 0,
    labels: tuple[str, str] = ("arm", "reference"),
) -> list[Check]:
    """Overlap, clipping and effective-sample-size checks for one contrast.

    ``e_a`` and ``e_b`` are the (clipped) probabilities of the two arms for
    every unit; ``in_a`` and ``in_b`` mark the units observed in each.
    Which propensities matter depends on the target population: both for the
    ATE, the reference arm's for the ATT (treated units need comparable
    reference units) and the arm's for the ATC. For the overlap-weighted
    effect (``population="overlap"``) extreme propensities are reported but
    never warned about: the weights are bounded, and units with extreme
    propensities get little weight.
    """
    e_a, e_b = np.asarray(e_a, float), np.asarray(e_b, float)
    in_a, in_b = np.asarray(in_a, bool), np.asarray(in_b, bool)
    la, lb = labels
    if population == "all":
        target = np.ones(len(e_a), dtype=bool)
        low = np.minimum(e_a, e_b)
        w_a, w_b = 1 / e_a[in_a], 1 / e_b[in_b]
    elif population == "treated":
        target = in_a
        low = e_b
        w_a, w_b = np.ones(in_a.sum()), (e_a / e_b)[in_b]
    elif population == "control":
        target = in_b
        low = e_a
        w_a, w_b = (e_b / e_a)[in_a], np.ones(in_b.sum())
    else:
        target = np.ones(len(e_a), dtype=bool)
        low = np.minimum(e_a, e_b)
        wa_all, wb_all = overlap_arm_weights(e_a, e_b)
        w_a, w_b = wa_all[in_a], wb_all[in_b]
    share = float(np.mean(low[target] < EXTREME)) if target.any() else 0.0
    bounded = population == "overlap"
    checks = [
        Check(
            "overlap",
            "warn" if share > EXTREME_SHARE and not bounded else "pass",
            {
                "share_extreme": share,
                f"min_propensity_{la}": float(e_a.min()),
                f"min_propensity_{lb}": float(e_b.min()),
            },
            threshold={"propensity": EXTREME, "share": EXTREME_SHARE},
            message=(
                f"{share:.1%} of the units have a propensity below {EXTREME} for an arm; overlap weights give them "
                "little weight, so the estimate does not lean on them"
                if bounded
                else f"{share:.1%} of the target units have a propensity below {EXTREME} for an arm they are compared "
                "with; estimates there lean on extrapolation"
                if share > EXTREME_SHARE
                else f"{share:.1%} of the target units have a propensity below {EXTREME}"
            ),
        )
    ]
    n = len(e_a)
    clipped_share = n_clipped / max(n, 1)
    # the ATT and ATC clip one arm only, from below (see _CrossFitted._clipped)
    one_sided = {"treated": lb, "control": la}.get(population)
    bounds = f"[{clip}, {1 - clip}]" if one_sided is None else f"at least {clip} (arm {one_sided!r} only)"
    if bounded:
        checks.append(
            Check(
                "propensity_clipping",
                "pass",
                {"clip": None, "share_clipped": 0.0},
                message="no clipping: overlap weights are bounded",
            )
        )
    else:
        checks.append(
            Check(
                "propensity_clipping",
                "warn" if clipped_share > CLIPPED_SHARE else "pass",
                {"clip": clip, "share_clipped": clipped_share},
                threshold=CLIPPED_SHARE,
                message=(
                    f"{clipped_share:.1%} of the propensities were clipped to {bounds}; the estimate then "
                    "targets a slightly different population and its bias grows with the clipped share"
                    if clipped_share > CLIPPED_SHARE
                    else f"{clipped_share:.2%} of the propensities were clipped to {bounds}"
                ),
            )
        )
    ess = {la: effective_sample_size(w_a), lb: effective_sample_size(w_b)}
    sizes = {la: int(in_a.sum()), lb: int(in_b.sum())}
    ratio = min(ess[k] / sizes[k] for k in ess if sizes[k] > 0)
    checks.append(
        Check(
            "effective_sample_size",
            "warn" if ratio < ESS_SHARE else "pass",
            {"ess": ess, "n": sizes},
            threshold=ESS_SHARE,
            message=(
                f"weighting leaves an effective sample size of {ratio:.0%} of an arm's size: a few units carry the "
                "estimate"
                if ratio < ESS_SHARE
                else f"the smallest effective sample size is {ratio:.0%} of its arm's size"
            ),
        )
    )
    return checks
