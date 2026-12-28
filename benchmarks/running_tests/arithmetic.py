# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""The limits against published ones, and against a slow calculation (docs/design.md, 10.14.8, mark 7)."""

from __future__ import annotations

import numpy as np
from scipy import stats

from causal_finder.experiments._spending import careful, even, levels

SPEND = {"careful (O'Brien-Fleming type)": careful, "even (Pocock type)": even}
CAREFUL, EVEN = SPEND

#: Equally spaced looks, one-sided 0.025: (source, type, number of looks, {look: limit as printed}).
PUBLISHED = [
    (
        "gsDesign technical manual, Section 8.5.4",
        CAREFUL,
        4,
        {1: "4.333", 2: "2.963", 3: "2.359", 4: "2.014"},
    ),
    (
        "gsDesign technical manual, Section 8.1",
        EVEN,
        4,
        {1: "2.368328", 2: "2.367524", 3: "2.358168", 4: "2.350030"},
    ),
    ("PMC4024106, Table 2", CAREFUL, 5, {5: "2.03"}),
    ("PMC4024106, Table 2", EVEN, 5, {5: "2.39"}),
]
LINKS = {
    "gsDesign technical manual": "https://keaven.github.io/gsd-tech-manual/spendfn.html",
    "PMC4024106": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4024106/table/T2",
}


def limits(kind: str, looks: int) -> np.ndarray:
    shares = np.arange(1, looks + 1) / looks
    return stats.norm.isf(levels(shares, shares, SPEND[kind], 0.025))


def slowly(kind: str, looks: int, points: int = 6_001) -> np.ndarray:
    """The same limits from the definition: the sum's density on a fine grid up to each limit, by Simpson's rule."""
    from scipy.integrate import simpson
    from scipy.optimize import brentq

    step, spent, out = np.sqrt(1 / looks), 0.0, []
    x = f = None
    for k in range(1, looks + 1):
        budget = SPEND[kind](k / looks, 0.025) - spent

        def above(z, k=k, x=x, f=f):
            limit = z * np.sqrt(k / looks)
            return stats.norm.sf(limit / step) if x is None else simpson(f * stats.norm.sf((limit - x) / step), x=x)

        z = 9.0 if budget < 1e-13 else brentq(lambda z: above(z) - budget, 0, 9, xtol=1e-12)  # noqa: B023
        spent += 0.0 if budget < 1e-13 else budget
        out.append(z)
        y = np.linspace(-9 * np.sqrt(k / looks), z * np.sqrt(k / looks), points)
        if x is None:
            f = stats.norm.pdf(y, scale=step)
        else:
            parts = np.array_split(y, 60)
            f = np.concatenate([simpson(f * stats.norm.pdf(p[:, None], x, step), x=x, axis=1) for p in parts])
        x = y
    return np.array(out)


def compare() -> dict:
    published = []
    for source, kind, looks, printed in PUBLISHED:
        ours, slow = limits(kind, looks), slowly(kind, looks)
        for look, text in printed.items():
            digits = len(text.split(".")[1])
            published.append(
                {
                    "source": source,
                    "type": kind,
                    "looks": looks,
                    "look": look,
                    "published": text,
                    "ours": f"{ours[look - 1]:.{digits}f}",
                    "slowly": f"{slow[look - 1]:.{digits}f}",
                }
            )
    slow = []
    for kind in SPEND:
        for looks in (4, 28):
            ours = limits(kind, looks)
            used = np.isfinite(ours)  # the first looks of many have no budget worth the name
            off = np.abs(ours - slowly(kind, looks))[used].max()
            slow.append({"type": kind, "looks": looks, "difference": float(off)})
    return {"published": published, "slowly": slow}
