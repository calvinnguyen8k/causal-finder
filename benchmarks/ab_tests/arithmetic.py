# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""``ABTest`` and ``validate.adjust`` against statsmodels and tea-tasting (docs/design.md, 10.13.8, mark 6)."""

from __future__ import annotations

import warnings
from importlib.metadata import version

import numpy as np

import causal_finder as cf
from causal_finder.experiments import ABTest, Metric, Ratio

MEANS = ("converted", "transactions", "fees")


def versions() -> str:
    return f"statsmodels {version('statsmodels')}, tea-tasting {version('tea-tasting')}"


def compare(seed: int, tests: int) -> list[dict]:
    """Relative differences, over ``tests`` simulated A/B tests with two variants of unequal size."""
    import statsmodels.api as sm
    import tea_tasting as tt
    from statsmodels.stats.multitest import multipletests

    warnings.simplefilter("ignore")
    out = []

    def add(what: str, reference: str, ours, theirs) -> None:
        for x, y in zip(np.ravel(ours), np.ravel(theirs), strict=True):
            out.append({"what": what, "reference": reference, "difference": abs(x - y) / max(abs(y), 1e-300)})

    for s in range(seed, seed + tests):
        lifts = {"a": {"converted": 0.1, "fee": 0.05}, "b": {"transactions": 0.1}}
        ds = cf.simulate.worlds.ab_test(5_000, {"control": 0.5, "a": 0.3, "b": 0.2}, lifts, random_state=s)
        frame = ds.data.frame
        z = np.column_stack([frame["variant"] == g for g in ("a", "b")]).astype(float)
        x = frame["pre_transactions"].to_numpy(float)
        x = (x - x.mean())[:, None]
        for adjust, X in ((None, z), ("lin", np.column_stack([z, x, z * x]))):
            test = ABTest("variant", "control", [Metric(c) for c in MEANS], adjust=adjust)
            t = test.fit(ds.data).estimate().table()
            name = "HC2" if adjust is None else "Lin with HC2"
            for c in MEANS:
                ref = sm.OLS(frame[c].to_numpy(float), sm.add_constant(X)).fit(cov_type="HC2")
                add(f"{name}: effects", "statsmodels", t.loc[c, "estimate"], ref.params[1:3])
                add(f"{name}: standard errors", "statsmodels", t.loc[c, "se"], ref.bse[1:3])

        ratio = Ratio("fees", "transactions")
        t = ABTest("variant", "control", [ratio]).fit(ds.data).estimate()
        metric = tt.RatioOfMeans("fees", "transactions", use_t=True, equal_var=False)
        for g in ("a", "b"):
            two = frame[frame["variant"].isin(["control", g])]
            two = two.assign(variant=(two["variant"] == g).astype(int))[["variant", "fees", "transactions"]]
            ref = tt.Experiment(m=metric).analyze(two)["m"]
            row = t.row(ratio.name, g)
            add("ratio: effects", "tea-tasting", [row["estimate"]], [ref.effect_size])
            half = (ref.effect_size_ci_upper - ref.effect_size_ci_lower) / 2
            add("ratio: interval widths", "tea-tasting", [(row["ci_high"] - row["ci_low"]) / 2], [half])

        p = np.random.default_rng(s).beta(0.3, 1.0, 25)
        for ours, theirs in (("holm", "holm"), ("bh", "fdr_bh"), ("by", "fdr_by")):
            add(
                f"{ours}: adjusted p-values",
                "statsmodels",
                cf.validate.adjust(p, ours),
                multipletests(p, method=theirs)[1],
            )
    return out
