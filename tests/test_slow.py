"""Large Monte Carlo checks, run nightly with ``pytest -m slow``."""

import numpy as np
import pytest
from scipy import stats

from causal_finder.simulate import linear_gaussian_scm, linear_total_effect, random_dag

pytestmark = pytest.mark.slow


def test_do_sampling_z_scores_are_standard_normal():
    """Over 200 random linear SCMs, (MC estimate - analytic) / SE should be N(0, 1).

    The share of |z| < 1.96 must fall inside the exact 99% binomial band around 95%.
    """
    zs = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        dag = random_dag(8, 2.5, random_state=seed, kind=["er", "scale_free", "layered"][seed % 3])
        scm = linear_gaussian_scm(dag, noise=["gaussian", "uniform", "laplace"][seed % 3], random_state=seed)
        # sorted: set order follows the per-process hash seed, which made the pairs (and the result) vary by run
        pairs = [(a, b) for a in sorted(dag.nodes) for b in sorted(dag.descendants(a))]
        if not pairs:
            continue
        t, y = pairs[rng.integers(len(pairs))]
        n = 20_000
        y1 = scm.do({t: 1.0}).evaluate(scm.sample_noise(n, rng))[y]
        y0 = scm.do({t: 0.0}).evaluate(scm.sample_noise(n, rng))[y]
        se = np.sqrt(y1.var(ddof=1) / n + y0.var(ddof=1) / n)
        zs.append((y1.mean() - y0.mean() - linear_total_effect(scm, t, y)) / se)
    zs = np.asarray(zs)
    k = int(np.sum(np.abs(zs) < 1.96))
    lo, hi = stats.binom.ppf([0.005, 0.995], len(zs), 0.95)
    assert lo <= k <= hi, f"{k} of {len(zs)} within 1.96 SE"
    assert stats.kstest(zs, "norm").pvalue > 0.001
