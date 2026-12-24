"""``validate.adjust``: hand-computed values, error rates on simulated p-values, and statsmodels."""

import numpy as np
import pandas as pd
import pytest

from causal_finder.validate import adjust

NAMES = {"holm": "holm", "bonferroni": "bonferroni", "bh": "fdr_bh", "by": "fdr_by"}


def test_values_by_hand():
    p = [0.03, 0.01, 0.04]
    assert adjust(p, "bonferroni") == pytest.approx([0.09, 0.03, 0.12])
    assert adjust(p, "holm") == pytest.approx([0.06, 0.03, 0.06])  # 3 x 0.01, 2 x 0.03, then not below 0.06
    assert adjust(p, "bh") == pytest.approx([0.04, 0.03, 0.04])  # 3/2 x 0.03 = 0.045, but 0.04 is below it
    assert adjust(p, "by") == pytest.approx(np.array([0.04, 0.03, 0.04]) * (1 + 1 / 2 + 1 / 3))


def test_index_is_kept_and_a_missing_value_still_counts_as_a_test():
    p = pd.Series([0.02, np.nan, 0.01], index=["b", "a", "c"], name="p")
    out = adjust(p, "holm")
    assert out.index.equals(p.index) and np.isnan(out["a"])
    assert out[["b", "c"]].to_list() == pytest.approx([0.04, 0.03])
    assert len(adjust([], "bh")) == 0


def test_bad_input_is_refused():
    for args in (([0.1], "sidak"), ([1.2],), ([-0.1],), ([[0.1, 0.2]],)):
        with pytest.raises(ValueError):
            adjust(*args)


def test_error_rates_on_simulated_p_values():
    """10 tests, 6 without an effect: Holm limits any false finding to 5%, BH the false share to 5% x 6/10."""
    from scipy.stats import norm

    rng, reps = np.random.default_rng(0), 4_000
    z = rng.normal(size=(reps, 10)) + np.r_[np.zeros(6), np.full(4, 3.0)]
    p = 2 * norm.sf(np.abs(z))
    holm = np.array([adjust(row, "holm") <= 0.05 for row in p])
    bh = np.array([adjust(row, "bh") <= 0.05 for row in p])
    se = np.sqrt(0.05 * 0.95 / reps)
    assert holm[:, :6].any(axis=1).mean() < 0.05 + 3 * se
    share = bh[:, :6].sum(axis=1) / np.maximum(bh.sum(axis=1), 1)
    assert share.mean() == pytest.approx(0.03, abs=3 * share.std() / np.sqrt(reps))
    assert bh[:, 6:].mean() > holm[:, 6:].mean()


@pytest.mark.reference
@pytest.mark.parametrize("method", NAMES)
def test_matches_statsmodels(method):
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(0)
    for m in (1, 2, 7, 50):
        p = np.round(rng.beta(0.5, 2, m), 2)  # rounding makes ties
        assert adjust(p, method) == pytest.approx(multitest.multipletests(p, method=NAMES[method])[1], abs=1e-12)
