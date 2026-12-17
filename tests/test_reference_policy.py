"""Policy trees against EconML's ``PolicyTree`` (marker ``reference``).

Given the same reward matrix and every split point, a depth-1 tree is the
same problem for both, so the welfare must be equal. At depth 2 EconML grows
the tree greedily and ours searches exhaustively, so ours must be at least as
high in sample (a property of the search, not a claim about new data).
"""

import numpy as np
import pytest

from causal_finder.futures.policy import bin_features, search_tree

pytestmark = pytest.mark.reference
econml_policy = pytest.importorskip("econml.policy")


def _problem(seed, n=400):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=n), rng.integers(0, 4, n).astype(float), rng.uniform(size=n)])
    R = rng.normal(size=(n, 3)) + np.column_stack([np.zeros(n), X[:, 0], X[:, 2] - 0.5])
    return X, R


@pytest.mark.parametrize("seed", range(5))
def test_policy_tree_welfare_against_econml(seed):
    X, R = _problem(seed)
    n = len(X)
    bins, edges = bin_features(X, 10_000)  # every split point
    for depth in (1, 2):
        ref = econml_policy.PolicyTree(
            max_depth=depth, min_samples_leaf=10, min_samples_split=20, min_balancedness_tol=0.5, honest=False
        ).fit(X, R)
        theirs = R[np.arange(n), ref.predict(X)].sum()
        ours, _ = search_tree(R, bins, [len(e) for e in edges], depth, 10, np.ones(3, dtype=bool))
        if depth == 1:
            assert ours == pytest.approx(theirs, rel=1e-10)
        else:
            assert ours >= theirs - 1e-9
