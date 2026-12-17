import pytest

from causal_finder.core.exceptions import NotIdentified
from causal_finder.core.graph import ADMG, DAG
from causal_finder.core.identify import identify, is_frontdoor, is_valid_adjustment


def test_confounder_is_adjusted_for():
    g = DAG(edges=["z -> t", "z -> y", "t -> y"])
    r = identify(g, "t", "y")
    assert r.strategy == "backdoor" and r.adjustment == {"z"}


def test_mediator_is_never_adjusted_for():
    g = DAG(edges=["z -> t", "z -> y", "t -> m", "m -> y"])
    r = identify(g, "t", "y")
    assert r.adjustment == {"z"}
    assert not is_valid_adjustment(g, "t", "y", {"z", "m"})


def test_m_bias_collider_must_not_be_adjusted_for():
    g = DAG(edges=["u1 -> t", "u1 -> m", "u2 -> m", "u2 -> y", "t -> y"])
    r = identify(g, "t", "y", hidden=["u1", "u2"])
    assert r.adjustment == frozenset()
    assert not is_valid_adjustment(g, "t", "y", {"m"}, hidden=["u1", "u2"])
    assert is_valid_adjustment(g, "t", "y", set(), hidden=["u1", "u2"])


def test_optimal_set_prefers_outcome_parents():
    # w only affects y: the optimal set includes it (precision), the minimal one need not
    g = DAG(edges=["z -> t", "z -> y", "t -> y", "w -> y"])
    r = identify(g, "t", "y")
    assert r.alternatives["optimal"] == {"z", "w"}
    assert r.alternatives["minimal"] == {"z"}
    assert r.adjustment == {"z", "w"}


def test_frontdoor_when_backdoor_fails():
    g = DAG(edges=["u -> t", "u -> y", "t -> m", "m -> y"])
    r = identify(g, "t", "y", hidden=["u"])
    assert r.strategy == "frontdoor" and r.mediators == {"m"}
    assert is_frontdoor(g.latent_projection(["u"]), "t", "y", ["m"])


def test_bow_is_not_identified():
    with pytest.raises(NotIdentified, match="hidden common cause"):
        identify(ADMG(edges=["t -> y", "t <-> y"]), "t", "y")


def test_no_path_means_no_effect():
    g = DAG(edges=["y -> t"])
    assert identify(g, "t", "y").strategy == "no_effect"


def test_hidden_confounder_with_observed_proxy_path():
    # t <- z <- u -> y: adjusting for z blocks the path even though u is hidden
    g = DAG(edges=["u -> z", "z -> t", "u -> y", "t -> y"])
    r = identify(g, "t", "y", hidden=["u"])
    assert r.strategy == "backdoor" and r.adjustment == {"z"}


def test_rejects_cpdags():
    from causal_finder.core.exceptions import GraphError
    from causal_finder.core.graph import PDAG

    with pytest.raises(GraphError):
        identify(PDAG(edges=["t -- y"]), "t", "y")


def test_canonical_set_valid_on_random_graphs():
    """Whenever any adjustment set exists, the returned one is valid (checked against brute force)."""
    from itertools import chain, combinations

    import numpy as np

    from causal_finder.simulate.generators import random_dag

    rng = np.random.default_rng(3)
    for seed in range(15):
        g = random_dag(7, 2.5, random_state=seed)
        t, y = sorted(rng.choice(g.nodes, 2, replace=False))
        if y not in g.descendants(t):
            continue
        others = [n for n in g.nodes if n not in (t, y)]
        any_valid = any(
            is_valid_adjustment(g, t, y, set(s))
            for s in chain.from_iterable(combinations(others, k) for k in range(len(others) + 1))
        )
        if any_valid:
            r = identify(g, t, y)
            assert r.strategy == "backdoor"
            assert is_valid_adjustment(g, t, y, r.adjustment)
