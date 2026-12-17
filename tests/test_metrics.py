import pytest

import causal_finder as cf
from causal_finder.core.graph import DAG, PDAG
from causal_finder.evaluate import graph_metrics, score_effect, shd


def test_shd_counts_each_pair_once():
    t = DAG(edges=["a -> b", "b -> c"])
    assert shd(t, t) == 0
    assert shd(DAG(nodes="abc", edges=["b -> a", "b -> c"]), t) == 1  # reversed edge: one error
    assert shd(DAG(nodes="abc", edges=["a -> b"]), t) == 1  # missing edge
    assert shd(DAG(edges=["a -> b", "b -> c", "a -> c"]), t) == 1  # extra edge
    assert shd(PDAG(edges=["a -- b", "b -- c"]), t.to_cpdag()) == 0
    assert shd(PDAG(edges=["a -> b", "b -- c"]), t.to_cpdag()) == 1  # oriented where it should not be


def test_precision_recall():
    t = DAG(edges=["a -> b", "b -> c"])
    m = graph_metrics(DAG(nodes="abc", edges=["a -> b", "c -> b"]), t)
    assert m["adjacency_precision"] == 1.0 and m["adjacency_recall"] == 1.0
    assert m["arrowhead_precision"] == 0.5 and m["arrowhead_recall"] == 0.5
    with pytest.raises(ValueError):
        shd(DAG(edges=["a -> b"]), DAG(edges=["a -> c"]))


def test_score_effect_and_score():
    assert score_effect(1.1, 1.0, (0.9, 1.3)) == pytest.approx(
        {"estimate": 1.1, "truth": 1.0, "error": 0.1, "abs_error": 0.1, "covered": True, "ci_width": 0.4}
    )
    from causal_finder.simulate import linear_gaussian_scm, random_dag, simulate

    ds = simulate(linear_gaussian_scm(random_dag(6, 2.0, random_state=1), random_state=1), 100, random_state=0)
    assert cf.evaluate.score(cf.GraphResult(cf.Structure(), ds.truth.graph), ds.truth)["shd"] == 0.0
    # a learned CPDAG is scored against the true CPDAG, not the DAG
    assert cf.evaluate.score(cf.GraphResult(cf.Structure(), ds.truth.cpdag), ds.truth)["shd"] == 0.0
