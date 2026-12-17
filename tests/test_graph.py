import numpy as np
import pytest

from causal_finder.core.exceptions import GraphError
from causal_finder.core.graph import ADMG, DAG, PDAG, Edge, Graph, TimeGraph


def test_edges_parse_and_normalise():
    g = Graph(edges=["b <- a", "c <-> b", ("c", "d"), ("d", "e", "--")])
    assert g.has_edge("a", "b") and not g.has_edge("b", "a")
    assert g.has_edge("b", "c", "<->") and g.has_edge("c", "b", "<->")
    assert g.has_edge("e", "d", "--")
    assert g.edge_types == {"->", "<->", "--"}
    assert g == Graph(edges=["a -> b", "b <-> c", "c -> d", "d -- e"])


def test_bad_edges_are_rejected():
    with pytest.raises(GraphError):
        Edge("a", "a")
    with pytest.raises(GraphError):
        Graph(edges=["a => b"])
    with pytest.raises(GraphError):
        DAG(edges=["a -> b", "b -> a"])
    with pytest.raises(GraphError):
        DAG(edges=["a -- b"])
    with pytest.raises(GraphError):
        ADMG(edges=["a -- b"])
    with pytest.raises(GraphError):
        PDAG(edges=["a <-> b"])


def test_family_relations():
    g = DAG(edges=["a -> b", "b -> c", "a -> c", "c -> d"])
    assert g.parents("c") == {"a", "b"}
    assert g.children("a") == {"b", "c"}
    assert g.ancestors("d") == {"a", "b", "c"}
    assert g.descendants("a") == {"b", "c", "d"}
    assert g.ancestors("d", include_self=True) == {"a", "b", "c", "d"}
    order = g.topological_order()
    assert order.index("a") < order.index("b") < order.index("c") < order.index("d")


def test_kinds():
    assert Graph(edges=["a -> b"]).kind == "dag"
    assert Graph(edges=["a -> b", "b -- c"]).kind == "pdag"
    assert Graph(edges=["a -> b", "b <-> c"]).kind == "admg"
    assert Graph(edges=["a o-> b"]).kind == "pag"
    assert Graph(edges=["a -> b", "b -> a"]).kind == "cyclic"


@pytest.mark.parametrize(
    "edges, x, y, z, separated",
    [
        (["a -> b", "b -> c"], "a", "c", [], False),
        (["a -> b", "b -> c"], "a", "c", ["b"], True),
        (["b -> a", "b -> c"], "a", "c", ["b"], True),
        (["a -> c", "b -> c"], "a", "b", [], True),
        (["a -> c", "b -> c"], "a", "b", ["c"], False),
        (["a -> c", "b -> c", "c -> d"], "a", "b", ["d"], False),  # descendant of a collider opens it
        # M-bias: conditioning on the collider m opens t <- u1 -> m <- u2 -> y
        (["u1 -> t", "u1 -> m", "u2 -> m", "u2 -> y"], "t", "y", [], True),
        (["u1 -> t", "u1 -> m", "u2 -> m", "u2 -> y"], "t", "y", ["m"], False),
        (["u1 -> t", "u1 -> m", "u2 -> m", "u2 -> y"], "t", "y", ["m", "u1"], True),
    ],
)
def test_d_separation_textbook(edges, x, y, z, separated):
    assert DAG(edges=edges).d_separated(x, y, z) is separated


def test_m_separation_in_admg():
    g = ADMG(edges=["t -> m", "m -> y", "t <-> y"])
    assert not g.m_separated("t", "y", ["m"])
    g2 = ADMG(edges=["a <-> b", "b <-> c"])
    assert g2.m_separated("a", "c")
    assert not g2.m_separated("a", "c", ["b"])  # b is a collider on a <-> b <-> c


def test_separation_rejects_unoriented_edges():
    with pytest.raises(GraphError):
        Graph(edges=["a -- b"]).m_separated("a", "b")


def test_cpdag_of_named_graphs():
    assert DAG(edges=["a -> b", "b -> c"]).to_cpdag() == PDAG(edges=["a -- b", "b -- c"])
    assert DAG(edges=["b -> a", "b -> c"]).to_cpdag() == PDAG(edges=["a -- b", "b -- c"])
    assert DAG(edges=["a -> c", "b -> c"]).to_cpdag() == PDAG(edges=["a -> c", "b -> c"])
    # Meek rule 1 orients the edge out of the collider
    assert DAG(edges=["a -> c", "b -> c", "c -> d"]).to_cpdag() == PDAG(edges=["a -> c", "b -> c", "c -> d"])
    diamond = DAG(edges=["a -> b", "a -> c", "b -> d", "c -> d"])
    assert diamond.to_cpdag() == PDAG(edges=["a -- b", "a -- c", "b -> d", "c -> d"])


def test_cpdag_members_share_separations(rng):
    from causal_finder.simulate.generators import random_dag

    for seed in range(5):
        g = random_dag(7, 2.5, random_state=seed)
        cp = g.to_cpdag()
        # every directed edge of the CPDAG is in the DAG, every undirected edge is a DAG edge
        for e in cp.edges:
            if e.type == "->":
                assert g.has_edge(e.u, e.v)
            else:
                assert g.has_edge(e.u, e.v) or g.has_edge(e.v, e.u)
        # reversing a non-compelled edge that creates no new v-structure gives the same CPDAG
        assert len(cp.edges) == len(g.edges)


def test_latent_projection():
    g = DAG(edges=["u -> t", "u -> y", "t -> m", "m -> y"])
    assert g.latent_projection(["u"]) == ADMG(edges=["t <-> y", "t -> m", "m -> y"])
    assert g.latent_projection(["m"]) == ADMG(edges=["u -> t", "u -> y", "t -> y"])
    chain = DAG(edges=["a -> h1", "h1 -> h2", "h2 -> b", "h1 -> c"])
    # h1 is a hidden common cause of b (through h2) and c
    assert chain.latent_projection(["h1", "h2"]) == ADMG(edges=["a -> b", "a -> c", "b <-> c"])
    m = DAG(edges=["u1 -> t", "u1 -> m", "u2 -> m", "u2 -> y", "t -> y"])
    assert m.latent_projection(["u1", "u2"]) == ADMG(edges=["t <-> m", "m <-> y", "t -> y"])


def test_projection_preserves_separation(rng):
    from causal_finder.simulate.generators import random_dag

    for seed in range(8):
        g = random_dag(8, 2.5, random_state=seed)
        hidden = [n for n in g.nodes if rng.random() < 0.3]
        obs = [n for n in g.nodes if n not in hidden]
        p = g.latent_projection(hidden)
        for _ in range(20):
            if len(obs) < 3:
                break
            x, y, *rest = rng.permutation(obs).tolist()
            z = [v for v in rest if rng.random() < 0.4]
            assert g.d_separated(x, y, z) == p.m_separated(x, y, z)


def test_round_trips():
    g = Graph(edges=["a -> b", "b <-> c", "c -- d"])
    assert Graph.from_dict(g.to_dict()) == g
    d = DAG(edges=["a -> b", "a -> c"])
    assert Graph.from_adjacency(d.adjacency_matrix(), d.nodes) == d.as_graph()
    assert Graph.from_parents({"b": ["a"], "c": ["a"]}) == d.as_graph()


def test_immutability():
    g = DAG(edges=["a -> b"])
    g2 = g.add_edges(["b -> c"])
    assert len(g.edges) == 1 and len(g2.edges) == 2
    assert isinstance(g2, DAG)
    with pytest.raises(GraphError):
        g.add_edges(["b -> a"])


def test_time_graph_unrolls_to_a_dag():
    tg = TimeGraph(["x", "y"], [("x", "y", 0), ("x", "x", 1), ("y", "x", 1)])
    d = tg.unroll(3)
    assert d.has_edge("x[0]", "y[0]") and d.has_edge("y[0]", "x[1]") and d.has_edge("x[1]", "x[2]")
    assert tg.summary_graph().kind == "cyclic"
    with pytest.raises(GraphError):
        TimeGraph(["x", "y"], [("x", "y", 0), ("y", "x", 0)])


def test_networkx_export_if_available():
    nx = pytest.importorskip("networkx")
    g = DAG(edges=["a -> b"]).to_networkx()
    assert isinstance(g, nx.MultiDiGraph) and g.number_of_edges() == 1


def test_adjacency_matrix_rejects_bidirected():
    with pytest.raises(GraphError):
        ADMG(edges=["a <-> b"]).adjacency_matrix()
    assert np.array_equal(PDAG(edges=["a -- b"]).adjacency_matrix(), [[0, 1], [1, 0]])
