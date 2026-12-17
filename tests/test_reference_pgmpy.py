"""Reference comparisons against pgmpy (MIT): separation and adjustment validity on the same graphs.

Run with ``pytest -m reference`` after ``pip install 'causal-finder[reference]'``.

The adjustment comparison needs pgmpy's generalised adjustment criterion
(Perković et al., 2018), which is on pgmpy's main branch (checked against
commit 2d97196, December 2026). Release 1.1.2 on PyPI checks only that the
treatment's parents are separated from the outcome and so accepts sets that
contain mediators; with that release the adjustment test is skipped.
"""

import inspect

import numpy as np
import pytest

from causal_finder.core.identify import identify, is_valid_adjustment
from causal_finder.simulate.generators import random_dag

pgmpy = pytest.importorskip("pgmpy")
from pgmpy.base import ADMG as PgADMG  # noqa: E402
from pgmpy.base import DAG as PgDAG  # noqa: E402
from pgmpy.identification import Adjustment  # noqa: E402

pytestmark = pytest.mark.reference


def _pg(dag, **roles):
    g = PgDAG([(e.u, e.v) for e in dag.edges], roles=roles or None)
    g.add_nodes_from(dag.nodes)
    return g


@pytest.mark.parametrize("seed", range(20))
def test_d_separation_agrees_with_pgmpy(seed):
    rng = np.random.default_rng(seed)
    dag = random_dag(8, 2.5, random_state=seed)
    pg = _pg(dag)
    for _ in range(30):
        x, y, *rest = rng.permutation(dag.nodes).tolist()
        z = [v for v in rest if rng.random() < 0.35]
        assert dag.d_separated(x, y, z) == (not pg.is_dconnected(x, y, observed=z))


@pytest.mark.parametrize("seed", range(20))
def test_m_separation_agrees_with_pgmpy(seed):
    rng = np.random.default_rng(1000 + seed)
    dag = random_dag(9, 2.5, random_state=1000 + seed)
    hidden = [n for n in dag.nodes if rng.random() < 0.3]
    admg = dag.latent_projection(hidden)
    directed = [(e.u, e.v) for e in admg.edges if e.type == "->"]
    bidirected = [(e.u, e.v) for e in admg.edges if e.type == "<->"]
    if "edge_list" in inspect.signature(PgADMG.__init__).parameters:
        pg = PgADMG(edge_list=[(u, v, "->") for u, v in directed] + [(u, v, "<>") for u, v in bidirected])
    else:
        pg = PgADMG(directed_ebunch=directed, bidirected_ebunch=bidirected)
    pg.add_nodes_from(admg.nodes)
    for _ in range(30):
        if len(admg.nodes) < 3:
            break
        x, y, *rest = rng.permutation(admg.nodes).tolist()
        z = [v for v in rest if rng.random() < 0.35]
        assert admg.m_separated(x, y, z) == pg.is_mseparated(x, y, z)


@pytest.mark.parametrize("seed", range(20))
def test_adjustment_validity_agrees_with_pgmpy(seed):
    if "forbidden" not in inspect.getsource(Adjustment):
        pytest.skip("this pgmpy release does not implement the generalised adjustment criterion")
    rng = np.random.default_rng(2000 + seed)
    dag = random_dag(7, 2.5, random_state=2000 + seed)
    pairs = [(a, b) for a in dag.nodes for b in dag.descendants(a)]
    if not pairs:
        pytest.skip("no causal pair")
    for _ in range(10):
        t, y = pairs[rng.integers(len(pairs))]
        others = [n for n in dag.nodes if n not in (t, y)]
        z = [v for v in others if rng.random() < 0.4]
        pg = _pg(dag, exposures=[t], outcomes=[y]).with_role("adjustment", z, inplace=False)
        assert is_valid_adjustment(dag, t, y, z) == Adjustment().validate(pg)
        # existence of an adjustment set agrees too
        _, found = Adjustment(variant="minimal").identify(_pg(dag, exposures=[t], outcomes=[y]))
        assert found == (identify(dag, t, y).strategy == "backdoor")
