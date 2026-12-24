"""Discovery compared with reference libraries (Section 8.4 of docs/design.md).

- PC: causal-learn, same Fisher-z test and alpha. Skeletons must match exactly.
  Orientations can differ: causal-learn's stable PC keeps the union of every
  separating set it finds, so one spurious independence can veto a true
  collider. Where they differ, the known truth decides: ours must be at least
  as close to the true class (it was strictly closer on every differing case
  in the Phase 2 benchmark notes).
- GES: causal-learn with the same BIC score; identical CPDAGs.
- DirectLiNGAM, ICALiNGAM, VARLiNGAM: the lingam package; same causal order and
  adjacency.
- Granger: statsmodels' bivariate test; identical F-statistics.
- NOTEARS has no reference here: gcastle needs PyTorch even for its linear
  NOTEARS, and the authors' code is not on PyPI. It is held to the known truth
  and the benchmark instead.
"""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

import causal_finder as cf
from causal_finder.discovery import GES, PC, DirectLiNGAM, Granger, ICALiNGAM, VARLiNGAM
from causal_finder.evaluate import shd
from causal_finder.simulate import linear_gaussian_scm, random_dag

pytestmark = pytest.mark.reference


def _from_causallearn(G: np.ndarray, names: list) -> cf.Graph:
    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = G[i, j], G[j, i]
            if a == -1 and b == 1:
                edges.append((names[i], names[j], "->"))
            elif a == 1 and b == -1:
                edges.append((names[j], names[i], "->"))
            elif a == -1 and b == -1:
                edges.append((names[i], names[j], "--"))
            elif a != 0 or b != 0:
                edges.append((names[i], names[j], "<->"))
    return cf.Graph(names, edges)


def _skeleton(g):
    return {frozenset((e.u, e.v)) for e in g.edges}


def _gaussian_cases(count, d=7, degree=2.5, n=5000):
    for s in range(count):
        dag = random_dag(d, degree, random_state=s)
        ds = cf.simulate.simulate(linear_gaussian_scm(dag, random_state=s), n, random_state=100 + s)
        yield dag, ds


def test_pc_matches_causal_learn_skeleton_and_is_no_further_from_truth():
    # like for like: our "standard" rule and causal-learn's uc_rule=0 both read colliders from one separating set
    pytest.importorskip("causallearn")
    from causallearn.search.ConstraintBased.PC import pc

    same = 0
    for dag, ds in _gaussian_cases(12):
        names = list(ds.data.columns)
        ours = PC(alpha=0.01, collider_rule="standard").fit(ds.data).estimate().estimate
        with contextlib.redirect_stdout(io.StringIO()):
            cg = pc(
                ds.data.frame.to_numpy(), 0.01, "fisherz", stable=True, uc_rule=0, uc_priority=2, show_progress=False
            )
        ref = _from_causallearn(cg.G.graph, names)
        assert _skeleton(ours) == _skeleton(ref)
        truth = dag.to_cpdag()
        assert shd(ours, truth) <= shd(ref, truth)
        same += ours == ref
    assert same >= 6  # identical on most graphs


def test_pc_default_majority_rule_is_no_further_from_truth_than_causal_learn():
    # the default "majority" rule against causal-learn's default (uc_rule=0) and its maxP rule (uc_rule=1)
    pytest.importorskip("causallearn")
    from causallearn.search.ConstraintBased.PC import pc

    totals = {"ours": 0, "uc0": 0, "uc1": 0}
    for dag, ds in _gaussian_cases(12):
        names = list(ds.data.columns)
        ours = PC(alpha=0.01).fit(ds.data).estimate().estimate
        truth = dag.to_cpdag()
        totals["ours"] += shd(ours, truth)
        for uc in (0, 1):
            X = ds.data.frame.to_numpy()
            with contextlib.redirect_stdout(io.StringIO()):
                cg = pc(X, 0.01, "fisherz", stable=True, uc_rule=uc, uc_priority=2, show_progress=False)
            ref = _from_causallearn(cg.G.graph, names)
            assert _skeleton(ours) == _skeleton(ref)
            if uc == 0:
                assert shd(ours, truth) <= shd(ref, truth)
            totals[f"uc{uc}"] += shd(ref, truth)
    assert totals["ours"] <= totals["uc1"]  # 27 vs 40 (and 47 for uc_rule=0) when written


def test_ges_matches_causal_learn():
    pytest.importorskip("causallearn")
    from causallearn.search.ScoreBased.GES import ges

    for _, ds in _gaussian_cases(8, n=3000):
        names = list(ds.data.columns)
        ours = GES().fit(ds.data).estimate().estimate
        with contextlib.redirect_stdout(io.StringIO()):
            ref = _from_causallearn(ges(ds.data.frame.to_numpy(), score_func="local_score_BIC")["G"].graph, names)
        assert ours == ref


def _uniform_cases(count, d=6, n=3000):
    for s in range(count):
        dag = random_dag(d, 2.0, random_state=s)
        ds = cf.simulate.simulate(linear_gaussian_scm(dag, noise="uniform", random_state=s), n, random_state=200 + s)
        frame = ds.data.frame[list(ds.data.columns)[::-1]]  # columns against the causal order
        yield frame


@pytest.mark.parametrize("ours,theirs", [("DirectLiNGAM", "DirectLiNGAM"), ("ICALiNGAM", "ICALiNGAM")])
def test_lingam_matches_the_lingam_package(ours, theirs):
    lingam = pytest.importorskip("lingam")
    for frame in _uniform_cases(6):
        names = list(frame.columns)
        if ours == "ICALiNGAM":  # ours standardises the columns for the order, so that units do not matter
            frame = (frame - frame.mean()) / frame.std(ddof=0)
        kw = {"random_state": 0} if ours == "ICALiNGAM" else {}
        m = {"DirectLiNGAM": DirectLiNGAM, "ICALiNGAM": ICALiNGAM}[ours](**kw).fit(cf.CausalData(frame))
        r = getattr(lingam, theirs)(**kw).fit(frame.to_numpy())
        assert m.causal_order_ == [names[k] for k in r.causal_order_]
        np.testing.assert_array_equal(m.weights_.to_numpy() != 0, r.adjacency_matrix_.T != 0)
        np.testing.assert_allclose(m.weights_.to_numpy(), r.adjacency_matrix_.T, atol=1e-6)


def _var_series(T=4000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.uniform(-1.7, 1.7, (T, 3))
    x = np.zeros((T, 3))
    for t in range(1, T):
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.6 * x[t - 1, 0] + 0.3 * x[t - 1, 1] + e[t, 1]
        x[t, 2] = 0.8 * x[t, 1] + 0.4 * x[t - 1, 2] + e[t, 2]
    return pd.DataFrame(x, columns=["a", "b", "c"]).assign(t=np.arange(T))


def test_varlingam_matches_the_lingam_package():
    lingam = pytest.importorskip("lingam")
    frame = _var_series()
    m = VARLiNGAM(lags=1).fit(cf.CausalData(frame, time="t"))
    r = lingam.VARLiNGAM(lags=1, criterion=None).fit(frame[["a", "b", "c"]].to_numpy())
    assert m.causal_order_ == [["a", "b", "c"][k] for k in r.causal_order_]
    for k in (0, 1):
        np.testing.assert_array_equal(m.weights_[k].to_numpy() != 0, r.adjacency_matrices_[k].T != 0)
        np.testing.assert_allclose(m.weights_[k].to_numpy(), r.adjacency_matrices_[k].T, atol=0.02)


def test_granger_f_statistics_match_statsmodels():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.stattools import grangercausalitytests

    frame = _var_series(T=600, seed=3)
    for lags in (1, 3):
        m = Granger(lags=lags, conditional=False).fit(cf.CausalData(frame, time="t"))
        for cause in "abc":
            for effect in "abc":
                if cause == effect:
                    continue
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    ref = grangercausalitytests(frame[[effect, cause]], maxlag=[lags])[lags][0]["ssr_ftest"]
                row = m.tests_.query("cause == @cause and effect == @effect").iloc[0]
                assert row["F"] == pytest.approx(ref[0], rel=1e-8)
                assert row["p_value"] == pytest.approx(ref[1], rel=1e-6, abs=1e-12)
                assert (row["df_den"], row["df_num"]) == (ref[2], ref[3])


def test_g_squared_p_values_match_causal_learn():
    pytest.importorskip("causallearn")
    from causallearn.utils.cit import CIT

    from causal_finder.discovery._common import prepare
    from causal_finder.discovery.ci_tests import GSquared
    from causal_finder.simulate import random_scm

    dag = random_dag(8, 2.0, random_state=0)
    ds = cf.simulate.simulate(
        random_scm(dag, kinds={"binary": 0.5, "categorical": 0.5}, random_state=0), 3000, random_state=1
    )
    prep = prepare(ds.data)
    ours, ref = GSquared(prep), CIT(prep.X.astype(int), "gsq")
    rng = np.random.default_rng(0)
    for _ in range(40):
        i, j = (int(v) for v in rng.choice(8, 2, replace=False))
        rest = [k for k in range(8) if k not in (i, j)]
        S = tuple(int(s) for s in rng.choice(rest, int(rng.integers(0, 3)), replace=False))
        assert ours.pvalue(i, j, S) == pytest.approx(ref(i, j, list(S)), abs=1e-10)
