"""FittedSCM against DoWhy's gcm on additive noise models (marker ``reference``).

With the same mechanism models fitted on all rows (``n_folds=None``), abduction-action-prediction gives
the same unit counterfactuals as ``gcm.counterfactual_samples``: linear mechanisms and boosted trees.
"""

import warnings

import numpy as np
import pytest

import causal_finder as cf
from causal_finder.simulate.mechanisms import Additive, Gaussian, Linear

pytestmark = pytest.mark.reference


def _dowhy_counterfactuals(ds, regressor_factory, do, units):
    gcm = pytest.importorskip("dowhy.gcm")
    nx = pytest.importorskip("networkx")
    g = nx.DiGraph()
    g.add_nodes_from(ds.graph.nodes)
    g.add_edges_from((u, v) for u in ds.graph.nodes for v in ds.graph.children(u))
    scm = gcm.InvertibleStructuralCausalModel(g)
    for node in g.nodes:
        if g.in_degree(node) == 0:
            scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
        else:
            scm.set_causal_mechanism(node, gcm.AdditiveNoiseModel(regressor_factory()))
    df = ds.data.frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gcm.config.disable_progress_bars()
        gcm.fit(scm, df)
        return gcm.counterfactual_samples(
            scm, {k: (lambda x, v=v: v) for k, v in do.items()}, observed_data=df.loc[units]
        )


WORLD = cf.simulate.SCM(
    {
        "z": Linear(),
        "x": Linear({"z": 1.0}),
        "m": Additive(lambda pa: 2 * np.sin(pa["x"]) + 0.5 * pa["z"], ["x", "z"], noise=Gaussian(0.5)),
        "y": Linear({"m": 1.5, "z": -1.0, "x": 0.3}),
    }
)


def test_linear_mechanisms_equal_dowhy():
    gcm = pytest.importorskip("dowhy.gcm")
    ds = cf.simulate.simulate(WORLD, 3000, random_state=0)
    units = list(range(200))
    ref = _dowhy_counterfactuals(ds, gcm.ml.create_linear_regressor, {"x": 2.0}, units)
    ours = (
        cf.counterfactual.FittedSCM(ds.graph, mechanisms="linear", n_folds=None, check_mechanisms=False)
        .fit(ds.data)
        .estimate(cf.Counterfactual(do={"x": 2.0}, outcome=["m", "y"], units=units))
    )
    np.testing.assert_allclose(ours.estimate.to_numpy(), ref[["m", "y"]].to_numpy(), atol=1e-9)


def test_boosted_mechanisms_equal_dowhy():
    gcm = pytest.importorskip("dowhy.gcm")
    from sklearn.ensemble import HistGradientBoostingRegressor

    from causal_finder.estimation.nuisance import BOOSTING

    def make():
        return HistGradientBoostingRegressor(random_state=0, **BOOSTING)

    ds = cf.simulate.simulate(WORLD, 3000, random_state=1)
    units = list(range(200))
    ref = _dowhy_counterfactuals(ds, lambda: gcm.ml.SklearnRegressionModel(make()), {"x": -1.0}, units)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = (
            cf.counterfactual.FittedSCM(ds.graph, mechanisms=make(), n_folds=None, check_mechanisms=False)
            .fit(ds.data)
            .estimate(cf.Counterfactual(do={"x": -1.0}, outcome=["m", "y"], units=units))
        )
    np.testing.assert_allclose(ours.estimate.to_numpy(), ref[["m", "y"]].to_numpy(), atol=1e-9)
    # both are close to the stored truth, which neither saw
    truth = ds.truth.counterfactual(cf.Counterfactual(do={"x": -1.0}, outcome=["m", "y"], units=units))
    assert np.mean(np.abs(ours.estimate.to_numpy() - truth.to_numpy())) < 0.5
