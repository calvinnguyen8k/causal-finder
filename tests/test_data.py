import numpy as np
import pandas as pd
import pytest

from causal_finder.core.data import CausalData
from causal_finder.core.exceptions import LeakageError
from causal_finder.core.result import Provenance, check_no_leakage
from causal_finder.core.variables import VariableSpec, VarKind


@pytest.fixture
def frame(rng):
    n = 200
    return pd.DataFrame(
        {
            "t": rng.integers(0, 2, n),
            "y": rng.normal(size=n),
            "seg": rng.choice(["a", "b", "c"], n),
            "x": rng.normal(size=n),
            "dur": rng.exponential(5, n),
            "ev": rng.integers(0, 2, n),
        }
    )


def test_kinds_are_inferred_and_overridable(frame):
    d = CausalData(frame, treatment="t", outcome="y", covariates=["x", "seg"])
    assert d.kind("t") is VarKind.BINARY
    assert d.kind("y") is VarKind.CONTINUOUS
    assert d.kind("seg") is VarKind.CATEGORICAL
    assert d.specs["seg"].levels == ("a", "b", "c")
    d2 = CausalData(frame, types={"x": "continuous", "seg": VariableSpec("seg", "ordinal", levels=("c", "b", "a"))})
    assert d2.kind("seg") is VarKind.ORDINAL


def test_time_to_event(frame):
    tte = VariableSpec("churn", "time_to_event", duration="dur", event="ev")
    d = CausalData(frame, treatment="t", outcome="churn", types={"churn": tte})
    assert d.kind("churn") is VarKind.TIME_TO_EVENT
    bad = frame.assign(ev=frame.ev + 1)
    with pytest.raises(ValueError, match="0/1"):
        CausalData(bad, types={"churn": tte})


def test_validation(frame):
    with pytest.raises(KeyError):
        CausalData(frame, treatment="nope")
    with pytest.raises(ValueError):
        CausalData(frame, treatment="t", covariates=["t"])
    with pytest.raises(ValueError):
        CausalData(frame, types={"y": "binary"})
    with pytest.raises(ValueError):
        CausalData(frame.set_index(np.zeros(len(frame))))
    with pytest.raises(TypeError):
        CausalData(frame.to_numpy())


def test_does_not_change_or_share_the_callers_frame(frame):
    d = CausalData(frame, treatment="t")
    frame.loc[0, "y"] = 999.0
    assert d.frame.loc[0, "y"] != 999.0
    f = d.frame
    f.loc[1, "y"] = -999.0
    assert d.frame.loc[1, "y"] != -999.0


def test_split_and_folds_partition_rows(frame):
    d = CausalData(frame, treatment="t")
    tr, te = d.split(0.3, random_state=0)
    assert len(tr) + len(te) == len(d)
    assert not set(tr.index) & set(te.index)
    seen = []
    for train, test in d.folds(5, random_state=0, stratify="t"):
        assert not set(train) & set(test)
        seen.extend(test.tolist())
    assert sorted(seen) == list(range(len(d)))


def test_unit_grouping_keeps_units_together(rng):
    df = pd.DataFrame({"unit": np.repeat(np.arange(20), 5), "y": rng.normal(size=100)})
    d = CausalData(df, unit="unit")
    for train, test in d.folds(4, random_state=1):
        assert not set(df.unit.iloc[train]) & set(df.unit.iloc[test])


def test_leakage_check(frame):
    d = CausalData(frame)
    tr, te = d.split(0.5, random_state=0)
    prov = Provenance(fit_rows=tr.row_ids)
    assert check_no_leakage(prov, te.index) is False
    with pytest.raises(LeakageError):
        check_no_leakage(prov, d.index)
    assert check_no_leakage(prov, d.index, allow_in_sample=True) is True


def test_network_split_is_refused(frame):
    from scipy import sparse

    n = len(frame)
    a = sparse.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1])
    d = CausalData(frame, network=a)
    with pytest.raises(ValueError, match="network"):
        d.split(0.5)
