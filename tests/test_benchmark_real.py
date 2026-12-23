"""The benchmark suite's real-data track (benchmarks/suite/cfbench/real): loaders, tasks, scoring, fetch.

Most tests run offline on small synthetic files with the real files' layout (the real data are downloaded by
``benchmarks/suite/fetch.py``, never committed). Tests marked ``real_data`` check published facts on the real
files and are skipped when they have not been fetched; CI's benchmark-suite job fetches them.
"""

import gzip
import io
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SUITE = Path(__file__).resolve().parents[1] / "benchmarks" / "suite"
sys.path.insert(0, str(SUITE))

from cfbench.leaderboard import paired, to_markdown  # noqa: E402
from cfbench.real import data, sources  # noqa: E402
from cfbench.real import tasks as rtasks  # noqa: E402
from cfbench.real.tasks import REAL_TASKS  # noqa: E402
from cfbench.runner import run  # noqa: E402
from cfbench.scoring import score  # noqa: E402
from cfbench.tasks import TASKS, all_tasks, make  # noqa: E402

GROUND_TRUTH_EDGES = [
    ("PKA", "Jnk"), ("PKC", "Jnk"), ("PKA", "P38"), ("PKC", "P38"), ("PKA", "Akt"), ("PIP3", "Akt"),
    ("PKA", "Erk"), ("Mek", "Erk"), ("PKA", "Mek"), ("PKC", "Mek"), ("Raf", "Mek"), ("PKA", "Raf"),
    ("PKC", "Raf"), ("PIP2", "PKC"), ("Plcg", "PKC"), ("PIP3", "PIP2"), ("Plcg", "PIP2"), ("PIP3", "Plcg"),
    ("PIP3", "PKA"), ("PKA", "PIP3"),
]  # fmt: skip


def _clear_caches():
    for f in (data.lalonde, data._ihdp_arrays, data.hillstrom, data._sachs_zip):
        f.cache_clear()


def _write_synthetic(root: Path) -> None:
    """Files with the real files' names, formats, sizes and published arm means, filled with random numbers."""
    rng = np.random.default_rng(0)
    lal = root / "lalonde"
    lal.mkdir(parents=True)
    for group, name in data.LALONDE_FILES.items():
        n = data.LALONDE_SIZES[group]
        x = np.column_stack(
            [
                np.full(n, 1.0 if group == "treated" else 0.0),
                rng.integers(17, 55, n),
                rng.integers(3, 17, n),
                rng.integers(0, 2, (n, 4)),
                rng.exponential(5000, (n, 3)) * rng.integers(0, 2, (n, 3)),
            ]
        )
        if group == "treated":
            x[:, 9] += 1000.0
        np.savetxt(lal / name, x, fmt="%.7e")
    ih = root / "ihdp"
    ih.mkdir()
    for split, n in (("train", 672), ("test", 75)):
        t = np.zeros((n, 100))
        t[: 125 if split == "train" else 14] = 1.0  # 139 treated in all
        mu0 = rng.normal(size=(n, 100))
        np.savez(
            ih / f"ihdp_npci_1-100.{split}.npz",
            x=rng.normal(size=(n, 25, 100)),
            t=t,
            yf=mu0 + 4 * t + rng.normal(size=(n, 100)),
            ycf=mu0 + 4 * (1 - t),
            mu0=mu0,
            mu1=mu0 + 4.0,
            ate=np.int64(4),
            yadd=np.int64(0),
            ymul=np.int64(1),
        )
    hs = root / "hillstrom"
    hs.mkdir()
    visits = {"No E-Mail": 2262, "Mens E-Mail": 3894, "Womens E-Mail": 3238}
    parts = []
    for arm, n in data.HILLSTROM_SIZES.items():
        v = np.zeros(n)
        v[rng.choice(n, visits[arm], replace=False)] = 1
        parts.append(
            pd.DataFrame(
                {
                    "recency": rng.integers(1, 13, n),
                    "history_segment": "1) $0 - $100",
                    "history": rng.exponential(240, n).round(2) + 29.99,
                    "mens": rng.integers(0, 2, n),
                    "womens": rng.integers(0, 2, n),
                    "zip_code": rng.choice(["Rural", "Surburban", "Urban"], n),
                    "newbie": rng.integers(0, 2, n),
                    "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
                    "segment": arm,
                    "visit": v.astype(int),
                    "conversion": (v * rng.integers(0, 2, n)).astype(int),
                    "spend": 0.0,
                }
            )
        )
    raw = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=0)
    with gzip.open(hs / "hillstorm_no_indices.csv.gz", "wt") as fh:
        raw.to_csv(fh, index=False)
    sa = root / "sachs"
    sa.mkdir()
    cells = pd.DataFrame(np.exp(rng.normal(3, 1, (853, 11))).round(2) + 1, columns=data.SACHS_VARIABLES)
    with zipfile.ZipFile(sa / "sachs.zip", "w") as z:
        z.writestr("Data Files/cd3cd28.csv", cells.to_csv(index=False))
        z.writestr("GroundTruth.csv", pd.DataFrame(GROUND_TRUTH_EDGES, columns=["from", "to"]).to_csv(index=False))


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    _write_synthetic(tmp_path)
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path)
    _clear_caches()
    yield tmp_path
    _clear_caches()


# ---------------------------------------------------------------------- registry and layout
def test_real_tasks_are_registered_apart_from_the_frozen_suite():
    assert not set(REAL_TASKS) & set(TASKS)  # v2 and its manifest are untouched
    assert set(all_tasks()) == set(TASKS) | set(REAL_TASKS)
    for t in TASKS.values():
        assert not t.full_data and t.seed_correlation == 0


def test_missing_data_says_how_to_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path)
    _clear_caches()
    with pytest.raises(sources.NotFetched, match="fetch.py --sources lalonde"):
        make("lalonde-att-cps", 0)
    _clear_caches()


@pytest.mark.parametrize("task", list(REAL_TASKS))
def test_task_layout(synthetic, task):
    seeds = (0, 1000) if REAL_TASKS[task].full_data else (1000, 1001)
    for seed in seeds:
        td = make(task, seed)
        f = td.frame
        assert td.task == task and td.family == REAL_TASKS[task].family and td.seed == seed
        if td.family == "discovery":
            assert set(td.graph.nodes) == set(f.columns) and td.truth["graph_alt"] is not None
            continue
        assert {"t", "y", *td.covariates} <= set(f.columns)
        assert f[[*td.covariates, "t", "y"]].notna().all().all()
        assert set(np.unique(f["t"])) == set(range(len(td.arms)))
        if td.family in ("cate", "uplift_obs", "nbo"):
            assert len(set(td.train) & set(td.test)) == 0 and len(td.train) + len(td.test) == len(f)


def test_subsamples_are_stratified_and_seed_0_is_the_full_data(synthetic):
    full, sub = make("lalonde-att-psid", 0).frame, make("lalonde-att-psid", 1000).frame
    assert len(full) == 185 + 2490
    assert (sub["t"] == 1).sum() == round(0.8 * 185) and (sub["t"] == 0).sum() == round(0.8 * 2490)
    assert not make("lalonde-att-psid", 1001).frame.equals(sub)
    assert make("lalonde-att-psid", 1000).frame.equals(sub)  # frozen
    assert len(make("sachs-graph", 0).frame) == 853 and len(make("sachs-graph", 1000).frame) == round(0.8 * 853)


def test_lalonde_truths(synthetic):
    att = make("lalonde-att-cps", 0).truth
    exp = data.lalonde_experiment()
    assert {k: att[k] for k in exp} == exp and exp["att_se"] > 0
    zero = make("lalonde-zero-psid", 1000).truth
    assert zero["att"] == 0 and zero["att_se"] == 0
    rows = zero["source_rows"]  # which rows of which file: what the index snapshot publishes
    assert set(rows["file"]) == {"nswre74_control.txt", "psid_controls.txt"} and rows["row"].is_unique is False
    zero = make("lalonde-zero-cps", 0)
    assert (zero.frame["t"] == 1).sum() == 260  # the experiment's controls play the treated group
    assert {"u74", "u75"} <= set(zero.covariates) and "y" in zero.frame and "re78" not in zero.frame


def test_ihdp_seeds_are_realisations(synthetic):
    td = make("ihdp-cate", 1000)
    assert (td.frame["split"] == "test").sum() == 75 and len(td.truth["rows"]) == 747
    assert make("ihdp-ate", 1000).truth["ate"] == pytest.approx(4.0)
    assert rtasks.IHDP_HELD_BACK == tuple(range(1050, 1100))
    make("ihdp-ate", 1099)  # realisation 100
    with pytest.raises(ValueError, match="1000 to 1099"):
        make("ihdp-ate", 1100)


def test_osrct_keeps_about_half_and_the_benchmark_is_the_experiment(synthetic):
    td = make("hillstrom-confounded", 1000)
    two_arm = 21_306 + 21_307
    assert 0.45 * two_arm < len(td.frame) < 0.55 * two_arm
    assert td.truth["ate"] == pytest.approx(3894 / 21307 - 2262 / 21306)
    assert 0 < td.truth["propensity_min"] < td.truth["propensity_max"] < 1
    hidden = make("hillstrom-hidden", 1000)
    assert "history" in td.covariates and "history" not in hidden.covariates
    assert hidden.frame[["t", "y"]].equals(td.frame[["t", "y"]])  # same customers kept


def test_osrct_selection_depends_on_spend(synthetic):
    """The kept treated customers have higher past spend than the kept controls: confounding by design."""
    f = data.hillstrom()
    p = rtasks.osrct_probability(f)
    assert np.corrcoef(np.log1p(f["history"]), p)[0, 1] > 0.5
    td = make("hillstrom-confounded", 1000)
    g = td.frame.groupby("t")["history"].mean()
    assert g[1] > 1.2 * g[0]


def test_sachs_references(synthetic):
    alt, both = data.sachs_groundtruth()
    assert both == [("PIP3", "PKA")]
    assert len(alt.edges) == 19  # 20 listed pairs, one of them both ways
    assert len(data.sachs_consensus().edges) == 17
    assert (data.sachs() > -np.inf).all().all()


# ---------------------------------------------------------------------- scoring
def test_scores_of_the_truth(synthetic):
    td = make("lalonde-att-cps", 0)
    a, se = td.truth["att"], td.truth["att_se"]
    s = score({"estimate": a + se, "ci_low": a, "ci_high": a + 2 * se}, td)
    assert s["error"] == pytest.approx(se) and s["error_in_se"] == pytest.approx(1) and s["covered"] == 1
    z = make("lalonde-zero-cps", 0)
    s = score({"estimate": 100.0, "ci_low": 50.0, "ci_high": 150.0}, z)
    assert s["abs_error"] == 100 and s["covered"] == 0 and math.isnan(s["error_in_se"])

    td = make("ihdp-cate", 1000)
    true = td.truth["rows"]["cate_treated"].to_numpy()[td.test]
    s = score({"cate": true[:, None]}, td)
    assert s["pehe"] == 0 and s["regret"] == 0


def test_nbo_policy_value_is_inverse_probability_weighted(synthetic):
    td = make("hillstrom-nbo", 1000)
    test = td.frame.iloc[td.test]
    n = len(test)
    always_mens = np.column_stack([np.ones(n), np.zeros(n)])  # men's e-mail has the larger estimated effect
    s = score({"cate": always_mens}, td)
    expected = float(np.mean((test["t"] == 1) * test["y"]) * 3)
    assert s["policy_value"] == pytest.approx(expected) and s["share_mens"] == 1 and s["share_none"] == 0
    s = score({"cate": -np.ones((n, 2))}, td)  # no positive effect: nothing for anyone
    assert s["share_none"] == 1
    with pytest.raises(ValueError, match="shape"):
        score({"cate": np.ones((n, 3))}, td)


def test_observed_uplift_scores(synthetic):
    td = make("hillstrom-uplift", 1000)
    test = td.frame.iloc[td.test]
    perfect = (test["y"] * (2 * test["t"] - 1)).to_numpy(float)  # an oracle that peeks at the outcomes
    good, rand = score({"uplift": perfect}, td), score({"uplift": np.zeros(len(test))}, td)
    assert good["qini_observed"] > rand["qini_observed"] and good["uplift_top10"] > good["uplift_top30"]


def test_discovery_scored_against_both_references(synthetic):
    td = make("sachs-graph", 0)
    s = score({"graph": td.graph}, td)
    assert s["shd"] == 0 and s["adjacency_f1"] == 1
    assert 0 < s["adjacency_f1_alt"] < 1 and s["shd_alt"] > 0


# ---------------------------------------------------------------------- leaderboard
def test_paired_interval_is_widened_for_seeds_that_share_data():
    rng = np.random.default_rng(1)
    rows = []
    for seed in range(1000, 1020):
        d = rng.normal(0.1, 0.05)
        rows += [
            {"task": "x", "seed": seed, "method": "a", "status": "ok", "m": 1.0},
            {"task": "x", "seed": seed, "method": "b", "status": "ok", "m": 1.0 + d},
        ]
    rows += [{"task": "x", "seed": 0, "method": "a", "status": "ok", "m": 99.0}]  # the full data: not a draw
    df = pd.DataFrame(rows)
    plain, corr = paired(df, "x", "a", "b", "m", full_data=True), paired(df, "x", "a", "b", "m", 0.8, True)
    assert plain["n"] == corr["n"] == 20 and plain["mean"] == pytest.approx(corr["mean"])
    ratio = (corr["high"] - corr["low"]) / (plain["high"] - plain["low"])
    assert ratio == pytest.approx(math.sqrt((1 / 20 + 4) / (1 / 20)))


def test_paired_median_and_share_show_when_one_seed_drives_the_mean():
    rows = []
    for i, seed in enumerate(range(1000, 1010)):
        d = 1000.0 if i == 0 else -1.0  # b is better in 9 seeds, but one seed explodes
        rows += [
            {"task": "x", "seed": seed, "method": "a", "status": "ok", "m": 5.0},
            {"task": "x", "seed": seed, "method": "b", "status": "ok", "m": 5.0 + d},
        ]
    c = paired(pd.DataFrame(rows), "x", "a", "b", "m")
    assert c["mean"] == pytest.approx(99.1) and c["median"] == -1.0
    assert c["share_negative"] == pytest.approx(0.9) and c["share_positive"] == pytest.approx(0.1)


def test_run_and_leaderboard_on_synthetic_files(synthetic):
    doc = run(
        ["lalonde-zero-psid", "hillstrom-uplift", "sachs-graph"],
        (1000, 1001),
        ("causal-finder",),
        only=(
            "causal-finder/IPW/default",
            "causal-finder/TLearner/default",
            "causal-finder/PC/default",
        ),
        suite_version="r1",
    )
    assert doc["suite_version"] == "r1"
    res = pd.DataFrame(doc["results"])
    assert (res["status"] == "ok").all(), res.get("error")
    seeds = res.groupby("task")["seed"].apply(sorted).to_dict()
    assert seeds["lalonde-zero-psid"] == [0, 1000, 1001] and seeds["hillstrom-uplift"] == [1000, 1001]
    assert doc["tasks"]["sachs-graph"]["seed_correlation"] == 0.8 and doc["tasks"]["sachs-graph"]["full_data"]
    md = to_markdown(doc)
    assert "real-data track r1" in md and "full data: abs_error" in md and "Nadeau and Bengio" in md
    assert "adjacency F1 (2nd reference)" in md
    assert "Not rerun" not in md
    doc["carried_over"] = {"results": "0.3.0+abc.json", "causal-finder": "0.3.0", "tasks": ["sachs-graph"]}
    assert "Not rerun: the results of `sachs-graph` are carried over from the run on causal-finder 0.3.0" in (
        to_markdown(doc)
    )


# ---------------------------------------------------------------------- fetch
def test_fetch_verifies_the_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sources, "_download", lambda url, dest, timeout=120: Path(dest).write_bytes(b"not it"))
    with pytest.raises(ValueError, match="does not match"):
        sources.fetch("sachs", log=lambda m: None)
    assert list((tmp_path / "sachs").iterdir()) == []  # nothing half-written is left


def test_fetch_keeps_a_verified_copy(tmp_path, monkeypatch):
    content = b"verified"
    f = sources.File("a.bin", "https://example.invalid/a.bin", __import__("hashlib").sha256(content).hexdigest(), 8)
    monkeypatch.setitem(sources.SOURCES, "toy", sources.Source("toy", "t", (f,), "l", "c", "h"))
    monkeypatch.setattr(sources, "DATA_DIR", tmp_path)
    calls = []

    def download(url, dest, timeout=120):
        calls.append(url)
        Path(dest).write_bytes(content)

    monkeypatch.setattr(sources, "_download", download)
    sources.fetch("toy", log=lambda m: None)
    sources.fetch("toy", log=lambda m: None)
    assert len(calls) == 1 and sources.is_fetched("toy")


def test_sources_are_complete():
    for s in sources.SOURCES.values():
        assert s.licence and s.citation and s.homepage.startswith("https://")
        for f in s.files:
            assert f.url.startswith("https://") and len(f.sha256) == 64 and f.bytes > 0


# ---------------------------------------------------------------------- the real files (skipped unless fetched)
real_data = pytest.mark.skipif(
    not all(sources.is_fetched(s) for s in ("lalonde", "ihdp", "hillstrom", "sachs")),
    reason="real-data files not fetched (python benchmarks/suite/fetch.py)",
)


@real_data
def test_published_facts_on_the_real_files():
    _clear_caches()
    exp = data.lalonde_experiment()
    assert exp["att"] == pytest.approx(1794.34, abs=0.01)  # Dehejia and Wahba (1999)
    assert exp["att_se"] == pytest.approx(671.0, abs=0.5)  # Imbens and Xu (2025)
    f = data.ihdp(1)
    assert (f["mu1"] - f["mu0"])[f["t"] == 1].mean() == pytest.approx(4.0)  # surface B: ATT set to 4
    assert data.hillstrom().shape == (64_000, 13)
    _, both = data.sachs_groundtruth()
    assert both == [("PIP3", "PKA")]
    assert rtasks.hillstrom_experiment()["ate"] == pytest.approx(0.182757 - 0.106167, abs=1e-6)


@real_data
@pytest.mark.reference
def test_uplift_curves_equal_causalml_on_hillstrom():
    """The observed-outcome Qini and gain curves on real held-out rows equal CausalML's (design 9.2.6)."""
    metrics = pytest.importorskip("causalml.metrics")
    from causal_finder.evaluate.uplift_metrics import uplift_curves

    _clear_caches()
    td = make("hillstrom-uplift", 1000)
    test = td.frame.iloc[td.test]
    s = np.log1p(test["history"].to_numpy()) + np.random.default_rng(0).normal(0, 1e-6, len(test))  # no ties
    df = pd.DataFrame({"y": test["y"].to_numpy(), "w": test["t"].to_numpy(), "m": s})
    ours = uplift_curves(s, test["t"].to_numpy() == 1, test["y"].to_numpy())
    both = (ours["n_t"] > 0) & (ours["n_c"] > 0)
    q = metrics.get_qini(df, outcome_col="y", treatment_col="w")["m"]
    gain = metrics.get_cumgain(df, outcome_col="y", treatment_col="w")["m"]
    np.testing.assert_allclose(ours.loc[both, "qini"], q.loc[ours.index[both]], atol=1e-9)
    np.testing.assert_allclose(ours.loc[both, "gain"], gain.loc[ours.index[both]], atol=1e-9)


def test_synthetic_hillstrom_matches_the_published_means(synthetic):
    """Guards the offline fixture itself: the loader's published-means check passes on it."""
    gz = (synthetic / "hillstrom" / "hillstorm_no_indices.csv.gz").read_bytes()
    raw = pd.read_csv(io.BytesIO(gzip.decompress(gz)))
    assert len(raw) == 64_000
    data.hillstrom()


@real_data
def test_index_snapshot_matches_the_committed_manifest():
    """The row indices and benchmark values of two seeds per task, against manifest-r1.json: a change to a
    task's rows, split or truth fails here and has to become a new track version (r2)."""
    import json

    from cfbench.real import snapshot as rs

    _clear_caches()
    want = json.loads((SUITE / "manifest-r1.json").read_text())
    assert want["track"] == "r1" and set(want["tasks"]) == set(REAL_TASKS)
    got = rs.build((1000, 1001))
    assert got and all(want["sha256"][p] == h for p, h in got.items())


def test_a_checkpointed_run_resumes_without_rerunning(synthetic, tmp_path):
    ck = tmp_path / "results.partial.jsonl"
    fake = {"task": "sachs-graph", "seed": 0, "method": "causal-finder/PC/default", "status": "ok", "shd": -1}
    ck.write_text(__import__("json").dumps({"task": "sachs-graph", "seed": 0, "records": [fake]}) + "\n")
    doc = run(["sachs-graph"], (1000,), ("causal-finder",), only=("causal-finder/PC/default",), checkpoint=ck)
    res = {r["seed"]: r for r in doc["results"]}
    assert res[0]["shd"] == -1  # taken from the checkpoint, not run again
    assert res[1000]["status"] == "ok" and res[1000]["shd"] >= 0
    assert len(ck.read_text().splitlines()) == 2  # the new unit was appended
