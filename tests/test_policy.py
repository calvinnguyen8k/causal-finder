"""Policy learning and off-policy evaluation against known truth.

- The assignment solver matches an exact integer programme up to the
  rounding of at most one unit per constraint, and its dual prices
  reproduce its solution as a rule.
- The policy tree search equals brute force over the same split points and
  recovers a known optimal tree.
- In the next-best-offer world the learned policy's regret against the true
  optimum (computed from the exact conditional means) is small, with and
  without a budget and a share limit, and the constraints hold.
- Doubly robust policy values equal AIPW contrasts for constant policies,
  refuse training rows, and (slow) cover the true value at the nominal rate.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import causal_finder as cf
from causal_finder.core.exceptions import LeakageError
from causal_finder.futures import DRPolicyLearner, PolicyTree, evaluate_policies, solve_assignment
from causal_finder.futures.policy import bin_features, rule_arms, search_tree
from causal_finder.simulate.worlds import NBA_OFFERS, nba_expected_outcomes, nba_nbo

COV = ["age", "log_income", "digital", "products_held"]
COST = {"credit_card": 15.0, "personal_loan": 25.0, "savings_plus": 5.0}
CVEC = np.array([0.0, 15.0, 25.0, 5.0])
SHARE = np.array([np.inf, np.inf, 0.1, np.inf])
FREE = cf.Policy("offer", "margin")
CONSTRAINED = cf.Policy("offer", "margin", cost=COST, budget_per_unit=6.0, max_share={"personal_loan": 0.1})


def fresh(n, seed, **kw):
    """New NBA rows with labels that cannot collide with the training rows' labels."""
    data = nba_nbo(n=n, random_state=seed, **kw).data.with_roles(outcome="margin")
    frame = data.frame.set_axis(pd.RangeIndex(10_000_000 * (seed + 1), 10_000_000 * (seed + 1) + n))
    return cf.CausalData(frame, treatment="offer", outcome="margin", covariates=COV, types=data.specs)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ---------------------------------------------------------------------- queries
def test_policy_query_validates():
    with pytest.raises(ValueError, match="needs cost"):
        cf.Policy("t", "y", budget_per_unit=1.0)
    with pytest.raises(ValueError, match="share between"):
        cf.Policy("t", "y", max_share={"a": 1.5})
    with pytest.raises(ValueError, match="non-negative"):
        cf.Policy("t", "y", cost={"a": -1.0})
    with pytest.raises(ValueError, match="control arm is always allowed"):
        cf.Policy("t", "y", control="none", max_share={"none": 0.5})
    assert not cf.Policy("t", "y").constrained
    assert CONSTRAINED.constrained
    hash(CONSTRAINED)


# ---------------------------------------------------------------------- assignment
def _milp(G, c, b, q):
    """Exact integer optimum (scipy.optimize.milp) of the same assignment problem."""
    n, K = G.shape
    A = [np.kron(np.eye(n), np.ones((1, K)))]
    lo, hi = [np.ones(n)], [np.ones(n)]
    if b is not None:
        A.append(np.tile(c / n, n)[None, :])
        lo.append([-np.inf])
        hi.append([b])
    for k in range(K):
        if np.isfinite(q[k]):
            e = np.zeros(K)
            e[k] = 1 / n
            A.append(np.tile(e, n)[None, :])
            lo.append([-np.inf])
            hi.append([q[k]])
    cons = optimize.LinearConstraint(np.vstack(A), np.concatenate(lo), np.concatenate(hi))
    res = optimize.milp(-(G / n).ravel(), constraints=cons, integrality=np.ones(n * K), bounds=(0, 1))
    assert res.status == 0
    return -res.fun


@pytest.mark.parametrize("seed", range(6))
def test_assignment_matches_integer_programme(seed):
    rng = np.random.default_rng(seed)
    n, K = 60, 4
    G = np.column_stack([np.zeros(n), rng.normal(1.0, 2.0, (n, K - 1))])
    c = np.array([0.0, 3.0, 1.0, 2.0])
    q = np.array([np.inf, 0.2, np.inf, 0.3])
    b = 1.2
    sol = solve_assignment(G, c, b, q)
    opt = _milp(G, c, b, q)
    # feasible, never above the integer optimum, and below it by at most the rounded units
    assert c[sol.arms].mean() <= b + 1e-9
    assert np.all(np.bincount(sol.arms, minlength=K) / n <= q + 1e-9)
    assert sol.objective <= opt + 1e-9
    assert sol.objective >= opt - sol.n_fractional * np.abs(G).max() / n - 1e-9
    assert sol.n_fractional <= 3  # one per binding constraint
    # the dual prices reproduce the solution as a rule (except fractional units and ties)
    by_rule = rule_arms(G, c, sol.budget_price, sol.share_prices, None, 0)
    assert np.mean(by_rule != sol.arms) <= (sol.n_fractional + 3) / n


def test_assignment_unconstrained_is_argmax_and_respects_allowed():
    rng = np.random.default_rng(0)
    G = np.column_stack([np.zeros(50), rng.normal(size=(50, 3))])
    assert np.array_equal(solve_assignment(G).arms, np.where(G.max(1) > 0, G.argmax(1), 0))
    sol = solve_assignment(G, allowed=[True, True, False, True])
    assert not np.any(sol.arms == 2)
    with pytest.raises(ValueError, match="control arm must be allowed"):
        solve_assignment(G, allowed=[False, True, True, True])
    with pytest.raises(ValueError, match="costs nothing"):
        solve_assignment(G, cost=[1.0, 1.0, 1.0, 1.0], budget_per_unit=1.0)


def test_assignment_zero_budget_gives_control_to_costly_arms():
    G = np.column_stack([np.zeros(20), np.full(20, 5.0), np.full(20, 1.0)])
    sol = solve_assignment(G, cost=[0.0, 2.0, 0.0], budget_per_unit=0.0)
    assert set(sol.arms) == {2}  # the free positive arm
    assert sol.mean_cost == 0.0
    assert sol.budget_price >= 4.0 / 2.0 - 1e-6  # price makes arm 1 no better than arm 2


# ---------------------------------------------------------------------- truth helpers
def test_nba_expected_outcomes_match_monte_carlo():
    ds = nba_nbo(n=300, random_state=4)
    X = ds.data.frame[COV]
    for hc in (0.0, 1.0):
        d = nba_nbo(n=300, random_state=4, hidden_confounding=hc)
        M = nba_expected_outcomes(X, outcome="converted", hidden_confounding=hc)
        for arm in ("credit_card", "personal_loan"):
            mc = d.truth.cate(cf.CATE("offer", "converted", (arm, "none"), by=COV), n_mc=4000)
            err = (M[arm] - M["none"]).to_numpy() - mc.to_numpy()
            assert np.abs(err).max() < 0.035  # MC sd of a difference of two means of 4000 draws
            assert abs(err.mean()) < 0.004


def test_truth_policy_value_matches_expected_outcomes():
    ds = nba_nbo(n=20_000, random_state=5)

    def rule(f):
        return np.where(f["log_income"] > 3.4, "personal_loan", "credit_card")

    sup = ds.truth.policy_value(rule, "offer", "margin", n_mc=200_000)
    pop = nba_nbo(n=400_000, random_state=6).data.frame[COV]
    M = nba_expected_outcomes(pop)
    arms = rule(pop)
    exact = M.to_numpy()[np.arange(len(pop)), pd.Index(NBA_OFFERS).get_indexer(arms)].mean()
    assert abs(sup - exact) < 0.6  # sd(margin) is about 90, so the MC error is about 0.2
    sample = ds.truth.policy_value(rule, "offer", "margin", scope="sample")
    po = ds.truth.potential_outcomes("offer", "margin", NBA_OFFERS)
    assert sample == pytest.approx(cf.evaluate.policy_value(rule(ds.data.frame), po))


# ---------------------------------------------------------------------- policy tree search
def _brute(rewards, bins, nb, depth, min_leaf, allowed):
    """All trees up to depth 2 over the same split points."""
    n, K = rewards.shape

    def leaf(idx):
        s = np.where(allowed, rewards[idx].sum(0), -np.inf)
        return s.max()

    def best(idx, d):
        v = leaf(idx)
        if d == 0:
            return v
        for j in range(bins.shape[1]):
            for t in range(nb[j]):
                left = idx[bins[idx, j] <= t]
                right = idx[bins[idx, j] > t]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                v = max(v, best(left, d - 1) + best(right, d - 1))
        return v

    return best(np.arange(n), depth)


@pytest.mark.parametrize("depth", [1, 2])
def test_tree_search_equals_brute_force(depth):
    rng = np.random.default_rng(depth)
    X = np.column_stack([rng.normal(size=80), rng.integers(0, 3, 80), rng.uniform(size=80)])
    R = rng.normal(size=(80, 3))
    bins, edges = bin_features(X, 6)
    allowed = np.array([True, True, True])
    val, _ = search_tree(R, bins, [len(e) for e in edges], depth, 5, allowed)
    assert val == pytest.approx(_brute(R, bins, [len(e) for e in edges], depth, 5, allowed))


def test_binning_keeps_every_split_for_few_values():
    X = np.array([[0.0], [1.0], [1.0], [2.0], [5.0]])
    bins, edges = bin_features(X, 8)
    assert edges[0].tolist() == [0.0, 1.0, 2.0]
    assert bins[:, 0].tolist() == [0, 1, 1, 2, 3]
    assert np.all((X[:, 0] <= edges[0][1]) == (bins[:, 0] <= 1))


def _tree_world(n, seed):
    """Three arms; best: arm a if x1 > 0, else arm b if x2 > 0.3, else control."""
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.uniform(-1, 1, (3, n))
    t = rng.choice(["c", "a", "b"], size=n)
    gain_a = np.where(x1 > 0, 1.0, -1.0)
    gain_b = np.where((x1 <= 0) & (x2 > 0.3), 1.5, -1.0)
    y = 0.5 * x3 + np.select([t == "a", t == "b"], [gain_a, gain_b], 0.0) + rng.normal(0, 1, n)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "t": pd.Categorical(t, ["c", "a", "b"]), "y": y})
    return cf.CausalData(frame, treatment="t", outcome="y", covariates=["x1", "x2", "x3"])


def _tree_truth(frame, arms):
    x1, x2 = frame["x1"].to_numpy(), frame["x2"].to_numpy()
    gain = {"c": np.zeros(len(x1)), "a": np.where(x1 > 0, 1.0, -1.0)}
    gain["b"] = np.where((x1 <= 0) & (x2 > 0.3), 1.5, -1.0)
    return float(np.mean([gain[a][i] for i, a in enumerate(arms)]))


def test_policy_tree_recovers_known_tree():
    data = _tree_world(6000, 0)
    res = PolicyTree(depth=2, random_state=0, min_leaf=0.02).fit(data).estimate(cf.Policy("t", "y"))
    tree = res.rule.tree
    root = tree.root
    assert tree.names[root.feature] == "x1" and abs(root.threshold) < 0.08
    test = _tree_world(20_000, 1).frame
    best = 0.5 * 1.0 + 0.5 * 0.35 * 1.5  # optimal value
    assert _tree_truth(test, res.assign(test)) > best - 0.03
    assert "if x1 <=" in res.summary()
    assert res.to_dict()["tree"]["feature"] == "x1"


def test_policy_tree_budget_and_shares():
    data = _tree_world(4000, 2)
    q = cf.Policy("t", "y", cost={"a": 1.0, "b": 1.0}, budget_per_unit=0.25)
    res = PolicyTree(depth=2, random_state=0).fit(data).estimate(q)
    assert res.mean_cost <= 0.25 + 1e-12
    assert res.diagnostics["constraints"].status.value == "pass"
    with pytest.raises(NotImplementedError, match="max_share"):
        PolicyTree(depth=1, random_state=0).fit(data).estimate(cf.Policy("t", "y", max_share={"a": 0.1}))
    with pytest.raises(ValueError, match="depth"):
        PolicyTree(depth=3).fit(data)


# ---------------------------------------------------------------------- learner in the NBA world
@pytest.fixture(scope="module")
def nba():
    train = nba_nbo(n=10_000, random_state=1).data.with_roles(outcome="margin")
    pop = nba_nbo(n=200_000, random_state=99).data.frame[COV]
    M = nba_expected_outcomes(pop)
    G = M.to_numpy() - M[["none"]].to_numpy()
    learner = DRPolicyLearner(random_state=0).fit(train)
    return train, pop, M, G, learner


def _value(M, arms):
    idx = pd.Index(M.columns).get_indexer(np.asarray(arms, dtype=object))
    return M.to_numpy()[np.arange(len(M)), idx].mean(), CVEC[idx].mean(), np.bincount(idx, minlength=4) / len(idx)


def _oracle(G, M, query):
    sub = slice(0, 40_000)
    sol = solve_assignment(G[sub], CVEC, query.budget_per_unit, SHARE if query.max_share else None)
    arms = rule_arms(G, CVEC, sol.budget_price, sol.share_prices, None, 0)
    return _value(M, np.asarray(NBA_OFFERS, dtype=object)[arms])


@pytest.mark.parametrize("query", [FREE, CONSTRAINED], ids=["free", "constrained"])
def test_learned_policy_regret_is_small(nba, query):
    train, pop, M, G, learner = nba
    res = learner.estimate(query)
    v, c, shares = _value(M, res.assign(pop))
    v_opt, c_opt, _ = _oracle(G, M, query)
    if not query.constrained:
        best_single = max(M[a].mean() for a in NBA_OFFERS)
        assert v_opt > best_single + 1.0  # targeting is worth something in this world
        assert v > best_single  # and the learned policy captures some of it
    else:  # a feasible policy without targeting: the card to a random 40% of units (cost 6 per unit)
        assert v > 0.4 * M["credit_card"].mean() + 3.0
    regret = v_opt - v
    # 10,000 training rows; at 20,000 the mean regret is about 5% (free) and 12% (constrained), see docs/policy.md
    assert -0.3 < regret < (0.12 if not query.constrained else 0.25) * v_opt
    if query.constrained:
        assert c <= query.budget_per_unit * 1.03
        assert shares[2] <= 0.1 * 1.05
        assert res.diagnostics["constraints"].status.value in ("pass", "warn")
        assert res.mean_cost <= query.budget_per_unit + 25.0 * 4 / len(train)
    assert res.diagnostics["value"].status.value == "not_run"


def test_exact_assignment_meets_constraints_on_a_list(nba):
    train, pop, M, G, learner = nba
    res = learner.estimate(CONSTRAINED)
    lst = pop.iloc[:3000]
    arms = res.assign(lst, exact=True)
    idx = pd.Index(NBA_OFFERS).get_indexer(arms)
    assert CVEC[idx].mean() <= 6.0 + 1e-9
    assert np.mean(idx == 2) <= 0.1 + 1e-9
    assert set(res.estimate.index) == set(NBA_OFFERS)
    assert res.estimate.sum() == pytest.approx(1.0)


def test_learner_checks_roles_and_arms(nba):
    train, pop, M, G, learner = nba
    with pytest.raises(ValueError, match="fitted for"):
        learner.estimate(cf.Policy("offer", "converted"))
    res = learner.estimate(cf.Policy("offer", "margin", arms=("savings_plus",)))
    assert set(res.assign(pop.iloc[:2000])) <= {"none", "savings_plus"}
    with pytest.raises(TypeError, match="Policy"):
        learner.estimate(cf.ATE("offer", "margin", ("credit_card", "none")))


# ---------------------------------------------------------------------- off-policy evaluation
def test_constant_policies_equal_aipw():
    test = fresh(4000, 3)
    ev = evaluate_policies(test, {"loan": "personal_loan", "none": "none"}, random_state=11)
    aipw = cf.estimation.AIPW(random_state=11).fit(test).estimate(cf.ATE("offer", "margin", ("personal_loan", "none")))
    d = ev.difference("loan", "none")
    assert d["estimate"] == pytest.approx(aipw.estimate, rel=1e-10)
    assert d["se"] == pytest.approx(aipw.uncertainty.se, rel=1e-3)  # ddof 1 vs 0
    assert ev.value("observed") == pytest.approx(test["margin"].mean())
    assert ev.value("none") == pytest.approx(0.0, abs=1e-9)  # the control margin is 0 for everyone
    lo, hi = ev.interval("loan")
    assert lo < ev.value("loan") < hi


def test_evaluation_refuses_training_rows(nba):
    train, pop, M, G, learner = nba
    res = learner.estimate(FREE)
    with pytest.raises(LeakageError):
        evaluate_policies(train, {"learned": res}, random_state=0)
    ev = evaluate_policies(train.subset(np.arange(2000)), {"learned": res}, allow_in_sample=True, random_state=0)
    assert ev.in_sample and ev.diagnostics["in_sample"].status.value == "warn"
    assert "optimistic" in ev.summary()


def test_evaluation_estimates_true_value(nba):
    train, pop, M, G, learner = nba
    res = learner.estimate(CONSTRAINED)
    truth, _, _ = _value(M, res.assign(pop))
    test = fresh(20_000, 21)
    ev = evaluate_policies(test, {"learned": res}, cost=COST, random_state=0)
    lo, hi = ev.interval("learned", 0.99)
    assert lo < truth < hi
    assert ev.estimate.loc["learned", "mean_cost"] <= 6.0 * 1.05
    with pytest.raises(ValueError, match="arms for"):
        evaluate_policies(test, {"bad": ["none"] * 3})


@pytest.mark.slow
def test_policy_value_intervals_cover_truth(nba):
    train, pop, M, G, learner = nba
    pols = {"free": learner.estimate(FREE), "constrained": learner.estimate(CONSTRAINED), "loan": "personal_loan"}
    truth = {k: _value(M, v.assign(pop) if hasattr(v, "assign") else [v] * len(pop))[0] for k, v in pols.items()}
    hits = {k: [] for k in pols}
    diff = []
    for rep in range(100):
        test = fresh(8000, 500 + rep)
        ev = evaluate_policies(test, pols, random_state=rep)
        for k in pols:
            lo, hi = ev.interval(k, 0.9)
            hits[k].append(lo <= truth[k] <= hi)
        d = ev.difference("free", "constrained", 0.9)
        diff.append(d["lo"] <= truth["free"] - truth["constrained"] <= d["hi"])
    for k, h in hits.items():
        assert 0.82 <= np.mean(h) <= 0.97, (k, np.mean(h))
    assert 0.82 <= np.mean(diff) <= 0.97


def test_brute_force_helper_is_exhaustive():
    # sanity check of the test helper itself on a case solvable by hand
    R = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, -1.0], [0.0, -1.0]])
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    bins, edges = bin_features(X, 4)
    assert _brute(R, bins, [len(e) for e in edges], 1, 1, np.array([True, True])) == 2.0
    assert list(itertools.islice(range(3), 2)) == [0, 1]


def test_with_roles_changes_only_roles():
    data = nba_nbo(n=200, random_state=0).data
    m = data.with_roles(outcome="margin")
    assert m.outcome == "margin" and data.outcome == "converted"
    assert m.treatment == "offer" and m.covariates == data.covariates
    pd.testing.assert_frame_equal(m.frame, data.frame)
    with pytest.raises(TypeError, match="unknown roles"):
        data.with_roles(target="margin")
    with pytest.raises(KeyError):
        data.with_roles(outcome="nope")
