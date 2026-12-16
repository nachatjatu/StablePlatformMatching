"""
Broken-relationships cap (OptimizerParams.max_broken_share) on the small case-study instance of
test_optimizer_consistency (v1.3 day 2020-06-28: 35 farmers, 12 intermediaries).

1. The named VRP without the cap (min_kept = 0, prizes 0) costs what the anonymous oracle does:
   min over sets of sum het + C(|y|).
2. phi = 0: the cheapest set matches every collecting truck, and every farmer rides its own truck.
3. Under phi = 0.5 the exact strategies agree, the heuristics are no better, and every solution's
   routes keep at least min_kept (farmers, or tons).
4. Profit is non-increasing as the cap tightens (phi = 1 equals no cap).
Tests 2-4 run for both broken_weight = "farmers" and "tons".

Needs the road graph and data/case_study_instances_v13 (skipped otherwise). Slow: run with
    python3 -m pytest tests/test_broken_cap.py -m slow -q
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "data" / "graph_0-14960_00_new.pickle"
INSTANCE_PATH = REPO_ROOT / "data" / "case_study_instances_v13" / "2020-06-28.yaml"
MONEY_TOL = 1e-7  # share of V

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (GRAPH_PATH.is_file() and INSTANCE_PATH.is_file()),
                       reason="needs the road graph and data/case_study_instances_v13"),
]


@pytest.fixture(scope="module")
def base():
    from stable_platform_matchings.domain.instance import Instance
    from stable_platform_matchings.graphs.road_graphs import RoadGraph

    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(INSTANCE_PATH)
    instance.set_graph(graph, tree_terminals="farmers")
    ids = [t.id for t in instance.intermediaries]
    het = {t: 40000.0 * ((i * 7) % 5) - 30000.0 for i, t in enumerate(ids)}
    epsilons = {t: 4.0 * (0.5 + (i % 3) * 0.5) for i, t in enumerate(ids)}
    fruit_value = instance.fruit_price_per_ton * sum(f.quantity for f in instance.farmers)
    return instance, het, epsilons, MONEY_TOL * fruit_value


_optimizers: dict = {}
WEIGHTS = ("farmers", "tons")
KEPT_TOL = 1e-6


def make(base, phi, weight="farmers"):
    from stable_platform_matchings.optimization.optimizer import Optimizer
    from stable_platform_matchings.optimization.options import OptimizerParams

    key = (phi, None if phi is None else weight)
    if key not in _optimizers:
        instance, het, _, _ = base
        _optimizers[key] = Optimizer(instance=instance, params=OptimizerParams(
            het_costs=het, backend="gurobi", vrp_mode="exact", threads=1, verbose=False,
            max_broken_share=phi, broken_weight=weight))
    return _optimizers[key]


def min_kept(instance, phi, weight) -> float:
    if weight == "farmers":
        return math.ceil((1 - phi) * len(instance.farmers) - 1e-9)
    return (1 - phi) * sum(f.quantity for f in instance.farmers)


def options(strategy: str):
    from stable_platform_matchings.optimization.options import SolverOptions

    return SolverOptions(strategy=strategy, seed=7, hist_set_method="instance_farmers",
                         stabilize_final_solution=True)


def n_kept(instance, routes, weight="farmers") -> float:
    """Most farmers (or tons) kept over the namings of the routes (what the reporting uses)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    home = {f.id: f.intermediary_id for f in instance.farmers}
    w = {f.id: 1.0 if weight == "farmers" else float(f.quantity) for f in instance.farmers}
    trucks = sorted({t.id for t in instance.intermediaries})
    kept = np.array([[sum(w[f.id] for f in r.farmers if home[f.id] == t) for t in trucks]
                     for r in routes], dtype=float)
    rows, cols = linear_sum_assignment(-kept)
    return float(kept[rows, cols].sum())


def test_named_vrp_without_cap_matches_anonymous_oracle(base):
    from stable_platform_matchings.optimization.branch import Branch

    instance, het, _, tol = base
    optimizer = make(base, None)
    optimizer.complete_routing_costs()
    zero = {t: 0.0 for t in optimizer.intermediary_ids}
    _, _, anonymous_cost = optimizer._get_best_intermediary_set(zero, Branch(set(), set()))
    home = {f.id: f.intermediary_id for f in instance.farmers}
    collecting = set(home.values())
    named = {t: het[t] for t in sorted(collecting)}
    pool = sorted(((t, het[t]) for t in optimizer.intermediary_ids if t not in collecting),
                  key=lambda pair: (pair[1], pair[0]))
    result = optimizer.vrp_solver.solve_named(named, pool, set(), home, 0, threads=1)
    assert result["objective"] == pytest.approx(anonymous_cost, abs=1e-4 * anonymous_cost)


@pytest.mark.parametrize("weight", WEIGHTS)
def test_phi_zero_is_the_status_quo(base, weight):
    from stable_platform_matchings.optimization.branch import Branch

    instance, _, _, _ = base
    optimizer = make(base, 0.0, weight)
    zero = {t: 0.0 for t in optimizer.intermediary_ids}
    best_set, _, _ = optimizer._get_best_intermediary_set(zero, Branch(set(), set()))
    collecting = {f.intermediary_id for f in instance.farmers}
    assert collecting <= best_set
    _, routes = optimizer.routes_for_set(best_set)
    assert n_kept(instance, routes) == len(instance.farmers)


@pytest.fixture(scope="module", params=WEIGHTS)
def capped_results(base, request):
    _, _, epsilons, _ = base
    optimizer = make(base, 0.5, request.param)
    return request.param, {s: optimizer.solve(options(s), epsilons=epsilons)
                           for s in ("paper_bnb", "paper_bnb_random", "lagrangian_bnp", "efficient",
                                     "npm_capped", "npm_uncapped")}


def profit(summary) -> float:
    return summary.platform_solve_result.primary_result.platform_profit


def test_capped_strategies_agree(base, capped_results):
    _, _, _, tol = base
    _, capped_results = capped_results
    exact = [profit(capped_results[s]) for s in ("paper_bnb", "paper_bnb_random", "lagrangian_bnp")]
    assert max(exact) - min(exact) <= tol
    for s in ("efficient", "npm_capped", "npm_uncapped"):
        assert profit(capped_results[s]) <= exact[0] + tol


def test_capped_solutions_keep_enough(base, capped_results):
    instance, _, _, _ = base
    weight, capped_results = capped_results
    optimizer = make(base, 0.5, weight)
    target = min_kept(instance, 0.5, weight)
    assert optimizer._min_kept == pytest.approx(target)
    for summary in capped_results.values():
        y = summary.platform_solve_result.primary_result.selected_intermediaries
        if y is None:
            continue
        _, routes = optimizer.routes_for_set(y)
        assert n_kept(instance, routes, weight) >= target - KEPT_TOL


def test_profit_monotone_in_phi(base, capped_results):
    _, _, epsilons, tol = base
    weight, capped_results = capped_results
    profits = {phi: profit(make(base, phi, weight).solve(options("paper_bnb"), epsilons=epsilons))
               for phi in (None, 1.0, 0.25)}
    profits[0.5] = profit(capped_results["paper_bnb"])
    assert profits[1.0] == pytest.approx(profits[None], abs=tol)
    assert profits[0.25] <= profits[0.5] + tol <= profits[None] + 2 * tol
