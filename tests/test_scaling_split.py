"""
One-method scaling jobs (December 2026): a saved VRP solution replaces the VRP solve, and the search
time limit stops a long LP solve or separation round.

1. Precomputed routing. An Optimizer given the VRP solution another Optimizer solved
   (OptimizerParams.precomputed_routing, capacity mode) has the same routing state, and every method
   returns the same result: the same bounds after every update, payments and matched set.
2. A precomputed solution that does not reproduce the saved costs, or misses a farmer, is rejected.
3. Time limit. With the route oracle slowed to 0.2 s a call, a 1 s search limit stops paper_bnb
   within one oracle call of the limit, during a separation round (before December 2026 the clock was
   read only between rounds, so the overrun was a whole round). An LP solve started with no time left
   raises SearchTimeLimit and leaves the model's TimeLimit as it was.

Same instance as test_optimizer_consistency (v1.3 day 2020-06-28: 35 farmers, 12 intermediaries).
    python3 -m pytest tests/test_scaling_split.py -m slow -q
"""

from __future__ import annotations

import copy
import pickle
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "data" / "graph_0-14960_00_new.pickle"
INSTANCE_PATH = REPO_ROOT / "data" / "case_study_instances_v13" / "2020-06-28.yaml"
METHODS = ["npm_capped", "paper_bnb", "paper_bnb_random", "lagrangian_bnp"]

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (GRAPH_PATH.is_file() and INSTANCE_PATH.is_file()),
                       reason="needs the road graph and data/case_study_instances_v13"),
]


@pytest.fixture(scope="module")
def instance():
    from stable_platform_matchings.domain.instance import Instance
    from stable_platform_matchings.graphs.road_graphs import RoadGraph

    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(INSTANCE_PATH)
    instance.set_graph(graph, tree_terminals="farmers")
    return instance


def make(instance, precomputed=None):
    from stable_platform_matchings.optimization.optimizer import Optimizer
    from stable_platform_matchings.optimization.options import OptimizerParams

    ids = [t.id for t in instance.intermediaries]
    het = {t: 40000.0 * ((i * 7) % 5) - 30000.0 for i, t in enumerate(ids)}
    epsilons = {t: 4.0 * (0.5 + (i % 3) * 0.5) for i, t in enumerate(ids)}
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs=het, backend="gurobi", vrp_mode="capacity", threads=1, verbose=False,
        lp_method=1, precomputed_routing=precomputed))
    return optimizer, epsilons


def options(strategy, **kwargs):
    from stable_platform_matchings.optimization.options import SolverOptions

    return SolverOptions(strategy=strategy, seed=7, hist_set_method="instance_farmers",
                         stabilize_final_solution=False, **kwargs)


@pytest.fixture(scope="module")
def solved(instance):
    optimizer, epsilons = make(instance)
    record = copy.deepcopy([r for r in optimizer.vrp_solver.solve_log if r.get("routes")][-1])
    return optimizer, epsilons, record


def comparable(summary):
    result = summary.platform_solve_result.primary_result
    return (summary.termination, summary.lower_bounds, summary.upper_bounds, summary.oracle_calls,
            summary.forced_lower_bound, summary.forced_upper_bound, summary.efficient_set,
            dict(result.farmer_payments), dict(result.intermediary_profits))


def test_precomputed_routing_reproduces_every_method(instance, solved):
    optimizer, epsilons, record = solved
    loaded, _ = make(instance, precomputed=record)
    assert loaded.routing_cost_by_truck_count == optimizer.routing_cost_by_truck_count
    assert loaded.routing_cost_floor == optimizer.routing_cost_floor
    assert loaded.min_cost_trucks == optimizer.min_cost_trucks
    assert loaded.vrp_solver.solve_log[-1]["precomputed"] is True
    for method in METHODS:
        a = optimizer.solve(options(method), epsilons=epsilons)
        b = loaded.solve(options(method), epsilons=epsilons)
        assert comparable(a) == comparable(b), method


def test_precomputed_routing_rejects_mismatches(instance, solved):
    _, _, record = solved
    wrong_cost = copy.deepcopy(record)
    wrong_cost["routes"][0]["cost"] += 100.0
    with pytest.raises(ValueError, match="route cost"):
        make(instance, precomputed=wrong_cost)
    wrong_objective = copy.deepcopy(record)
    wrong_objective["objective"] += 100.0
    with pytest.raises(ValueError, match="saved objective"):
        make(instance, precomputed=wrong_objective)
    missing = copy.deepcopy(record)
    route = next(r for r in missing["routes"] if len(r["farmers"]) > 1)
    route["farmers"] = route["farmers"][1:]
    route.pop("cost")
    with pytest.raises(ValueError, match="every farmer"):
        make(instance, precomputed=missing)


def test_time_limit_stops_a_separation_round(instance, solved, monkeypatch):
    _, epsilons, record = solved
    optimizer, _ = make(instance, precomputed=record)
    delay, limit = 0.2, 1.0
    original = optimizer.tsp_solver.solve

    def slow(prizes):
        time.sleep(delay)
        return original(prizes)

    monkeypatch.setattr(optimizer.tsp_solver, "solve", slow)
    summary = optimizer.solve(options("paper_bnb", time_limit_seconds=limit), epsilons=epsilons)
    assert summary.termination == "time_limit"
    # one oracle call past the limit, plus slack for the LP and bookkeeping
    assert summary.search_wall_time < limit + delay + 0.5, summary.search_wall_time


def test_lp_with_no_time_left_raises_and_restores_the_limit(instance, solved):
    import gurobipy as gp

    from stable_platform_matchings.optimization.errors import SearchTimeLimit

    _, _, record = solved
    optimizer, _ = make(instance, precomputed=record)
    optimizer.options = options("paper_bnb", time_limit_seconds=1.0)
    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(ub=1.0)
    model.setObjective(x, gp.GRB.MAXIMIZE)
    optimizer.state.interruptible = True
    optimizer.state.search_start = time.perf_counter() - 2.0  # past the limit
    with pytest.raises(SearchTimeLimit):
        optimizer._optimize_lp(model, "test")
    assert model.Params.TimeLimit == float("inf")
    # with time left the solve runs, and the limit is restored afterwards
    optimizer.state.search_start = time.perf_counter()
    optimizer._optimize_lp(model, "test")
    assert model.Status == gp.GRB.OPTIMAL and model.Params.TimeLimit == float("inf")
    # outside an interruptible search the limit is not touched
    optimizer.state.interruptible = False
    optimizer.state.search_start = time.perf_counter() - 2.0
    optimizer._optimize_lp(model, "test")
    assert model.Status == gp.GRB.OPTIMAL
