"""
Internal consistency of the optimizer on a small case-study instance (v1.3 day 2020-06-28:
35 farmers, 12 intermediaries), with ambiguity levels and fixed costs chosen so the optimum is not the
minimum-cost matching.

1. Primal-dual agreement. For a branch, `solve_dual_for_branch` (columns: intermediary sets)
   and `solve_primal_for_branch(sol_type="exact")` (rows: stability cuts) are alternated, as
   in lagrangian_bnp, until neither adds anything. Both LPs then have the same sets and the
   same routes, and are each other's duals: their objectives must agree. Checked on the root
   and on forced-match / forced-unmatch branches, with and without structured payments,
   dominance constraints and payments to unmatched intermediaries.
2. Strategy agreement. The exact strategies (paper_bnb, paper_bnb_random(_v2), lagrangian_bnp,
   enumeration) find the same optimal profit; the heuristics (efficient, npm_capped,
   npm_uncapped) find feasible matchings, so no more than it.
3. The min-cost oracle considers fleets smaller than the cheapest fleet, and larger ones
   (solved on demand).

Money is compared with an absolute tolerance of 1e-7 of the fruit value V.

Needs the road graph and data/case_study_instances_v13 (skipped otherwise). Slow (about
twenty seconds): run with
    python3 -m pytest tests/test_optimizer_consistency.py -m slow -q
"""

from __future__ import annotations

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

OPTION_VARIANTS = {
    "plain": {},
    "structured": {"structured_farmer_payments": True},
    "dominance": {"dominance_constraints": True},
    "pay_unmatched": {"pay_unmatched": True},
    "structured_dominance": {"structured_farmer_payments": True, "dominance_constraints": True},
}


@pytest.fixture(scope="module")
def setup():
    from stable_platform_matchings.domain.instance import Instance
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    from stable_platform_matchings.optimization.optimizer import Optimizer
    from stable_platform_matchings.optimization.options import OptimizerParams

    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(INSTANCE_PATH)
    instance.set_graph(graph, tree_terminals="farmers")
    ids = [t.id for t in instance.intermediaries]
    het = {t: 40000.0 * ((i * 7) % 5) - 30000.0 for i, t in enumerate(ids)}
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs=het, backend="gurobi", vrp_mode="exact", threads=1, verbose=False))
    epsilons = {t: 4.0 * (0.5 + (i % 3) * 0.5) for i, t in enumerate(ids)}
    fruit_value = instance.fruit_price_per_ton * sum(f.quantity for f in instance.farmers)
    return optimizer, ids, epsilons, MONEY_TOL * fruit_value


def options(strategy: str, **switches):
    from stable_platform_matchings.optimization.options import SolverOptions

    return SolverOptions(strategy=strategy, seed=7, hist_set_method="instance_farmers",
                         stabilize_final_solution=True, **switches)


def primal_dual_fixed_point(optimizer, branch, max_rounds: int = 50) -> tuple[float, float]:
    """Alternate dual (columns) and primal (cuts) solves until neither adds anything."""
    for _ in range(max_rounds):
        dual = optimizer.solve_dual_for_branch(branch)
        primal = optimizer.solve_primal_for_branch(
            branch, sol_type="exact",
            compute_intermediary_welfare=False, compute_farmer_welfare=False,
        )
        if dual.n_added_columns == 0 and primal.primary_n_added_rows == 0:
            return primal.platform_profit, dual.objective_value
    raise AssertionError(f"no primal-dual fixed point within {max_rounds} rounds")


@pytest.mark.parametrize("variant", OPTION_VARIANTS)
def test_primal_and_dual_agree(setup, variant):
    from stable_platform_matchings.optimization.branch import Branch

    optimizer, ids, epsilons, tol = setup
    # a solve sets the options, ambiguity levels and historical sets the branch LPs use
    optimizer.solve(options("paper_bnb", **OPTION_VARIANTS[variant]), epsilons=epsilons)

    branches = [Branch(set(), set())]
    branches += [Branch({t}, set()) for t in ids[:3]]
    branches += [Branch(set(), {t}) for t in ids[:3]]
    gaps = {}
    for branch in branches:
        if not optimizer.initialize_branch(branch):
            continue
        primal, dual = primal_dual_fixed_point(optimizer, branch)
        gaps[(tuple(sorted(branch.forced_match)), tuple(sorted(branch.forced_unmatch)))] = (
            primal, dual
        )
    assert gaps, "every branch was infeasible"
    bad = {b: pd for b, pd in gaps.items() if abs(pd[0] - pd[1]) > tol}
    assert not bad, f"primal != dual: {bad}"


def test_strategies_agree(setup):
    optimizer, _, epsilons, tol = setup
    profit = {}
    for strategy in ["paper_bnb", "paper_bnb_random", "paper_bnb_random_v2", "lagrangian_bnp",
                     "enumeration", "efficient", "npm_capped", "npm_uncapped"]:
        summary = optimizer.solve(options(strategy), epsilons=epsilons)
        assert summary.termination != "time_limit", strategy
        profit[strategy] = summary.platform_solve_result.platform_profit

    optimum = profit["paper_bnb"]
    for strategy in ["paper_bnb_random", "paper_bnb_random_v2", "lagrangian_bnp", "enumeration"]:
        assert profit[strategy] == pytest.approx(optimum, abs=tol), strategy
    for strategy in ["efficient", "npm_capped", "npm_uncapped"]:
        assert profit[strategy] <= optimum + tol, strategy
    # the instance is meant to exercise branching: the optimum beats the min-cost matching
    assert optimum > profit["efficient"] + tol


@pytest.mark.parametrize("strategy", ["paper_bnb", "paper_bnb_random", "paper_bnb_random_v2"])
def test_node_selection_rules_agree(setup, strategy):
    """Best-first (default) and the pre-December-2026 violation rule only reorder the search:
    both prove the same optimum."""
    optimizer, _, epsilons, tol = setup
    profit = {}
    for rule in ["best_bound", "violation"]:
        summary = optimizer.solve(options(strategy, node_selection=rule), epsilons=epsilons)
        assert summary.termination != "time_limit", (strategy, rule)
        profit[rule] = summary.platform_solve_result.platform_profit
    assert profit["best_bound"] == pytest.approx(profit["violation"], abs=tol)


def test_node_selection_is_validated():
    from stable_platform_matchings.optimization.options import SolverOptions

    assert SolverOptions(strategy="paper_bnb").node_selection == "best_bound"
    with pytest.raises(ValueError, match="node_selection"):
        SolverOptions(strategy="paper_bnb", node_selection="depth_first")


def test_fleets_smaller_than_the_cheapest_fleet():
    """With no truck fixed cost the cheapest fleet has more trucks than capacity requires;
    with fixed costs added, a smaller fleet is cheapest, and the min-cost oracle must find it."""
    from stable_platform_matchings.domain.instance import Instance
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    from stable_platform_matchings.optimization.branch import Branch
    from stable_platform_matchings.optimization.optimizer import Optimizer
    from stable_platform_matchings.optimization.options import OptimizerParams

    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(INSTANCE_PATH)
    instance.truck_fixed_cost = 0.0
    instance.set_graph(graph, tree_terminals="farmers")
    het = {t.id: 300000.0 + 50000.0 * i for i, t in enumerate(instance.intermediaries)}
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs=het, backend="gurobi", vrp_mode="exact", threads=1, verbose=False))

    capacity_bound = -(-sum(f.quantity for f in instance.farmers) // instance.truck_capacity_tons)
    # capacity bound < cheapest fleet size on this instance
    assert min(optimizer.routing_cost_by_truck_count) == capacity_bound < optimizer.min_cost_trucks

    branch = Branch(set(), set())
    assert optimizer.initialize_branch(branch)
    solved = set(optimizer.routing_cost_by_truck_count)
    costs = optimizer.complete_routing_costs()
    assert solved < set(costs)  # the lower bound spared the large fleets' VRP solves
    cheapest_het = sorted(het.values())
    best_cost, best_k = min((costs[k] + sum(cheapest_het[:k]), k) for k in costs)
    assert len(branch.min_cost_set) == best_k < optimizer.min_cost_trucks
    assert branch.min_cost == pytest.approx(best_cost, rel=1e-12)


def test_lazy_routing_costs_find_larger_fleets():
    """Routing costs above the cheapest fleet are solved only when a lower bound says they
    could win. With sigma_t near 0 (het_t near -F) an extra truck costs only its travel, so
    a fleet larger than the cheapest one can be cheapest; the oracle must find the
    brute-force optimum."""
    from stable_platform_matchings.domain.instance import Instance
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    from stable_platform_matchings.optimization.branch import Branch
    from stable_platform_matchings.optimization.optimizer import Optimizer
    from stable_platform_matchings.optimization.options import OptimizerParams

    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(INSTANCE_PATH)
    instance.set_graph(graph, tree_terminals="farmers")
    het = {t.id: -instance.truck_fixed_cost + 1000.0 * i
           for i, t in enumerate(instance.intermediaries)}
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs=het, backend="gurobi", vrp_mode="exact", threads=1, verbose=False))
    assert max(optimizer.routing_cost_by_truck_count) == optimizer.min_cost_trucks

    branch = Branch(set(), set())
    assert optimizer.initialize_branch(branch)
    costs = optimizer.complete_routing_costs()
    cheapest_het = sorted(het.values())
    best_cost, best_k = min((costs[k] + sum(cheapest_het[:k]), k) for k in costs)
    assert best_k > optimizer.min_cost_trucks
    assert len(branch.min_cost_set) == best_k
    assert branch.min_cost == pytest.approx(best_cost, rel=1e-12)


def test_worst_case_deviation_includes_the_empty_schedule(setup):
    """Not deviating (the empty schedule, profit -sigma_t) is always feasible (Assumption 1),
    so the worst-case deviation is bounded below by -sigma_t, also for an intermediary with no
    historical farmers and no profitable route; the worst-case distribution, the empty
    schedule included, sums to one."""
    optimizer, ids, epsilons, tol = setup
    summary = optimizer.solve(options("paper_bnb"), epsilons=epsilons)
    payments = summary.platform_solve_result.primary_result.farmer_payments
    instance = optimizer.instance
    no_history = [t for t in ids if not any(f.intermediary_id == t for f in instance.farmers)]
    assert no_history, "the instance should have an intermediary with no historical farmers"
    for t in ids:
        result = optimizer.worst_case_deviation(t, payments, epsilons[t])
        sigma = optimizer.het_costs[t] + instance.truck_fixed_cost
        assert result.profit >= -sigma - tol, t
        assert sum(p for _, _, p in result.routes) == pytest.approx(1.0, abs=1e-6), t
