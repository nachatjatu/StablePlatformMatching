"""The mutable state of one `Optimizer.solve`."""

from dataclasses import dataclass, field

import numpy as np

from ..domain.route import Route
from ..reporting.containers import BranchPrimalResult, InstanceSummary


def _zero_time_usage() -> dict[str, float]:
    return {
        "tsp": 0.0,
        "adding_constraints_start": 0.0,
        "adding_constraints_found": 0.0,
        "solving": 0.0,
        "callback": 0.0,
        "total": 0.0,
    }


@dataclass
class SearchState:
    """
    Everything a solve changes. `Optimizer.solve` creates a fresh SearchState before the
    search starts, so a reused Optimizer gives the same results as a new one; what the
    Optimizer itself holds (instance data, VRP routing costs, the catalogue of intermediary
    sets seeded at construction) is not changed by a solve.

    Pools (grow during the search, shared by all branches):
        intermediary_set_to_cost: catalogue of intermediary sets and their costs; the
            primal LP's columns. Starts from the Optimizer's initial catalogue; the dual's
            column generation and branch initialization add sets.
        route_by_farmer_ids_set: routes with stability cuts (constraint 7), keyed by
            their farmer set; cut separation adds routes.

    Bounds:
        best_lb, best_lb_result, best_lb_set: the incumbent (best feasible matching found:
            its profit, primal result and matched set).
        best_ub: best proven upper bound on platform profit.

    Bookkeeping:
        instance_summary: the result being built (bound histories, termination, ...).
        total_oracle_calls: calls to the min-cost oracle.
        time_usage: time spent in parts of the primal solve (seconds).
        lp_fallbacks: LP solves that needed fallback settings (`Optimizer._optimize_lp`).
        search_start: perf_counter at the start of the search (the time-limit clock).
        search_start_cpu: process_time at the start of the search.
        interruptible: set by the search strategies around node solves that may be
            abandoned; while True, the primal and dual raise SearchTimeLimit once the
            time limit is reached.

    Inputs of this solve:
        root_forced_match, root_forced_unmatch: restrictions of the root branch.
        rng: random generator (seeded by SolverOptions.seed) for random branching.
    """

    intermediary_set_to_cost: dict[frozenset[str], float]
    instance_summary: InstanceSummary | None = None
    root_forced_match: frozenset[str] = frozenset()
    root_forced_unmatch: frozenset[str] = frozenset()
    rng: np.random.Generator | None = None

    route_by_farmer_ids_set: dict[frozenset[str], Route] = field(default_factory=dict)

    best_lb: float = -float("inf")
    best_ub: float = float("inf")
    best_lb_result: BranchPrimalResult | None = None
    best_lb_set: frozenset[str] | None = None

    total_oracle_calls: int = 0
    time_usage: dict[str, float] = field(default_factory=_zero_time_usage)
    lp_fallbacks: list[dict[str, object]] = field(default_factory=list)
    search_start: float = 0.0
    search_start_cpu: float = 0.0
    interruptible: bool = False

    def set_incumbent(
        self, result: BranchPrimalResult, matched_set: frozenset[str]
    ) -> None:
        """Make `result` (the primal result of matching `matched_set`) the incumbent."""
        self.best_lb = result.platform_profit
        self.best_lb_set = matched_set
        self.best_lb_result = result
