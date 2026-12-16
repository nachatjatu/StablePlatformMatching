import warnings
from dataclasses import dataclass
from numbers import Real
from typing import ClassVar, Literal, Mapping

import gurobipy as gp

from ..domain.instance import Instance

Backend = Literal["gurobi"]
VRPMode = Literal["exact", "approximate", "capacity"]
SolverStrategy = Literal[
    "paper_bnb", "paper_bnb_random", "paper_bnb_random_v2", "lagrangian_bnp",
    "npm_capped", "npm_uncapped", "enumeration", "efficient"
]
NODE_SELECTIONS = frozenset({"best_bound", "violation"})
SOLVER_STRATEGIES = frozenset({
    "paper_bnb", "paper_bnb_random", "paper_bnb_random_v2", "lagrangian_bnp",
    "npm_capped", "npm_uncapped", "enumeration", "efficient"
})

# deprecated strategy names, kept so that older scripts keep running
DEPRECATED_STRATEGY_ALIASES = {
    "heuristic_accelerated": "paper_bnb",
    "heuristic_vanilla": "paper_bnb_random",
    "exact": "lagrangian_bnp",
    "network_prioritized_capped": "npm_capped",
    "network_prioritized_uncapped": "npm_uncapped",
}


@dataclass(frozen=True, slots=True)
class OptimizerParams:
    het_costs: Mapping[str, float]

    backend: Backend = "gurobi"
    vrp_mode: VRPMode = "approximate"
    verbose: bool = True
    print_width: int = 80
    threads: int = 1
    vrp_time_limit_seconds: int | float = gp.GRB.INFINITY
    # relative MIP optimality gap for the VRP solves (Gurobi's MIPGap); 1e-4 is Gurobi's default
    vrp_mip_gap: float = 1e-4
    # Gurobi Method for the pricing LPs (None = Gurobi's default). With several threads the
    # default may race LP algorithms (concurrent), so degenerate LPs can return different
    # optimal vertices from run to run; a single method (e.g. 1 = dual simplex) is repeatable.
    lp_method: int | None = None
    # capacity VRP mode only: a VRP solution saved by an earlier run, used instead of solving
    # the VRP. {"routes": [{"farmers": [farmer ids], "cost": float, ...}, ...], "objective":
    # float, "best_bound": float} (a record of GurobiVRPSolver.solve_log); the routes are rebuilt
    # from their farmer ids and must reproduce the saved costs (Optimizer raises otherwise)
    precomputed_routing: Mapping | None = None
    # broken-relationships cap: at most this share of farmers may be picked up by a truck other
    # than their status-quo one (kept >= (1 - share) |F|); None = no cap (the paper's model)
    max_broken_share: float | None = None
    # what the cap counts: "tons" (kept tons >= (1 - share) x the day's tons) or "farmers"
    # (kept farmers >= ceil((1 - share) |F|)); ignored without a cap
    broken_weight: str = "tons"

    def __post_init__(self) -> None:
        if self.precomputed_routing is not None:
            if self.vrp_mode != "capacity":
                raise ValueError("precomputed_routing requires vrp_mode='capacity'")
            missing = {"routes", "objective", "best_bound"} - set(self.precomputed_routing)
            if missing:
                raise ValueError(f"precomputed_routing is missing {sorted(missing)}")
        if type(self.verbose) is not bool:
            raise TypeError("verbose must be bool")
        if self.lp_method is not None and (
            type(self.lp_method) is not int or not -1 <= self.lp_method <= 6
        ):
            raise ValueError(
                f"lp_method must be None or a Gurobi Method in [-1, 6], got {self.lp_method!r}"
            )

        if type(self.print_width) is not int:
            raise TypeError("print_width must be int")

        if self.print_width <= 0:
            raise ValueError("print_width must be positive")

        for intermediary_id, cost in self.het_costs.items():
            if not isinstance(cost, Real) or isinstance(cost, bool):
                raise TypeError(f"het_costs[{intermediary_id!r}] must be numeric")

    def validate(self, instance: Instance) -> None:
        # only support Gurobi for now
        if self.backend != "gurobi":
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        # exact, approximate and capacity VRP supported (optimizer._initialize_routing_cost_by_truck_count)
        if self.vrp_mode not in {"exact", "approximate", "capacity"}:
            raise ValueError(f"Unsupported VRP mode: {self.vrp_mode!r}")
        # check that print_width is positive
        if self.print_width <= 0:
            raise ValueError("print_width must be positive.")

        if type(self.threads) is not int :
                    raise TypeError(f"threads must be int, got {type(self.threads).__name__}")
        
        if (
            not isinstance(self.vrp_time_limit_seconds, Real)
            or isinstance(self.vrp_time_limit_seconds, bool)
        ):
            raise TypeError("vrp_time_limit_seconds must be numeric")

        if self.vrp_time_limit_seconds <= 0:
            raise ValueError("vrp_time_limit_seconds must be positive")

        if not isinstance(self.vrp_mip_gap, Real) or isinstance(self.vrp_mip_gap, bool):
            raise TypeError("vrp_mip_gap must be numeric")

        if self.vrp_mip_gap < 0:
            raise ValueError("vrp_mip_gap must be non-negative")

        if self.max_broken_share is not None and (
            not isinstance(self.max_broken_share, Real) or isinstance(self.max_broken_share, bool)
            or not 0 <= self.max_broken_share <= 1
        ):
            raise ValueError("max_broken_share must be None or a number in [0, 1]")
        if self.broken_weight not in ("tons", "farmers"):
            raise ValueError("broken_weight must be 'tons' or 'farmers'")
        if self.max_broken_share is not None and self.vrp_mode != "exact":
            raise ValueError("max_broken_share needs vrp_mode='exact' (the cap is checked on routes)")

        # validate heterogenous costs
        intermediary_ids = {intermediary.id for intermediary in instance.intermediaries}
        het_cost_ids = set(self.het_costs)

        if het_cost_ids != intermediary_ids:
            missing = intermediary_ids - het_cost_ids
            extra = het_cost_ids - intermediary_ids
            raise ValueError(
                "het_costs must contain exactly the intermediary IDs; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

        for intermediary_id, cost in self.het_costs.items():
            if cost + instance.truck_fixed_cost < 0:
                raise ValueError(f"Total intermediary cost is negative for {intermediary_id!r}.")


def validate_epsilons(
    instance: Instance,
    epsilons: Mapping[str, float],
) -> None:
    """
    Validate the ambiguity levels supplied to a single solve.

    Ambiguity levels are per-solve rather than per-Optimizer because nothing cached on
    the Optimizer depends on them, so one Optimizer -- including its cached VRP routing
    costs and its heterogeneous-cost-dependent matching catalogue -- can be reused
    across an ambiguity sweep.

    Args:
        instance (Instance): the platform instance being solved.
        epsilons (Mapping[str, float]): maps intermediary ID to ambiguity level.

    Raises:
        ValueError: the ID set does not match the instance, or a level is negative.
        TypeError: a level is not numeric.
    """
    intermediary_ids = {intermediary.id for intermediary in instance.intermediaries}
    epsilon_ids = set(epsilons)

    if epsilon_ids != intermediary_ids:
        missing = intermediary_ids - epsilon_ids
        extra = epsilon_ids - intermediary_ids
        raise ValueError(
            "epsilons must contain exactly the intermediary IDs; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )

    for intermediary_id, epsilon in epsilons.items():
        if not isinstance(epsilon, Real) or isinstance(epsilon, bool):
            raise TypeError(f"epsilon[{intermediary_id!r}] must be numeric.")
        if epsilon < 0:
            raise ValueError(f"epsilon[{intermediary_id!r}] must be nonnegative.")


@dataclass(frozen=True, slots=True)
class Tolerances:
    """
    Money tolerances of the optimizer, in the instance's currency. Each is a fixed share of
    the instance's fruit value V = p * sum_f q_f (`for_fruit_value`), so they scale with the
    instance and do not depend on its currency unit.

    Attributes:
        cut: a route is cut when its deviation profit exceeds kappa by more than this.
        column: a set is priced into the dual when it violates its constraint by more.
        primary_objective: slack of the welfare re-optimizations below the optimal profit.
        branch_prune: a branch is kept only if its bound beats the incumbent by more.
        random_branch: payment above which an intermediary counts as paid (random
            branching).
        lb_update: an incumbent is replaced only by a profit higher by more than this
            (a few units in the last place of V: a strict improvement, up to rounding).
    """

    REL_TOL: ClassVar[float] = 1e-8
    LB_UPDATE_REL_TOL: ClassVar[float] = 1e-15

    cut: float
    column: float
    primary_objective: float
    branch_prune: float
    random_branch: float
    lb_update: float

    @classmethod
    def for_fruit_value(cls, fruit_value: float) -> "Tolerances":
        tol = cls.REL_TOL * fruit_value
        return cls(
            cut=tol, column=tol, primary_objective=tol, branch_prune=tol,
            random_branch=tol, lb_update=cls.LB_UPDATE_REL_TOL * fruit_value,
        )


@dataclass(frozen=True, slots=True)
class SolverOptions:
    seed: int = 0
    strategy: SolverStrategy = "paper_bnb"
    structured_farmer_payments: bool = False
    dominance_constraints: bool = False
    hist_set_method: str = "instance_farmers"
    pay_unmatched: bool = False
    stabilize_final_solution: bool = True
    # wall-clock limit (seconds) on the search; on reaching it, the search stops and keeps its
    # incumbent and best upper bound (InstanceSummary.termination = "time_limit")
    time_limit_seconds: float = float("inf")
    # node selection in paper_bnb / paper_bnb_random: "best_bound" processes the active node with the
    # highest upper bound (best-first, §4.1: the queue prioritized by optimality gap); "violation",
    # the rule used before December 2026, the node whose branching candidate has the largest
    # violation. Both are exact; only the order of the search differs.
    node_selection: str = "best_bound"
    # intermediaries whose worst-case deviation route mix (the duals of their stability
    # cuts) is recorded on each primary result; empty records nothing
    record_deviation_routes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

        if not isinstance(self.record_deviation_routes, tuple) or not all(
            type(intermediary_id) is str for intermediary_id in self.record_deviation_routes
        ):
            raise TypeError("record_deviation_routes must be a tuple of intermediary IDs")
        
        if type(self.strategy) is not str:
            raise TypeError(f"strategy must be str, got {type(self.strategy).__name__}")

        if self.strategy in DEPRECATED_STRATEGY_ALIASES:
            new_strategy = DEPRECATED_STRATEGY_ALIASES[self.strategy]
            warnings.warn(
                f"strategy {self.strategy!r} is deprecated; use {new_strategy!r}",
                DeprecationWarning,
                stacklevel=3,
            )
            object.__setattr__(self, "strategy", new_strategy)

        if self.strategy not in SOLVER_STRATEGIES:
            raise ValueError(f"Unsupported strategy: {self.strategy}")

        if self.node_selection not in NODE_SELECTIONS:
            raise ValueError(
                f"node_selection must be one of {sorted(NODE_SELECTIONS)}, got {self.node_selection!r}"
            )

        if (
            not isinstance(self.time_limit_seconds, Real)
            or isinstance(self.time_limit_seconds, bool)
            or not self.time_limit_seconds > 0
        ):
            raise ValueError(
                f"time_limit_seconds must be a positive number, got {self.time_limit_seconds!r}"
            )

        for name in (
            "structured_farmer_payments",
            "dominance_constraints",
            "pay_unmatched",
        ):
            value = getattr(self, name)

            if type(value) is not bool:
                raise TypeError(f"{name} must be bool, got {type(value).__name__}")