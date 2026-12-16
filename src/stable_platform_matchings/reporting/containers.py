from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping, TypeAlias

if TYPE_CHECKING:
    from ..domain.route import Route
    from ..optimization.branch import Branch
    from ..optimization.options import OptimizerParams


IntermediarySet: TypeAlias = frozenset[str]
IntermediarySetProbabilities: TypeAlias = dict[IntermediarySet, float]

@dataclass
class BranchSolution:
    status: str
    branch: Branch
    branch_on: str | None = None
    branch_value: float | None = None
    intermediary_profits: dict[str, float] | None = None
    upper_bound: float | None = None

@dataclass
class OptimizationResult:
    """Result of one optimization pass.

    The result may be integral or fractional. A concrete matching can only be
    recovered directly when `selected_intermediaries` is not None.
    """
    intermediary_set_probabilities: IntermediarySetProbabilities

    farmer_payments: dict[str, float]
    intermediary_profits: dict[str, float]

    platform_profit: float
    expected_intermediary_cost: float

    payment_per_quantity: float | None = None
    paved_distance_penalty: float | None = None
    dirt_distance_penalty: float | None = None

    # primary solve only: each intermediary's eta (dual price of its ambiguity budget) and
    # the dual of its stability constraint 8. By the envelope theorem, the platform profit's
    # derivative in epsilon_t is stability_duals[t] * eta[t]
    eta: dict[str, float] | None = None
    stability_duals: dict[str, float] | None = None
    # primary solve, only for SolverOptions.record_deviation_routes: each recorded intermediary's
    # worst-case deviation distribution, from the duals of its stability cuts (normalized to sum
    # to one within each historical set). Each entry: hist_set, weight, farmers, outside_quantity,
    # route_cost (net of the truck fixed cost), and value (route value net of het cost and payments)
    deviation_routes: dict[str, list[dict[str, object]]] | None = None

    INTEGRALITY_TOL: float = field(
        default=1e-9,
        init=False,
        repr=False,
    )

    @property
    def selected_intermediaries(self) -> IntermediarySet | None:
        """Return the selected intermediary set when the result is integral."""
        positive_sets = [
            (intermediary_set, probability)
            for intermediary_set, probability
            in self.intermediary_set_probabilities.items()
            if probability > self.INTEGRALITY_TOL
        ]

        if len(positive_sets) != 1:
            return None

        intermediary_set, probability = positive_sets[0]

        if probability < 1.0 - self.INTEGRALITY_TOL:
            return None

        return intermediary_set

    @property
    def is_integral(self) -> bool:
        return self.selected_intermediaries is not None

    @property
    def farmer_welfare(self) -> float:
        return sum(self.farmer_payments.values())

    @property
    def intermediary_welfare(self) -> float:
        return sum(self.intermediary_profits.values())

    def return_dict(self) -> dict[str, object]:
        return {
            "farmer_payments": self.farmer_payments,
            "intermediary_profits": self.intermediary_profits,
            "intermediary_set_probabilities": [
                {
                    "intermediaries": sorted(intermediary_set),
                    "probability": probability,
                }
                for intermediary_set, probability
                in sorted(
                    self.intermediary_set_probabilities.items(),
                    key=lambda item: sorted(item[0]),
                )
            ],
            "platform_profit": self.platform_profit,
            "selected_intermediaries": (
                sorted(self.selected_intermediaries)
                if self.selected_intermediaries is not None
                else None
            ),
            "is_integral": self.is_integral,
            "expected_intermediary_cost": self.expected_intermediary_cost,
            "farmer_welfare": self.farmer_welfare,
            "intermediary_welfare": self.intermediary_welfare,
            "payment_per_quantity": self.payment_per_quantity,
            "paved_distance_penalty": self.paved_distance_penalty,
            "dirt_distance_penalty": self.dirt_distance_penalty,
            "eta": self.eta,
            "stability_duals": self.stability_duals,
            "deviation_routes": self.deviation_routes,
        }

@dataclass
class BranchPrimalResult:
    """Primary platform optimization and welfare reoptimizations."""

    primary_result: OptimizationResult
    primary_n_added_rows: int

    max_intermediary_welfare_result: (
        OptimizationResult | None
    ) = None

    max_farmer_welfare_result: (
        OptimizationResult | None
    ) = None

    @property
    def platform_profit(self) -> float:
        return self.primary_result.platform_profit

    @property
    def selected_intermediaries(self) -> IntermediarySet | None:
        return self.primary_result.selected_intermediaries

    def return_dict(self) -> dict[str, object]:
        return {
            "primary_result": self.primary_result.return_dict(),
            "primary_n_added_rows": self.primary_n_added_rows,
            "max_intermediary_welfare_result": (
                self.max_intermediary_welfare_result.return_dict()
                if self.max_intermediary_welfare_result is not None
                else None
            ),
            "max_farmer_welfare_result": (
                self.max_farmer_welfare_result.return_dict()
                if self.max_farmer_welfare_result is not None
                else None
            ),
        }

@dataclass(frozen=True)
class BranchDualResult:
    objective_value: float
    n_added_columns: int

@dataclass(frozen=True)
class DeviationResult:
    """Worst-case deviation of one intermediary at fixed farmer payments.

    `profit` is the intermediary's worst-case expected deviation profit, i.e. the
    right-hand side of stability constraint 8, mean(kappa) + eta * epsilon. `eta` is the
    dual price of the ambiguity budget (the value of one more unit of epsilon). `routes`
    is the worst-case distribution over deviation routes, as (historical set index,
    route, probability) triples; probabilities sum to one within each historical set.
    """
    intermediary_id: str
    epsilon: float
    profit: float
    eta: float
    kappa: tuple[float, ...]
    routes: tuple[tuple[int, Route, float], ...]
    n_routes_generated: int

@dataclass
class InstanceSummary:
    """Final platform outcome and optimization-run diagnostics."""

    instance_snapshot: dict[str, object]

    params: OptimizerParams
    strategy: str

    epsilons: Mapping[str, float] = field(default_factory=dict)

    start_time: float = field(default_factory=time.time)
    platform_solve_result: BranchPrimalResult | None = None
    total_time: float | None = None
    total_oracle_calls: int | None = None

    lower_bounds: list = field(default_factory=list)
    upper_bounds: list = field(default_factory=list)
    timestamps: list = field(default_factory=list)
    oracle_calls: list = field(default_factory=list)
    optimality_gaps: list[float] = field(default_factory=list)
    relative_optimality_gaps: list[float] = field(default_factory=list)

    abs_gap: float = field(default_factory=float, init=False)
    rel_gap: float = field(default_factory=float, init=False)

    forced_lower_bound: float | None = None
    forced_upper_bound: float | None = None
    # the root's minimum-cost (efficient) matching, set by paper_bnb: its intermediaries
    # and its transport cost (routing plus fixed costs)
    efficient_set: list[str] | None = None
    efficient_cost: float | None = None
    # wall-clock and process CPU seconds from the start of the search until the efficient
    # matching's payments are optimized: set by `efficient` and, at the root, by the paper_bnb
    # strategies, whose root starts with exactly that solve. The time an `efficient` run of
    # the same instance would take, without running it separately.
    efficient_wall_time: float | None = None
    efficient_cpu_time: float | None = None
    # npm strategies: the step k (number of intermediaries forced in, in priority order) whose
    # candidate is the returned solution; k = 0 is the efficient-matching candidate
    npm_k: int | None = None

    # diagnostics of the VRP solves made during this solve (earlier solves of the same optimizer,
    # e.g. at setup or in previous scenarios, are in Optimizer.vrp_solver.solve_log)
    vrp_solves: list = field(default_factory=list)
    # LP solves that needed a fallback method after the default solve returned no solution
    lp_fallbacks: list = field(default_factory=list)

    # how the search ended: "optimal" (proven),
    # "time_limit" (SolverOptions.time_limit_seconds reached), "complete" (heuristic finished)
    termination: str | None = None
    # wall-clock and process CPU seconds of the search alone (excludes final stabilization)
    search_wall_time: float | None = None
    search_cpu_time: float | None = None
    # seconds spent in parts of the search: "solving" (LPs), "tsp" (deviation DP), "callback", ...
    time_usage: dict = field(default_factory=dict)

    def return_dict(self) -> dict[str, object]:
        return {
            "instance_snapshot": self.instance_snapshot,
            "params": {
                "het_costs": dict(self.params.het_costs),
                "epsilons": dict(self.epsilons),
                "backend": self.params.backend,
                "vrp_mode": self.params.vrp_mode,
                "vrp_time_limit_seconds": (
                    self.params.vrp_time_limit_seconds
                ),
                "vrp_mip_gap": self.params.vrp_mip_gap,
                "threads": self.params.threads,
                "lp_method": self.params.lp_method,
                "max_broken_share": self.params.max_broken_share,
                "broken_weight": (
                    None if self.params.max_broken_share is None else self.params.broken_weight
                ),
            },
            "strategy": self.strategy,
            "platform_solve_result": (
                self.platform_solve_result.return_dict()
                if self.platform_solve_result is not None
                else None
            ),
            "total_time": self.total_time,
            "total_oracle_calls": self.total_oracle_calls,
            "lower_bounds": list(self.lower_bounds),
            "upper_bounds": list(self.upper_bounds),
            "timestamps": list(self.timestamps),
            "oracle_calls": list(self.oracle_calls),
            "optimality_gaps": list(self.optimality_gaps),
            "relative_optimality_gaps": list(
                self.relative_optimality_gaps
            ),
            "abs_gap": self.abs_gap,
            "rel_gap": self.rel_gap,
            "forced_lower_bound": self.forced_lower_bound,
            "forced_upper_bound": self.forced_upper_bound,
            "efficient_set": self.efficient_set,
            "efficient_cost": self.efficient_cost,
            "efficient_wall_time": self.efficient_wall_time,
            "efficient_cpu_time": self.efficient_cpu_time,
            "npm_k": self.npm_k,
            "vrp_solves": [dict(record) for record in self.vrp_solves],
            "lp_fallbacks": [dict(record) for record in self.lp_fallbacks],
            "termination": self.termination,
            "search_wall_time": self.search_wall_time,
            "search_cpu_time": self.search_cpu_time,
            "time_usage": dict(self.time_usage),
        }