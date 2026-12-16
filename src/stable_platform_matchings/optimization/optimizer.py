import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from itertools import combinations
from pprint import pformat

import gurobipy as gp
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..domain.hist_sets import configure_hist_sets, status_quo_quantities
from ..domain.instance import Instance
from ..domain.matching import Matching
from ..domain.route import Route
from ..reporting.containers import (
    BranchDualResult,
    BranchPrimalResult,
    DeviationResult,
    InstanceSummary,
    OptimizationResult,
)
from ..reporting.printer import Printer
from .branch import Branch
from .errors import SearchTimeLimit
from .options import OptimizerParams, SolverOptions, Tolerances, validate_epsilons
from .search_state import SearchState
from .solvers.dynamic_solvers import DynamicTSPSolver
from .solvers.lp_solvers import GurobiVRPSolver
from .solvers.search_strategies import (
    solve_efficient,
    solve_enumeration,
    solve_lagrangian_bnp,
    solve_npm,
    solve_paper_bnb,
)

IntermediaryId = str
FarmerId = str
IntermediarySelection = frozenset[IntermediaryId]
RouteKey = frozenset[FarmerId]


@dataclass
class _PrimalModel:
    """A branch's primal LP and handles to its variables and constraints."""

    model: gp.Model
    sol_type: str
    valid_sets: list[IntermediarySelection]  # set_prob[k] is the probability of valid_sets[k]
    farmer_payment: gp.tupledict
    intermediary_profit: gp.tupledict
    set_prob: gp.tupledict
    eta: gp.tupledict
    kappa: gp.tupledict
    # constraint 8 per intermediary; constraint 7 per route (for record_deviation_routes)
    stability_constrs: dict[IntermediaryId, gp.Constr] = field(default_factory=dict)
    route_cuts: dict[RouteKey, tuple[Route, dict[tuple[str, int], gp.Constr]]] = field(
        default_factory=dict
    )
    platform_profit: gp.LinExpr | None = None
    # structured farmer payments (None unless SolverOptions.structured_farmer_payments)
    fixed_payment: gp.Var | None = None
    payment_per_quantity: gp.Var | None = None
    paved_distance_penalty: gp.Var | None = None
    dirt_distance_penalty: gp.Var | None = None


@dataclass
class _DualModel:
    """A branch's dual LP and the variables its column generation reads."""

    model: gp.Model
    beta: gp.Var
    lamb: gp.tupledict | None  # None when unmatched intermediaries may be paid


class Optimizer:
    """Main optimization engine for the platform model.

    The optimizer maintains a catalogue of intermediary sets, solves primal and dual
    LPs, and handles branching decisions. ``solve`` dispatches to a search strategy:
    the paper's branch-and-bound (``paper_bnb``, ``paper_bnb_random``,
    ``paper_bnb_random_v2``), the
    Lagrangian branch-and-price benchmark (``lagrangian_bnp``), the
    network-prioritized heuristic (``npm_capped``, ``npm_uncapped``), or
    ``enumeration``.
    """

    INT_TOL = 1e-9  # probability above 1 - INT_TOL counts as 1 (money tolerances: self.tol)

    PAVED_THRESHOLD = 105000
    DIRT_THRESHOLD = 46000

    def __init__(
        self,
        instance: Instance,
        params: OptimizerParams,
    ) -> None:
        """
        Set up the optimizer for one instance: validate the parameters, solve the
        exact (or approximate) VRPs that give the routing cost of every truck count, and
        seed the catalogue of intermediary sets with the cheapest one.

        Everything set up here depends on the instance and the fixed costs only, not on
        ambiguity levels or solver options, so one Optimizer can be reused across solves
        (`solve`) and across fixed-cost sweeps (`set_het_costs`).

        Args:
            instance (Instance): the platform instance, with its routing tree set.
            params (OptimizerParams): heterogeneous costs, backend, VRP mode and limits,
                threads, verbosity.

        Raises:
            ValueError: invalid parameters for this instance (`OptimizerParams.validate`).
        """

        params.validate(instance)

        self.params = params
        self.output = Printer(width=params.print_width, enabled=params.verbose)

        self._print_optimizer_params()

        self.instance = instance

        self.n_farmers = len(self.instance.farmers)
        self.n_intermediaries = len(self.instance.intermediaries)
        # every truck route is nonempty, so a fleet can have at most one truck per farmer:
        # matchings with more intermediaries than farmers are infeasible
        self.max_fleet_size = min(self.n_intermediaries, self.n_farmers)

        # money tolerances, relative to the instance's fruit value
        self.fruit_value = sum(
            farmer.quantity * self.instance.fruit_price_per_ton for farmer in self.instance.farmers
        )
        self.tol = Tolerances.for_fruit_value(self.fruit_value)

        self.output.metric("farmers", self.n_farmers)
        self.output.metric("intermediaries", self.n_intermediaries)

        self.farmer_ids = [
            farmer.id for farmer in self.instance.farmers
        ]
        self._farmer_id_set = frozenset(self.farmer_ids)
        self.intermediary_ids = [
            intermediary.id for intermediary in self.instance.intermediaries
        ]

        self.intermediary_id_to_capacity = {
            intermediary.id: intermediary.capacity 
            for intermediary in self.instance.intermediaries
        }

        self.vrp_solver = GurobiVRPSolver(self.instance, verbose=params.verbose)
        self.tsp_solver = DynamicTSPSolver(self.instance)

        self._configure_hist_sets(hist_set_method="original")
        self._compute_status_quo_quantities()

        self.routing_cost_by_truck_count = self._initialize_routing_cost_by_truck_count()

        # broken-relationships cap (OptimizerParams.max_broken_share; None = no cap)
        self._init_broken_cap(params.max_broken_share, params.broken_weight)

        self.het_costs: Mapping[str, float] = params.het_costs

        # the catalogue of intermediary sets every solve starts from (depends on the het
        # costs: rebuilt by set_het_costs)
        self._initial_intermediary_set_to_cost = self._initialize_intermediary_set_to_cost()

        # Ambiguity levels are set per solve. Nothing cached above depends on them, so
        # one Optimizer can be reused across an ambiguity sweep.
        self.epsilons: Mapping[str, float] = {}
        self.dominance_relations: list[tuple[str, str]] = []

        # everything a solve changes; replaced by a fresh SearchState at every solve
        self.state = SearchState(self._initial_intermediary_set_to_cost.copy())

    def solve(
        self,
        options: SolverOptions,
        epsilons: Mapping[str, float],
        forced_match: frozenset[IntermediaryId] | set[IntermediaryId] = frozenset(),
        forced_unmatch: frozenset[IntermediaryId] | set[IntermediaryId] = frozenset(),
    ) -> InstanceSummary:
        """
        Public entrypoint to run optimization with a given strategy.

        Ambiguity levels are supplied per solve rather than at construction, so a
        single Optimizer -- and in particular its cached VRP routing costs -- can be
        reused across an ambiguity sweep. All solver state is reset here, so a reused
        Optimizer yields the same results as a freshly constructed one.

        `forced_match` and `forced_unmatch` restrict the whole search to matchings that
        include / exclude those intermediaries (the root branch's restrictions), e.g. to
        compute the best profit with a given intermediary matched or unmatched. They are
        supported by the branch-and-bound strategies (`paper_bnb`, `paper_bnb_random`,
        `paper_bnb_random_v2`), `efficient` and the npm strategies (which never add a forced-out
        intermediary and start from the forced-in ones). Forced-out intermediaries stay in the
        market: their deviations still constrain the payments.

        Args:
            options (SolverOptions): solver strategy and policy switches.
            epsilons (Mapping[str, float]): maps intermediary ID to ambiguity level.
            forced_match (frozenset[str] | set[str]): intermediaries every matching must include.
            forced_unmatch (frozenset[str] | set[str]): intermediaries every matching must exclude.

        Raises:
            ValueError: unknown solver strategy.
            ValueError: unknown, overlapping or unsupported forced restrictions.
            ValueError: optimization fails to find a feasible solution.

        Returns:
            InstanceSummary: summary containing solve time, various solutions,
                and # of oracle calls
        """

        validate_epsilons(self.instance, epsilons)

        forced_match, forced_unmatch = frozenset(forced_match), frozenset(forced_unmatch)
        unknown = (forced_match | forced_unmatch) - set(self.intermediary_ids)
        if unknown:
            raise ValueError(f"Unknown forced intermediary IDs: {sorted(unknown)}")
        if forced_match & forced_unmatch:
            raise ValueError(
                "Intermediaries both forced matched and unmatched: "
                f"{sorted(forced_match & forced_unmatch)}"
            )
        restrictable = {"paper_bnb", "paper_bnb_random", "paper_bnb_random_v2", "efficient",
                        "npm_capped", "npm_uncapped"}
        if (forced_match or forced_unmatch) and options.strategy not in restrictable:
            raise ValueError(
                f"Forced restrictions are not supported by strategy {options.strategy!r}"
            )

        unknown_recorded = set(options.record_deviation_routes) - set(self.intermediary_ids)
        if unknown_recorded:
            raise ValueError(f"Unknown record_deviation_routes IDs: {sorted(unknown_recorded)}")

        self.options = options
        self.epsilons = epsilons

        self._print_solver_options()

        if self.options.structured_farmer_payments:
            self._verify_farmer_distances()

        self._configure_hist_sets(self.options.hist_set_method)
        self._compute_status_quo_quantities()

        self.dominance_relations = (
            self._calc_dominance() if self.options.dominance_constraints else []
        )

        # fresh search state: the catalogue restarts from the initial sets, no routes,
        # no bounds, zero counters
        self.state = SearchState(
            intermediary_set_to_cost=self._initial_intermediary_set_to_cost.copy(),
            instance_summary=InstanceSummary(
                instance_snapshot=self.instance.to_snapshot(),
                params=self.params,
                strategy=self.options.strategy,
                epsilons=dict(self.epsilons)
            ),
            root_forced_match=forced_match,
            root_forced_unmatch=forced_unmatch,
            rng=np.random.default_rng(options.seed),
        )
        state = self.state
        summary = state.instance_summary
        # VRP solves made during this solve only (the solver's log is shared by every solve of this
        # optimizer, and sets solved earlier are cached); sliced off when the solve ends
        vrp_log_start = len(self.vrp_solver.solve_log)
        summary.lp_fallbacks = state.lp_fallbacks

        self.output.section(f"Strategy: {self.options.strategy}")
        self.output.metric("Farmers", self.n_farmers, precision=0)
        self.output.metric("Intermediaries", self.n_intermediaries, precision=0)

        # search clock: time_limit_reached() and the search_* times measure from here
        state.search_start = time.perf_counter()
        search_start_cpu = state.search_start_cpu = time.process_time()

        # solve using specified search strategy
        if self.options.strategy == "lagrangian_bnp":
            solve_lagrangian_bnp(self)
        elif self.options.strategy == "paper_bnb_random":
            solve_paper_bnb(self, max_violation_branching=False,
                            node_selection=self.options.node_selection)
        elif self.options.strategy == "paper_bnb_random_v2":
            solve_paper_bnb(self, max_violation_branching=True, ignore_degeneracy=True,
                            node_selection=self.options.node_selection)
        elif self.options.strategy == "paper_bnb":
            solve_paper_bnb(self, max_violation_branching=True,
                            node_selection=self.options.node_selection)
        elif self.options.strategy == "npm_capped":
            solve_npm(self, capped=True)
        elif self.options.strategy == "npm_uncapped":
            solve_npm(self, capped=False)
        elif self.options.strategy == "enumeration":
            solve_enumeration(self)
        elif self.options.strategy == "efficient":
            solve_efficient(self)
        else:
            raise ValueError("Unknown search strategy - check if supported!")

        summary.search_wall_time = time.perf_counter() - state.search_start
        summary.search_cpu_time = time.process_time() - search_start_cpu

        summary.time_usage = dict(state.time_usage)

        # raise error if optimization fails to find a solution, unless the time limit cut the
        # search off before any incumbent was found (then the method has no solution)
        no_incumbent = state.best_lb_result is None or state.best_lb_set is None
        if no_incumbent and summary.termination != "time_limit":
            raise RuntimeError(
                "Optimization finished without finding a feasible incumbent."
            )

        if self.options.stabilize_final_solution and not no_incumbent:
            final_set = frozenset(state.best_lb_set)
            final_branch = Branch(
                forced_match=set(final_set),
                forced_unmatch=set(self.intermediary_ids) - set(final_set),
            )
            if not self.initialize_branch(final_branch):
                raise RuntimeError(
                    "The selected global intermediary set became infeasible "
                    "during final stabilization."
                )
            final_result = self.solve_primal_for_branch(
                final_branch,
                sol_type="exact",
                compute_farmer_welfare=True,
                compute_intermediary_welfare=True
            )
            state.set_incumbent(final_result, final_set)

            self.record_summary()

        abs_gap = (
            state.best_ub - state.best_lb 
            if np.isfinite(state.best_lb) and np.isfinite(state.best_ub) 
            else float("inf")
        )
    
        if not np.isfinite(state.best_lb) or not np.isfinite(state.best_ub):
            rel_gap = float("inf")
        else:
            denominator = max(abs(state.best_lb), 1.0)
            rel_gap = max(0.0, abs_gap) / denominator

        summary.platform_solve_result = state.best_lb_result
        summary.total_time = time.time() - summary.start_time
        summary.total_oracle_calls = state.total_oracle_calls
        summary.vrp_solves = [dict(v) for v in self.vrp_solver.solve_log[vrp_log_start:]]

        summary.abs_gap = abs_gap
        summary.rel_gap = rel_gap

        self.output.section("Solver Complete", fill="=")
        self.output.metric("Total time (seconds)", summary.total_time)
        self.output.metric("Oracle calls", state.total_oracle_calls, precision=0)
        self.output.metric("Best lower bound", state.best_lb)
        self.output.metric("Best upper bound", state.best_ub)
        self.output.metric("Absolute gap", abs_gap)
        self.output.metric(
            "Relative gap (%)", 
            f"{100 * rel_gap:.3f}%" if np.isfinite(rel_gap) else "undefined"
        )

        return state.instance_summary

    def set_het_costs(self, het_costs: Mapping[str, float]) -> None:
        """
        Replace the intermediaries' heterogeneous (fixed) costs, keeping the cached VRP
        routing costs.

        Routing costs depend only on the number of trucks, not on who drives them, so
        they stay valid when fixed costs change. This lets one Optimizer, and its
        expensive exact VRP solves, be reused across a sweep over fixed costs. Every
        het-cost-dependent cache is rebuilt here, and `solve` resets the rest.

        Args:
            het_costs (Mapping[str, float]): maps intermediary ID to heterogeneous cost.
        """
        params = replace(self.params, het_costs=dict(het_costs))
        params.validate(self.instance)

        self.params = params
        self.het_costs = params.het_costs

        self._initial_intermediary_set_to_cost = self._initialize_intermediary_set_to_cost()
        self.state.intermediary_set_to_cost = self._initial_intermediary_set_to_cost.copy()

    def initialize_branch(self, branch: Branch) -> bool:
        """
        Initializes a given branch, returning True if successful and False otherwise.

        Args:
            branch (Branch): branch to be initialized.

        Returns:
            bool: indicator of whether initialization was successful. False if branch restrictions
                admit no feasible intermediary set and branch should be pruned.
        """
        branch.print_(self.output)

        # compute min cost set of intermediaries
        zero_prizes = {intermediary_id: 0.0 for intermediary_id in self.intermediary_ids}

        result = self._get_best_intermediary_set(zero_prizes, branch)

        if result is None:
            self.output.status(
                "Branch restrictions admit no feasible intermediary set; pruning branch."
            )
            return False

        min_cost_set, _, min_cost = result

        # assign min cost results to branch, adding to intermediary_set_to_cost if needed
        branch.min_cost_set = min_cost_set
        branch.min_cost = min_cost

        if min_cost_set not in self.state.intermediary_set_to_cost:
            self.state.intermediary_set_to_cost[min_cost_set] = min_cost

        return True

    # ------------------------------------------------------------------ primal LP of a branch

    def solve_primal_for_branch(
        self,
        branch: Branch,
        sol_type: str,
        compute_intermediary_welfare: bool,
        compute_farmer_welfare: bool
    ) -> BranchPrimalResult:
        """
        Solve the primal LP of a branch, with stability cuts generated on the fly.

        The LP chooses a distribution over the catalogued intermediary sets valid for the
        branch, farmer payments and intermediary payments, maximizing platform profit
        subject to stability: each intermediary's payment covers its worst-case expected
        deviation profit. Deviation routes enter as cuts, separated with the route oracle
        until none is violated (`_optimize_with_stabilization`).

        `sol_type` selects the variant:
            - `exact`: the branch's LP;
            - `forced_lower_bound`: the min-cost set of the branch is used with probability 1
              (a feasible matching, so a lower bound);
            - `forced_upper_bound`: as `forced_lower_bound` but unmatched intermediaries may
              be paid (no constraint 4).

        Optimal solutions are generally not unique. With `compute_intermediary_welfare` /
        `compute_farmer_welfare`, the LP is re-optimized at (within tol.primary_objective
        of) the optimal profit to maximize intermediary / farmer welfare.

        Args:
            branch (Branch): branch whose primal LP is solved (initialized).
            sol_type (str): `exact`, `forced_lower_bound` or `forced_upper_bound`.
            compute_intermediary_welfare (bool): also return the max-intermediary-welfare
                optimal solution.
            compute_farmer_welfare (bool): also return the max-farmer-welfare optimal solution.

        Returns:
            BranchPrimalResult: the primary solution (with stability duals and, if requested,
                deviation routes), the number of cuts it added, and the welfare solutions.
        """
        pm = self._build_primal_model(branch, sol_type)

        primary_rows, platform_profit = self._optimize_with_stabilization(
            pm, pm.platform_profit, f"Primary primal solve ({sol_type})"
        )
        primary_result = self._extract_primal_result(pm, platform_profit)
        # duals of the primary solve, read before the welfare re-optimizations change the model
        primary_result.eta = {
            intermediary_id: pm.eta[intermediary_id].X for intermediary_id in self.intermediary_ids
        }
        primary_result.stability_duals = {
            intermediary_id: constr.Pi for intermediary_id, constr in pm.stability_constrs.items()
        }
        if self.options.record_deviation_routes:
            primary_result.deviation_routes = self._deviation_routes_from_duals(
                pm.route_cuts, pm.farmer_payment, pm.kappa
            )

        if not compute_intermediary_welfare and not compute_farmer_welfare:
            return BranchPrimalResult(
                primary_result=primary_result,
                primary_n_added_rows=primary_rows
            )

        # re-optimization of degenerate solutions (since there can be multiple optimal solutions)
        pm.model.addConstr(
            pm.platform_profit >= pm.model.ObjVal - self.tol.primary_objective, "optimality"
        )

        max_intermediary_welfare = max_intermediary_welfare_result = None
        if compute_intermediary_welfare:
            intermediary_welfare = gp.quicksum(
                pm.intermediary_profit[intermediary_id]
                for intermediary_id in self.intermediary_ids
            )
            _, max_intermediary_welfare = self._optimize_with_stabilization(
                pm, intermediary_welfare, "Maximum intermediary-welfare solve"
            )
            max_intermediary_welfare_result = self._extract_primal_result(
                pm, pm.platform_profit.getValue()
            )

        max_farmer_welfare = max_farmer_welfare_result = None
        if compute_farmer_welfare:
            farmer_welfare = gp.quicksum(
                pm.farmer_payment[farmer.id] for farmer in self.instance.farmers
            )
            _, max_farmer_welfare = self._optimize_with_stabilization(
                pm, farmer_welfare, "Maximum farmer-welfare solve"
            )
            max_farmer_welfare_result = self._extract_primal_result(
                pm, pm.platform_profit.getValue()
            )

        self.output.subsection("Primal Solve Result")
        self.output.metric("Platform profit", platform_profit)
        self.output.metric("Max intermediary welfare", max_intermediary_welfare)
        self.output.metric("Max farmer welfare", max_farmer_welfare)

        return BranchPrimalResult(
            primary_result=primary_result,
            primary_n_added_rows=primary_rows,
            max_intermediary_welfare_result=max_intermediary_welfare_result,
            max_farmer_welfare_result=max_farmer_welfare_result
        )

    def _new_lp(self, name: str) -> gp.Model:
        """An empty Gurobi LP with the optimizer's threads and LP method, log off."""
        model = gp.Model(name)
        model.setParam("OutputFlag", 0)
        model.setParam("Threads", self.params.threads)
        if self.params.lp_method is not None:
            model.setParam("Method", self.params.lp_method)
        return model

    def _build_primal_model(self, branch: Branch, sol_type: str) -> "_PrimalModel":
        """
        Build the primal LP of a branch (variables, constraints 1-8, options, objective).

        The creation order of variables and constraints is part of the result: Gurobi's
        path, and so which of several optimal solutions it returns, depends on it.

        Constraints:
            1. the set probabilities sum to one;
            2-3. forced matched / unmatched intermediaries are matched with probability 1 / 0;
            4. (`exact`, `forced_lower_bound`, unless pay_unmatched) an intermediary is paid
               at most K p times its probability of being matched;
            5. (unless pay_unmatched) forced-unmatched intermediaries are not paid;
            6. (`forced_*`) the branch's min-cost set is used with probability 1;
            7. stability cuts for every route generated so far: kappa_{t,k} is at least the
               deviation profit of the route against historical set k; the empty schedule's
               cut is kappa's lower bound -sigma_t;
            8. stability: pi_t >= mean_k kappa_{t,k} + eta_t eps_t.
        Optional: structured farmer payments, dominance between intermediaries.
        """
        # all catalogued intermediary sets consistent with the branch's restrictions
        valid_sets = [
            intermediary_set
            for intermediary_set in self.state.intermediary_set_to_cost
            if self._is_valid_intermediary_set(branch, intermediary_set)
        ]
        n_sets = len(valid_sets)

        model = self._new_lp("Primal")

        farmer_payment = model.addVars(
            self.farmer_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="farmer_payment"
        )
        intermediary_profit = model.addVars(
            self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="intermediary_profit"
        )
        set_prob = model.addVars(
            list(range(n_sets)),
            vtype=gp.GRB.CONTINUOUS,
            lb=0.0,
            ub=1.0,
            name="intermediary_set_probs",
        )
        # eta_t: price of t's ambiguity budget; kappa_{t,k}: t's best deviation profit
        # against historical set k, at least that of the empty schedule (-sigma_t)
        eta = model.addVars(self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="eta")
        kappa_lb = self._kappa_lower_bounds()
        kappa = model.addVars(
            list(kappa_lb), vtype=gp.GRB.CONTINUOUS, lb=kappa_lb, name="kappa"
        )

        # constraint 1: set probabilities sum to one
        model.addConstr(
            gp.quicksum(set_prob[k] for k in range(n_sets)) == 1,
            "set_probs_sum",
        )

        # constraints 2, 3: forced matched / unmatched intermediaries
        matched = {
            intermediary_id: gp.quicksum(
                set_prob[k] for k in range(n_sets) if intermediary_id in valid_sets[k]
            )
            for intermediary_id in self.intermediary_ids
        }
        for intermediary_id in branch.forced_match:
            model.addConstr(
                matched[intermediary_id] == 1,
                f"intermediary_matched_{intermediary_id}",
            )
        for intermediary_id in branch.forced_unmatch:
            model.addConstr(
                matched[intermediary_id] == 0,
                f"intermediary_unmatched_{intermediary_id}",
            )

        # constraint 4: do not pay unmatched intermediaries (K p bounds any payment)
        if sol_type in ["exact", "forced_lower_bound"] and not self.options.pay_unmatched:
            for intermediary in self.instance.intermediaries:
                model.addConstr(
                    intermediary_profit[intermediary.id]
                    <= matched[intermediary.id]
                    * intermediary.capacity
                    * self.instance.fruit_price_per_ton
                )

        # constraint 5: do not pay forced-unmatched intermediaries
        if not self.options.pay_unmatched:
            model.addConstrs(
                intermediary_profit[intermediary_id] <= 0
                for intermediary_id in branch.forced_unmatch
            )

        # constraint 6: use the branch's min-cost set
        if sol_type in ["forced_upper_bound", "forced_lower_bound"]:
            model.addConstr(
                set_prob[valid_sets.index(branch.min_cost_set)] == 1,
                "forced_selection"
            )

        pm = _PrimalModel(
            model=model, sol_type=sol_type, valid_sets=valid_sets,
            farmer_payment=farmer_payment, intermediary_profit=intermediary_profit,
            set_prob=set_prob, eta=eta, kappa=kappa,
        )

        # constraint 7: stability cuts for the routes generated so far
        for route_key, route in self.state.route_by_farmer_ids_set.items():
            pm.route_cuts[route_key] = (
                route, self._add_stability_cuts_for_route(model, eta, kappa, farmer_payment, route)
            )

        # constraint 8: payment covers the worst-case expected deviation profit
        for intermediary in self.instance.intermediaries:
            n_hist_sets = len(self.active_hist_sets[intermediary.id])
            mean_deviation_profit = (
                1
                / n_hist_sets
                * gp.quicksum(
                    kappa[intermediary.id, hist_set_index]
                    for hist_set_index in range(n_hist_sets)
                )
            )
            pm.stability_constrs[intermediary.id] = model.addConstr(
                intermediary_profit[intermediary.id]
                >= mean_deviation_profit + eta[intermediary.id] * self.epsilons[intermediary.id],
                f"stability_{intermediary.id}",
            )

        if self.options.structured_farmer_payments:
            self._add_structured_farmer_payments(pm)
        if self.options.dominance_constraints:
            self._add_dominance_constraints(pm)

        # platform profit: fruit value - farmer payments - intermediary payments - expected cost
        total_fruit_value = sum(
            farmer.quantity * self.instance.fruit_price_per_ton
            for farmer in self.instance.farmers
        )
        total_farmer_payments = gp.quicksum(
            farmer_payment[farmer.id] for farmer in self.instance.farmers
        )
        total_intermediary_profits = gp.quicksum(
            intermediary_profit[intermediary.id]
            for intermediary in self.instance.intermediaries
        )
        pm.platform_profit = (
            total_fruit_value
            - total_farmer_payments
            - total_intermediary_profits
            - self._expected_set_cost(pm)
        )
        return pm

    def _add_structured_farmer_payments(self, pm: "_PrimalModel") -> None:
        """Farmer payments follow one schedule: a fixed payment plus a per-ton payment, minus
        per-ton penalties for farmers beyond the paved / dirt distance thresholds."""
        model = pm.model
        pm.fixed_payment = model.addVar(
            vtype=gp.GRB.CONTINUOUS, lb=-float("inf"), name="fixed_payment"
        )
        pm.payment_per_quantity = model.addVar(
            vtype=gp.GRB.CONTINUOUS, lb=0.0, name="payment_per_quantity"
        )
        pm.paved_distance_penalty = model.addVar(
            vtype=gp.GRB.CONTINUOUS, lb=0.0, name="paved_distance_penalty"
        )
        pm.dirt_distance_penalty = model.addVar(
            vtype=gp.GRB.CONTINUOUS, lb=0.0, name="dirt_distance_penalty"
        )
        for farmer in self.instance.farmers:
            base_payments = pm.fixed_payment + pm.payment_per_quantity * farmer.quantity
            paved_penalty = (
                pm.paved_distance_penalty
                * (farmer.paved_to_mill > self.PAVED_THRESHOLD)
                * farmer.quantity
            )
            dirt_penalty = (
                pm.dirt_distance_penalty
                * (farmer.dirt_to_mill > self.DIRT_THRESHOLD)
                * farmer.quantity
            )
            model.addConstr(
                pm.farmer_payment[farmer.id] == base_payments - paved_penalty - dirt_penalty,
                f"structured_farmer_payment_{farmer.id}",
            )

    def _report_dominance_relations(self) -> None:
        self.output.collection("Applied dominance relations", self.dominance_relations)
        if not self.dominance_relations:
            self.output.warning("Domination is enabled, but no dominance relations were generated.")

    def _add_dominance_constraints(self, pm: "_PrimalModel") -> None:
        """A dominating intermediary is paid at least as much as the one it dominates."""
        self._report_dominance_relations()
        for intermediary_id_1, intermediary_id_2 in self.dominance_relations:
            pm.model.addConstr(
                pm.intermediary_profit[intermediary_id_1]
                >= pm.intermediary_profit[intermediary_id_2],
                f"domination_constraint_{intermediary_id_1}_{intermediary_id_2}",
            )

    def _expected_set_cost(self, pm: "_PrimalModel") -> gp.LinExpr:
        """Expected transportation cost: sum over valid sets of probability x set cost."""
        return gp.quicksum(
            pm.set_prob[k] * self.state.intermediary_set_to_cost[pm.valid_sets[k]]
            for k in range(len(pm.valid_sets))
        )

    def _deviation_prizes(
        self,
        farmer_payments: Mapping[str, float],
        eta_value: float,
        hist_set: frozenset[str],
    ) -> dict[str, float]:
        """
        Prize of each farmer for a deviating intermediary: the fruit's value, minus the
        payment the farmer gets from the platform, minus eta for each ton outside the
        intermediary's historical set (the ambiguity budget it uses).

        The route oracle maximizes total prize minus route cost over capacity-feasible
        routes, so its value is the intermediary's deviation profit before fixed costs.
        """
        price = self.instance.fruit_price_per_ton
        return {
            farmer.id: farmer.quantity * price
            - farmer_payments[farmer.id]
            - eta_value * (farmer.quantity if farmer.id not in hist_set else 0.0)
            for farmer in self.instance.farmers
        }

    def _separate_stability_cuts(self, pm: "_PrimalModel") -> int:
        """
        Add a cut for every route violating some intermediary's stability at the current
        LP solution. For each intermediary t and historical set k, the route oracle finds
        t's most profitable deviations given the current payments and eta_t; a route whose
        profit exceeds kappa_{t,k} by more than tol.cut, and that has no cuts yet, gets
        cuts for every (intermediary, historical set).

        Returns:
            int: number of new routes cut.
        """
        start_callback_time = time.perf_counter()
        eta_val = pm.model.getAttr("X", pm.eta)
        kappa_val = pm.model.getAttr("X", pm.kappa)
        farmer_payments = pm.model.getAttr("X", pm.farmer_payment)

        new_route_by_farmer_ids_set = {}
        new_rows = 0
        for intermediary in self.instance.intermediaries:
            for hist_set_index, hist_set in enumerate(self.active_hist_sets[intermediary.id]):
                # one separation round runs the route oracle for every (intermediary,
                # historical set), which on large instances can take hours: check the clock
                # before each call (an abandoned node is discarded; cuts added so far stay valid)
                if self.state.interruptible and self.time_limit_reached():
                    raise SearchTimeLimit("Stability-cut separation")
                prizes = self._deviation_prizes(
                    farmer_payments, eta_val[intermediary.id], hist_set
                )

                start_tsp_time = time.perf_counter()
                candidate_routes, candidate_objs = self.tsp_solver.solve(prizes)
                if not candidate_routes:
                    self.output.warning(
                        f"TSP returned no feasible routes for {intermediary.id}; "
                        f"hist_set_index={hist_set_index}"
                    )
                self.state.time_usage["tsp"] += time.perf_counter() - start_tsp_time

                for route, obj in zip(candidate_routes, candidate_objs, strict=True):
                    if not route.farmers:
                        continue
                    violation = (
                        obj
                        - kappa_val[intermediary.id, hist_set_index]
                        - self.het_costs[intermediary.id]
                    )
                    farmer_ids_set = frozenset([farmer.id for farmer in route.farmers])
                    # cut if unstable and the farmer set has no cuts yet
                    if (
                        violation > self.tol.cut
                        and farmer_ids_set not in new_route_by_farmer_ids_set
                        and farmer_ids_set not in self.state.route_by_farmer_ids_set
                    ):
                        start_time = time.perf_counter()
                        pm.route_cuts[farmer_ids_set] = (
                            route,
                            self._add_stability_cuts_for_route(
                                pm.model, pm.eta, pm.kappa, pm.farmer_payment, route
                            ),
                        )
                        new_rows += 1
                        self.state.time_usage["adding_constraints_found"] += (
                            time.perf_counter() - start_time
                        )
                        new_route_by_farmer_ids_set[farmer_ids_set] = route

        self.state.route_by_farmer_ids_set.update(new_route_by_farmer_ids_set)
        self.state.time_usage["callback"] += time.perf_counter() - start_callback_time
        return new_rows

    def _optimize_with_stabilization(
        self,
        pm: "_PrimalModel",
        objective: gp.LinExpr,
        context: str,
    ) -> tuple[int, float]:
        """
        Maximize `objective`, adding violated stability cuts and re-solving until none is
        violated. Raises SearchTimeLimit between rounds once an interruptible search runs
        out of time.

        Returns:
            tuple[int, float]: routes cut in total, and the final objective value.
        """
        pm.model.setObjective(objective, gp.GRB.MAXIMIZE)
        rows_added = 0
        while True:
            if self.state.interruptible and self.time_limit_reached():
                raise SearchTimeLimit(context)
            start = time.perf_counter()
            self._optimize_lp(pm.model, context)
            self.state.time_usage["solving"] += time.perf_counter() - start

            new_rows = self._separate_stability_cuts(pm)
            rows_added += new_rows
            if new_rows == 0:
                return rows_added, pm.model.ObjVal

    def _extract_primal_result(
        self, pm: "_PrimalModel", platform_profit: float
    ) -> OptimizationResult:
        """The current LP solution: payments, set probabilities, expected cost."""
        intermediary_profits = {
            intermediary.id: pm.intermediary_profit[intermediary.id].X
            for intermediary in self.instance.intermediaries
        }
        farmer_payments = {
            farmer.id: pm.farmer_payment[farmer.id].X
            for farmer in self.instance.farmers
        }
        raw_set_probabilities = pm.model.getAttr("X", pm.set_prob)
        set_probabilities = {
            pm.valid_sets[k]: raw_set_probabilities[k] for k in range(len(pm.valid_sets))
        }
        result = OptimizationResult(
            intermediary_set_probabilities=set_probabilities,
            farmer_payments=farmer_payments,
            intermediary_profits=intermediary_profits,
            platform_profit=platform_profit,
            expected_intermediary_cost=self._expected_set_cost(pm).getValue(),
        )
        if pm.payment_per_quantity is not None:
            result.payment_per_quantity = pm.payment_per_quantity.X
            result.paved_distance_penalty = pm.paved_distance_penalty.X
            result.dirt_distance_penalty = pm.dirt_distance_penalty.X
        return result

    # -------------------------------------------------------------------- dual LP of a branch

    def solve_dual_for_branch(self, branch: Branch) -> BranchDualResult:
        """
        Solve the dual of the branch's primal LP, generating intermediary sets as columns.

        The dual's constraints are indexed by intermediary sets (the primal's set
        probabilities). Starting from the catalogued sets valid for the branch, the pricing
        problem (`_get_best_intermediary_set` with prizes lambda_t K p) adds the most
        violated set until none is violated by more than tol.column. New sets join the
        catalogue. Without constraint 4 (pay_unmatched) the dual has no pricing step.

        The dual objective bounds the branch's profit from above; the routes (stability
        cuts) are the ones generated by earlier primal solves.

        Args:
            branch (Branch): branch whose dual LP is solved.

        Returns:
            BranchDualResult: the dual objective and the number of sets added.
        """
        dm = self._build_dual_model(branch)
        self._optimize_lp(dm.model, "Initial dual solve")
        self._pricing_slack = 0.0
        n_added_cols = self._dual_column_generation(dm, branch) if dm.lamb is not None else 0
        # with the cap, the last pricing MIP proves no set beats beta by more than
        # _pricing_slack; raising beta by it makes the dual feasible, so the bound stays valid
        return BranchDualResult(objective_value=dm.model.ObjVal + self._pricing_slack,
                                n_added_columns=n_added_cols)

    def _build_dual_model(self, branch: Branch) -> "_DualModel":
        """
        Build the dual LP of a branch. Dual variables (primal constraint they price):
            alpha_{t,k,R} >= 0  stability cut of route R for (t, k)         [7]
            beta (free)         set probabilities sum to one                [1]
            lambda_t >= 0       no payment when unmatched (unless allowed)   [4]
            mu_t >= 0           stability of t                               [8]
            gamma_f (free)      structured payment of f (optional)
            D_{t,u} >= 0        dominance t over u (optional)
            omega_{t,k} >= 0    empty-schedule cut of (t, k): kappa's lower bound [7]
        Dual constraints follow the primal variables: farmer payments (1), intermediary
        payments (2), set probabilities (3), eta (4), kappa (5), structured-payment
        variables (optional).

        The creation order of variables and constraints is part of the result (see
        `_build_primal_model`).
        """
        model = self._new_lp("Dual")
        hist_sets = self.active_hist_sets
        routes = self.state.route_by_farmer_ids_set
        price = self.instance.fruit_price_per_ton

        alpha = model.addVars(
            [
                (intermediary.id, hist_set_index, route_key)
                for intermediary in self.instance.intermediaries
                for hist_set_index in range(len(hist_sets[intermediary.id]))
                for route_key in routes
            ],
            vtype=gp.GRB.CONTINUOUS,
            lb=0.0,
        )
        beta = model.addVar(vtype=gp.GRB.CONTINUOUS, lb=-float("inf"), name="beta")
        lamb = None
        if not self.options.pay_unmatched:
            lamb = model.addVars(
                self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="lamb"
            )
        mu = model.addVars(self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="mu")
        gamma = None
        if self.options.structured_farmer_payments:
            gamma = model.addVars(
                self.farmer_ids, vtype=gp.GRB.CONTINUOUS, lb=-float("inf"), name="gamma"
            )
        D = None
        if self.options.dominance_constraints:
            self._report_dominance_relations()
            D = model.addVars(
                self.dominance_relations, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="D"
            )
        kappa_lb = self._kappa_lower_bounds()
        omega = model.addVars(list(kappa_lb), vtype=gp.GRB.CONTINUOUS, lb=0.0, name="omega")

        # dual constraint 1 (farmer payments): the cuts' weight on each farmer is at most 1.
        # The sum runs over every route, with coefficient 0 where the farmer is not on it.
        for farmer in self.instance.farmers:
            cut_weight = gp.quicksum(
                alpha[intermediary.id, hist_set_index, route_key] * (farmer.id in route_key)
                for intermediary in self.instance.intermediaries
                for hist_set_index in range(len(hist_sets[intermediary.id]))
                for route_key in routes
            )
            if gamma is not None:
                model.addConstr(gamma[farmer.id] - 1 + cut_weight <= 0)
            else:
                model.addConstr(-1 + cut_weight <= 0)

        # dual constraint 2 (intermediary payments)
        if D is not None:
            for intermediary in self.instance.intermediaries:
                n_dominates, n_dominated_by = 0, 0
                for intermediary_id1, intermediary_id2 in self.dominance_relations:
                    if intermediary.id == intermediary_id1:
                        n_dominates += D[intermediary_id1, intermediary_id2]
                    elif intermediary.id == intermediary_id2:
                        n_dominated_by += D[intermediary_id1, intermediary_id2]
                lhs = -1 + mu[intermediary.id] + n_dominates - n_dominated_by
                if lamb is not None:
                    lhs -= lamb[intermediary.id]
                model.addConstr(lhs <= 0, f"domination_constraint_{intermediary.id}")
        else:
            for intermediary in self.instance.intermediaries:
                if lamb is not None:
                    model.addConstr(-1 + mu[intermediary.id] - lamb[intermediary.id] <= 0)
                else:
                    model.addConstr(-1 + mu[intermediary.id] <= 0)

        # dual constraint 3 (set probabilities), one per catalogued set valid for the branch
        if lamb is not None:
            model.addConstrs(
                -self.state.intermediary_set_to_cost[intermediary_set]
                + self._unmatched_pay_prize(lamb, intermediary_set)
                - beta
                <= 0
                for intermediary_set in self.state.intermediary_set_to_cost
                if self._is_valid_intermediary_set(branch, intermediary_set)
            )
        else:
            model.addConstrs(
                -self.state.intermediary_set_to_cost[intermediary_set] - beta <= 0
                for intermediary_set in self.state.intermediary_set_to_cost
                if self._is_valid_intermediary_set(branch, intermediary_set)
            )

        # dual constraint 4 (eta): budget used by the cuts is at most eps_t mu_t
        for intermediary in self.instance.intermediaries:
            model.addConstr(
                -self.epsilons[intermediary.id] * mu[intermediary.id]
                + gp.quicksum(
                    alpha[intermediary.id, hist_set_index, route_key]
                    * sum(
                        farmer.quantity
                        for farmer in routes[route_key].farmers
                        if farmer.id not in hist_sets[intermediary.id][hist_set_index]
                    )
                    for hist_set_index in range(len(hist_sets[intermediary.id]))
                    for route_key in routes
                )
                <= 0
            )

        # dual constraint 5 (kappa): each historical set's cuts, the empty schedule's
        # included, carry weight mu_t / n_sets
        for intermediary in self.instance.intermediaries:
            for hist_set_index in range(len(hist_sets[intermediary.id])):
                model.addConstr(
                    -1 / len(hist_sets[intermediary.id]) * mu[intermediary.id]
                    + gp.quicksum(
                        alpha[intermediary.id, hist_set_index, route_key] for route_key in routes
                    )
                    + omega[intermediary.id, hist_set_index]
                    == 0
                )

        # dual constraints of the structured-payment variables (fixed payment, per-ton
        # payment, paved and dirt penalties)
        if gamma is not None:
            model.addConstr(
                gp.quicksum(gamma[farmer.id] for farmer in self.instance.farmers) == 0,
                "gamma_sum_zero",
            )
            model.addConstr(
                gp.quicksum(
                    -gamma[farmer.id] * farmer.quantity for farmer in self.instance.farmers
                ) <= 0,
                "gamma_quantity_zero",
            )
            model.addConstr(
                gp.quicksum(
                    gamma[farmer.id]
                    * (farmer.paved_to_mill > self.PAVED_THRESHOLD)
                    * farmer.quantity
                    for farmer in self.instance.farmers
                )
                <= 0,
                "gamma_dist_zero_1",
            )
            model.addConstr(
                gp.quicksum(
                    gamma[farmer.id] * (farmer.dirt_to_mill > self.DIRT_THRESHOLD) * farmer.quantity
                    for farmer in self.instance.farmers
                )
                <= 0,
                "gamma_dist_zero_2",
            )

        # objective: fruit value + beta + the cuts' constant terms (routes, empty schedule)
        total_fruit_revenue = sum(price * farmer.quantity for farmer in self.instance.farmers)
        fruit_revenue_by_route = {
            route_key: sum(price * farmer.quantity for farmer in route.farmers)
            for route_key, route in routes.items()
        }
        stability_cut_constant_terms = gp.quicksum(
            alpha[intermediary.id, hist_set_index, route_key]
            * (
                route.cost
                + self.het_costs[intermediary.id]
                - fruit_revenue_by_route[route_key]
            )
            for intermediary in self.instance.intermediaries
            for hist_set_index in range(len(hist_sets[intermediary.id]))
            for route_key, route in routes.items()
        )
        # the empty-schedule cut -kappa <= sigma_t
        empty_schedule_terms = gp.quicksum(
            -kappa_lb[key] * omega[key] for key in kappa_lb
        )
        model.setObjective(
            total_fruit_revenue + beta + stability_cut_constant_terms + empty_schedule_terms,
            gp.GRB.MINIMIZE,
        )
        model.update()
        return _DualModel(model=model, beta=beta, lamb=lamb)

    def _unmatched_pay_prize(self, lamb: gp.tupledict, intermediary_set) -> gp.LinExpr:
        """sum over t in the set of lambda_t K_t p (the set's term in dual constraint 3)."""
        return gp.quicksum(
            lamb[intermediary_id]
            * self.intermediary_id_to_capacity[intermediary_id]
            * self.instance.fruit_price_per_ton
            for intermediary_id in intermediary_set
        )

    def _dual_column_generation(self, dm: "_DualModel", branch: Branch) -> int:
        """
        Price intermediary sets into the dual until none is violated by more than tol.column.
        The pricing problem is the min-cost oracle with prize lambda_t K p per intermediary;
        each new set joins the catalogue (`intermediary_set_to_cost`).

        Returns:
            int: number of sets added.
        """
        n_added_cols = 0
        while True:
            if self.state.interruptible and self.time_limit_reached():
                raise SearchTimeLimit("Dual column-generation solve")
            intermediary_id_to_prize = {
                self.intermediary_ids[i]: (
                    dm.lamb[self.intermediary_ids[i]].X
                    * self.intermediary_id_to_capacity[self.intermediary_ids[i]]
                    * self.instance.fruit_price_per_ton
                )
                for i in range(self.n_intermediaries)
            }
            result = self._get_best_intermediary_set(intermediary_id_to_prize, branch)
            if result is None:
                raise RuntimeError(
                    "Branch became infeasible during dual column generation "
                    "after passing branch initialization."
                )
            best_intermediary_set, best_obj, best_cost = result
            best_intermediary_set = frozenset(best_intermediary_set)

            if best_obj <= dm.beta.X + self.tol.column:
                # if capping broken relationships, add some slack since MIP is inexact
                if self.max_broken_share is not None:
                    self._pricing_slack = max(0.0, self._last_oracle_obj_bound - dm.beta.X)
                return n_added_cols

            if best_intermediary_set in self.state.intermediary_set_to_cost:
                raise RuntimeError(f"Intermediary set {best_intermediary_set} already exists")
            if not self._is_valid_intermediary_set(branch, best_intermediary_set):
                raise RuntimeError(
                    f"Intermediary set {best_intermediary_set}"
                    f"is not valid for branch {branch}"
                )
            self.state.intermediary_set_to_cost[best_intermediary_set] = best_cost
            dm.model.addConstr(
                self._unmatched_pay_prize(dm.lamb, best_intermediary_set)
                - dm.beta
                - best_cost
                <= 0,
                f"intermediary_set_constraint_{n_added_cols}",
            )
            n_added_cols += 1
            self._optimize_lp(dm.model, "Dual column-generation solve")

    def exceeds_global_lb(self, value: float, tolerance: float) -> bool:
        return value > self.state.best_lb + tolerance

    def worst_case_deviation(
        self,
        intermediary_id: str,
        farmer_payments: Mapping[str, float],
        epsilon: float,
        hist_set_method: str = "instance_farmers",
        max_rounds: int = 200,
    ) -> DeviationResult:
        """
        Worst-case expected deviation profit of one intermediary at fixed farmer payments.

        Evaluates the right-hand side of stability constraint 8 for `intermediary_id` with
        the farmer payments held fixed: minimize mean(kappa) + eta * epsilon subject to the
        same stability cuts, route oracle, and separation rule the platform solve uses
        (`_add_stability_cuts_for_route`, `tsp_solver`, `_deviation_prizes` and the `tol.cut`
        rule of `_separate_stability_cuts`). By LP duality this is the intermediary's worst-case
        expected deviation profit (1) under the Wasserstein ambiguity set, `eta` is the dual
        price of the ambiguity budget, and the duals of the binding cuts give the
        worst-case distribution over deviation routes.

        Does not change the optimizer's state: the active historical sets are restored
        afterwards, so this can be called before or after `solve()`.

        Args:
            intermediary_id (str): the deviating intermediary.
            farmer_payments (Mapping[str, float]): payment to every farmer, e.g. from a saved
                solution's `farmer_payments`.
            epsilon (float): the intermediary's ambiguity level.
            hist_set_method (str, optional): historical-set construction, as in
                `SolverOptions.hist_set_method`. Defaults to "instance_farmers".
            max_rounds (int, optional): cap on separation rounds. Defaults to 200.

        Raises:
            ValueError: unknown intermediary, missing farmer payments, or negative epsilon.
            RuntimeError: separation did not converge within `max_rounds`.

        Returns:
            DeviationResult: deviation profit, eta, kappa, and the worst-case routes.
        """
        if intermediary_id not in self.intermediary_ids:
            raise ValueError(f"Unknown intermediary {intermediary_id!r}.")
        missing = set(self.farmer_ids) - set(farmer_payments)
        if missing:
            raise ValueError(f"Missing payments for farmers: {sorted(missing)}")
        if epsilon < 0:
            raise ValueError(f"epsilon must be nonnegative, got {epsilon}.")

        previous_hist_sets = getattr(self, "active_hist_sets", None)
        self._configure_hist_sets(hist_set_method)
        try:
            hist_sets = self.active_hist_sets[intermediary_id]
            n_sets = len(hist_sets)

            with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
                model.setParam("Threads", self.params.threads)
                if self.params.lp_method is not None:
                    model.setParam("Method", self.params.lp_method)
                fixed = [farmer_payments[farmer_id] for farmer_id in self.farmer_ids]
                # fix farmer payments
                farmer_payment_vars = model.addVars(self.farmer_ids, lb=fixed, ub=fixed)
                eta = model.addVars(self.intermediary_ids, lb=0.0)
                # lower bound: the empty schedule's cut (see _no_deviation_profit)
                kappa_lb = self._kappa_lower_bounds()
                kappa = model.addVars(list(kappa_lb), lb=kappa_lb)
                model.setObjective(
                    gp.quicksum(kappa[intermediary_id, k] for k in range(n_sets)) / n_sets
                    + eta[intermediary_id] * epsilon,
                    gp.GRB.MINIMIZE,
                )

                # this intermediary's cut for each (route, historical set)
                own_cuts: dict[frozenset[str], tuple[Route, list[gp.Constr]]] = {}

                def add_route(route: Route) -> bool:
                    farmer_ids_set = frozenset(farmer.id for farmer in route.farmers)
                    if not farmer_ids_set or farmer_ids_set in own_cuts:
                        return False
                    model.update()
                    n_before = model.NumConstrs
                    self._add_stability_cuts_for_route(
                        model, eta, kappa, farmer_payment_vars, route
                    )
                    model.update()
                    new_cuts = model.getConstrs()[n_before:]
                    # one cut per (intermediary, historical set), in instance order
                    offset = 0
                    for intermediary in self.instance.intermediaries:
                        n = len(self.active_hist_sets[intermediary.id])
                        if intermediary.id == intermediary_id:
                            own_cuts[farmer_ids_set] = (route, new_cuts[offset:offset + n])
                        offset += n
                    return True

                def separate(
                    eta_value: float, hist_set: frozenset[str]
                ) -> list[tuple[Route, float]]:
                    prizes = self._deviation_prizes(farmer_payments, eta_value, hist_set)
                    routes, objs = self.tsp_solver.solve(prizes)
                    return list(zip(routes, objs, strict=True))

                # seed: each status-quo route (uses no budget) and the oracle's routes at eta = 0
                for hist_set in hist_sets:
                    if hist_set:
                        add_route(self.instance.calculate_tree_path(sorted(hist_set)))
                    for route, _ in separate(0.0, hist_set):
                        add_route(route)

                for _ in range(max_rounds):
                    self._optimize_lp(model, "Worst-case deviation solve")
                    eta_value = eta[intermediary_id].X
                    added = 0
                    for k, hist_set in enumerate(hist_sets):
                        kappa_value = kappa[intermediary_id, k].X
                        for route, obj in separate(eta_value, hist_set):
                            violation = obj - kappa_value - self.het_costs[intermediary_id]
                            if violation > self.tol.cut and add_route(route):
                                added += 1
                    if not added:
                        break
                else:
                    raise RuntimeError(
                        f"Worst-case deviation for {intermediary_id} did not converge "
                        f"within {max_rounds} separation rounds."
                    )

                # duals of the cuts give the worst-case distribution, which carries
                # weight 1/n_sets per historical set in the objective; kappa's reduced cost
                # (the dual of its lower bound) is the empty schedule's probability
                routes = []
                for route, cuts in own_cuts.values():
                    for k, cut in enumerate(cuts):
                        probability = -cut.Pi * n_sets
                        if probability > 1e-9:
                            routes.append((k, route, probability))
                empty_route = Route([], self.instance)
                for k in range(n_sets):
                    probability = kappa[intermediary_id, k].RC * n_sets
                    if probability > 1e-9:
                        routes.append((k, empty_route, probability))

                return DeviationResult(
                    intermediary_id=intermediary_id,
                    epsilon=epsilon,
                    profit=model.ObjVal,
                    eta=eta[intermediary_id].X,
                    kappa=tuple(kappa[intermediary_id, k].X for k in range(n_sets)),
                    routes=tuple(sorted(routes, key=lambda r: (r[0], -r[2]))),
                    n_routes_generated=len(own_cuts),
                )
        finally:
            if previous_hist_sets is None:
                del self.active_hist_sets
            else:
                self.active_hist_sets = previous_hist_sets

    def time_limit_reached(self) -> bool:
        """True once the current search has run for SolverOptions.time_limit_seconds."""
        return time.perf_counter() - self.state.search_start >= self.options.time_limit_seconds

    def record_summary(self) -> None:
        """Append the current bounds, gaps, time and oracle calls to the summary's histories."""
        state = self.state
        summary = state.instance_summary
        elapsed = time.time() - summary.start_time

        if np.isfinite(state.best_lb) and np.isfinite(state.best_ub):
            absolute_gap = max(0.0, state.best_ub - state.best_lb)
            relative_gap_value = absolute_gap / max(abs(state.best_lb), 1.0)
        else:
            absolute_gap = float("inf")
            relative_gap_value = float("inf")

        summary.timestamps.append(elapsed)
        summary.lower_bounds.append(state.best_lb)
        summary.upper_bounds.append(state.best_ub)
        summary.optimality_gaps.append(absolute_gap)
        summary.relative_optimality_gaps.append(
            relative_gap_value
        )
        summary.oracle_calls.append(
            state.total_oracle_calls
        )

    def _deviation_routes_from_duals(
        self,
        route_cuts: dict[frozenset[str], tuple[Route, dict[tuple[str, int], gp.Constr]]],
        farmer_payment_vars: gp.tupledict,
        kappa: gp.tupledict,
    ) -> dict[str, list[dict[str, object]]]:
        """
        Worst-case deviation distribution of each `record_deviation_routes` intermediary.

        At the optimum of the primal, the duals of an intermediary's stability cuts are
        proportional to its worst-case distribution over deviation routes (the same
        distribution `worst_case_deviation` returns at the solution's payments). They are
        normalized to sum to one within each historical set; the empty schedule (no
        deviation) appears with farmers [] and weight from kappa's reduced cost (the dual of
        its lower bound). An intermediary whose cuts all have zero dual (its stability
        constraint does not bind) gets an empty list.
        """
        payments = {farmer_id: farmer_payment_vars[farmer_id].X for farmer_id in self.farmer_ids}
        records: dict[str, list[dict[str, object]]] = {}
        for intermediary_id in self.options.record_deviation_routes:
            entries = []
            for hist_set_idx, hist_set in enumerate(self.active_hist_sets[intermediary_id]):
                duals = [
                    (route, abs(cuts[intermediary_id, hist_set_idx].Pi))
                    for route, cuts in route_cuts.values()
                ]
                duals.append(
                    (Route([], self.instance), abs(kappa[intermediary_id, hist_set_idx].RC))
                )
                total = sum(dual for _, dual in duals)
                if total <= 1e-12:
                    continue
                for route, dual in duals:
                    weight = dual / total
                    if weight <= 1e-9:
                        continue
                    entries.append({
                        "hist_set": hist_set_idx,
                        "weight": weight,
                        "farmers": sorted(farmer.id for farmer in route.farmers),
                        "outside_quantity": sum(
                            farmer.quantity for farmer in route.farmers if farmer.id not in hist_set
                        ),
                        "route_cost": (
                            route.cost - self.instance.truck_fixed_cost if route.farmers else 0.0
                        ),
                        "value": (
                            route.value - self.het_costs[intermediary_id]
                            - sum(payments[farmer.id] for farmer in route.farmers)
                            if route.farmers
                            else self._no_deviation_profit(intermediary_id)
                        ),
                    })
            records[intermediary_id] = sorted(entries, key=lambda e: (e["hist_set"], -e["weight"]))
        return records

    def _no_deviation_profit(self, intermediary_id: str) -> float:
        """-c_t(0) = -sigma_t: the profit of the empty schedule, t's deviation of not
        collecting at all. The independence system I_t contains it (Assumption 1), so
        constraint (8b) gives kappa_{t,k} >= -sigma_t (sigma_t = het_t + F)."""
        return -(self.het_costs[intermediary_id] + self.instance.truck_fixed_cost)

    def _kappa_lower_bounds(self) -> dict[tuple[str, int], float]:
        """The empty-schedule cut of every (intermediary, historical set), as kappa's
        lower bounds (see `_no_deviation_profit`)."""
        return {
            (intermediary.id, hist_set_index): self._no_deviation_profit(intermediary.id)
            for intermediary in self.instance.intermediaries
            for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
        }

    def _add_stability_cuts_for_route(
        self,
        model: gp.Model,
        eta: gp.tupledict,
        kappa: gp.tupledict,
        farmer_payment_vars: gp.tupledict,
        route: Route
    ) -> dict[tuple[str, int], gp.Constr]:
        """Add stability cuts to the primal model for a given route.

        Each intermediary's constraints are augmented to prevent profitable
        deviations along `route` given the current dual variables.

        Args:
            model: Gurobi model to add cuts to.
            eta: tupledict of per-intermediary stability variables, keyed by intermediary id.
            kappa: tupledict of per-(intermediary, hist_set_index) variables.
            farmer_payment_vars: tupledict of per-farmer payment variables, keyed by farmer id.
            route: route whose stability cut is being added.

        Returns:
            dict[tuple[str, int], gp.Constr]: the cut added for each (intermediary, hist_set_index).
        """
        cuts = {}
        # the route's payment terms are the same for every intermediary: build them once
        # (same terms, same order as building them per cut)
        route_payment_vars = [
            farmer_payment_vars[farmer.id]
            for farmer in route.farmers
            if farmer.id in self._farmer_id_set
        ]
        for intermediary in self.instance.intermediaries:
            # add stability cuts for each historical set to prevent deviations
            for hist_set_idx, hist_set in enumerate(self.active_hist_sets[intermediary.id]):
                total_quantity_outside_hist_set = sum(
                    farmer.quantity for farmer in route.farmers if farmer.id not in hist_set
                )
                route_farmer_payments = gp.quicksum(route_payment_vars)
                # see model for stability cut definition
                cut_lhs = (
                    route.value
                    - self.het_costs[intermediary.id]
                    - route_farmer_payments
                    - eta[intermediary.id] * total_quantity_outside_hist_set
                    - kappa[intermediary.id, hist_set_idx]
                )
                cuts[intermediary.id, hist_set_idx] = model.addConstr(cut_lhs <= 0)
        return cuts

    def intermediary_set_cost(self, intermediary_set: frozenset[str]) -> float | None:
        """Compute the transportation cost of matching exactly a given set.

        Uses the same cost model as the matching oracle: the routing cost for
        |intermediary_set| trucks plus the fixed costs of the selected
        intermediaries. Does not count as an oracle call.

        Args:
            intermediary_set (frozenset[str]): the intermediaries to match.

        Returns:
            float | None: the set's cost, or None if no routing cost exists for
                that many trucks (i.e. the oracle would reject the set).
        """
        if self.max_broken_share is not None:
            routing_cost = self._capped_routing_cost(frozenset(intermediary_set))
        else:
            routing_cost = self._routing_cost(len(intermediary_set))
        if routing_cost is None:
            return None

        return routing_cost + sum(
            self.het_costs[intermediary_id] for intermediary_id in intermediary_set
        )

    def _get_best_intermediary_set(
        self,
        intermediary_id_to_prize: dict[str, float],
        branch: Branch
    ) -> tuple[frozenset[str], float, float] | None:
        """Compute the best intermediary set given prize values and branch.

        Solves a simplified selection problem over ``prizes`` taking into
        account forced matches/unmatches.  Also increments the oracle counter
        if appropriate.

        Args:
            intermediary_id_to_prize (dict[str, float]): dict mapping intermediary IDs
                to their prize values. `intermediary_id_to_prize[i]` is the prize
                associated with intermediary `i`.
            branch (Branch): the current branch, which controls which intermediaries
                must/must not be matched.

        Returns:
            tuple[frozenset[str], float, float]: a tuple containing
                - the set of intermediary IDs that maximizes objective
                - the objective value corresponding to that set
                - the cost associated with that set.
        """

        known_ids = set(self.intermediary_ids)

        if branch.forced_match & branch.forced_unmatch:
            raise ValueError(
                "An intermediary cannot be both forced matched and forced unmatched."
            )

        if not branch.forced_match <= known_ids:
            raise ValueError("Branch contains unknown forced-match IDs.")

        if not branch.forced_unmatch <= known_ids:
            raise ValueError("Branch contains unknown forced-unmatch IDs.")

        if branch.count_flag:
            self.state.total_oracle_calls += 1

        if self.max_broken_share is not None:
            return self._capped_best_intermediary_set(intermediary_id_to_prize, branch)
        return self._uncapped_best_intermediary_set(intermediary_id_to_prize, branch)

    def _uncapped_best_intermediary_set(
        self,
        intermediary_id_to_prize: dict[str, float],
        branch: Branch
    ) -> tuple[frozenset[str], float, float] | None:
        """The oracle without the cap: C(y) = sum of het costs + C(|y|), so for each truck
        count the best set is the forced trucks plus the highest net prizes."""
        net_prizes = {
            intermediary_id: intermediary_id_to_prize[intermediary_id]
            - self.het_costs[intermediary_id]
            for intermediary_id in intermediary_id_to_prize.keys()
        }

        required_intermediaries = set(branch.forced_match)
        required_prizes_sum = sum(
            net_prizes[intermediary_id] for intermediary_id in required_intermediaries
        )
        len_required = len(required_intermediaries)

        for intermediary_id in branch.forced_unmatch:
            del net_prizes[intermediary_id]
        for intermediary_id in required_intermediaries:
            del net_prizes[intermediary_id]

        ordered_intermediaries = sorted(
            net_prizes.keys(), key=lambda x: net_prizes[x], reverse=True
        )

        # for k trucks the best set is the forced intermediaries plus the k - len_required
        # optional ones with the highest net prizes; its objective is the prizes minus C(k)
        def best_set_and_prizes(n_trucks: int) -> tuple[frozenset[str], float]:
            selected_optional = ordered_intermediaries[: n_trucks - len_required]
            prizes_sum = sum(
                net_prizes[intermediary_id] for intermediary_id in selected_optional
            )
            return (
                frozenset(required_intermediaries.union(selected_optional)),
                prizes_sum + required_prizes_sum,
            )

        smallest_fleet = min(self.routing_cost_by_truck_count)
        candidate_counts = range(
            max(len_required, smallest_fleet),
            min(self.max_fleet_size, len_required + len(ordered_intermediaries)) + 1,
        )
        candidates = {n_trucks: best_set_and_prizes(n_trucks) for n_trucks in candidate_counts}
        if not candidates:
            return None

        # exact objectives for the counts whose routing cost is known; an unknown count is
        # solved only while its optimistic objective (with the lower bound on C(k)) beats
        # the best exact objective so far, best optimistic objective first
        objs = {
            n_trucks: prizes - self.routing_cost_by_truck_count[n_trucks]
            for n_trucks, (_, prizes) in candidates.items()
            if n_trucks in self.routing_cost_by_truck_count
        }
        optimistic = sorted(
            (
                (prizes - self._routing_cost_lower_bound(n_trucks), n_trucks)
                for n_trucks, (_, prizes) in candidates.items()
                if n_trucks not in objs
            ),
            key=lambda pair: (-pair[0], pair[1]),
        )
        for optimistic_obj, n_trucks in optimistic:
            if objs and optimistic_obj <= max(objs.values()):
                break  # sorted: no remaining count can beat the best known one
            objs[n_trucks] = candidates[n_trucks][1] - self._routing_cost(n_trucks)

        # ties go to the fewest trucks
        max_obj = max(objs.values())
        best_trucks = min(n_trucks for n_trucks, obj in objs.items() if obj == max_obj)
        best_set = candidates[best_trucks][0]
        max_cost = (
            self.routing_cost_by_truck_count[best_trucks] +
            sum(
                self.het_costs[intermediary_id]
                for intermediary_id in best_set
            )
        )

        return best_set, max_obj, max_cost

    # ------------------------------------------------------- broken-relationships cap

    def _init_broken_cap(self, max_broken_share: float | None, broken_weight: str = "tons") -> None:
        """
        Set up the broken-relationships cap: farmers picked up by their status-quo truck h(f)
        are kept, and the kept weight must reach min_kept. broken_weight "farmers": weight 1,
        min_kept = ceil((1 - share) |F|); "tons": weight q_f, min_kept = (1 - share) sum q_f
        (checked with a slack of GurobiVRPSolver.KEPT_TOL). The cap restricts only the
        collection plan, so the set cost becomes C_phi(y) = sum of het costs + R_phi(y), with
        R_phi(y) the cheapest routing (edges + F per truck, like C(k)) of y's trucks that
        meets the cap. R_phi(y) depends on neither the het costs nor the ambiguity levels,
        so it is cached for the Optimizer's lifetime (`_capped_routing`, with its named
        routes; None if y cannot meet the cap).
        """
        self.max_broken_share = max_broken_share
        self.broken_weight = broken_weight
        self._pricing_slack = 0.0
        if max_broken_share is None:
            return
        # store status quo intermediary of each farmer
        self._home = {farmer.id: farmer.intermediary_id for farmer in self.instance.farmers}
        # trucks that can keep a farmer: those with farmers of their own (in the market)
        self._collecting = frozenset(self._home.values()) & frozenset(self.intermediary_ids)
        if broken_weight == "farmers":
            self._keep_weight = {farmer.id: 1.0 for farmer in self.instance.farmers}
            self._min_kept = float(math.ceil((1 - max_broken_share) * self.n_farmers - 1e-9))
        else:
            self._keep_weight = {farmer.id: float(farmer.quantity) for farmer in self.instance.farmers}
            self._min_kept = (1 - max_broken_share) * sum(self._keep_weight.values())
        self._capped_routing: dict[frozenset[str], tuple[float, dict[str, Route]] | None] = {}
        self._last_oracle_obj_bound = -math.inf
        # oracle answers by (branch, prizes, het costs): NPM and branch initialization ask the
        # same zero-prize questions in every scenario
        self._capped_oracle_memo: dict[tuple, tuple] = {}
        self.capped_stats = {"fast_path": 0, "oracle_mip": 0, "fixed_set_mip": 0, "memo_hits": 0}

    def _best_naming(
        self, intermediary_set: frozenset[str], routes: list[Route]
    ) -> tuple[float, dict[str, Route]]:
        """Most weight kept (farmers or tons, as the cap counts) over the assignments of
        `routes` to the set's trucks (routing cost does not depend on which truck drives
        which route)."""
        ids = sorted(intermediary_set)
        kept = np.array(
            [[sum(self._keep_weight[f.id] for f in route.farmers if self._home[f.id] == t)
              for t in ids] for route in routes], dtype=float
        )
        rows, cols = linear_sum_assignment(-kept)
        return float(kept[rows, cols].sum()), {ids[c]: routes[r] for r, c in zip(rows, cols)}

    def _cheapest_routes_meet_cap(self, intermediary_set: frozenset[str]) -> bool:
        """Fast path: if the cheapest routes for |y| trucks, best named, meet the cap, then
        R_phi(y) = C(|y|) (R_phi >= C always). Caches R_phi(y) when they do."""
        if intermediary_set in self._capped_routing:
            entry = self._capped_routing[intermediary_set]
            return entry is not None and entry[0] == self.routing_cost_by_truck_count.get(
                len(intermediary_set))
        n_trucks = len(intermediary_set)
        if self._routing_cost(n_trucks) is None:
            return False
        matching = self.routing_matching_by_truck_count.get(n_trucks)
        if matching is None:
            return False
        n_kept, named = self._best_naming(intermediary_set, matching.routes)
        if n_kept < self._min_kept - GurobiVRPSolver.KEPT_TOL:
            return False
        self._capped_routing[intermediary_set] = (self.routing_cost_by_truck_count[n_trucks], named)
        self.capped_stats["fast_path"] += 1
        return True

    def _capped_routing_cost(self, intermediary_set: frozenset[str]) -> float | None:
        """R_phi(y) for a given set (cached): the fast path, else the named VRP with the set
        fixed. None if y cannot meet the cap or has no feasible routing."""
        if intermediary_set in self._capped_routing:
            entry = self._capped_routing[intermediary_set]
            return None if entry is None else entry[0]
        if not intermediary_set or len(intermediary_set) > self.max_fleet_size:
            return None
        if self._cheapest_routes_meet_cap(intermediary_set):
            return self._capped_routing[intermediary_set][0]
        self.capped_stats["fixed_set_mip"] += 1
        # setting truck costs to zero returns exactly the routing costs
        result = self.vrp_solver.solve_named(
            named_costs={t: 0.0 for t in intermediary_set}, pool_costs=[],
            forced=set(intermediary_set), home=self._home, min_kept=self._min_kept, weights=self._keep_weight,
            threads=self.params.threads, time_limit_seconds=self.params.vrp_time_limit_seconds,
            mip_gap=self.params.vrp_mip_gap,
        )
        self._capped_routing[intermediary_set] = (
            None if result is None else (result["routing_cost"], result["routes"]))
        return None if result is None else result["routing_cost"]

    def _capped_best_intermediary_set(
        self,
        intermediary_id_to_prize: dict[str, float],
        branch: Branch
    ) -> tuple[frozenset[str], float, float] | None:
        """
        The oracle with the cap: max over y of sum (prize_t - het_t) - R_phi(y).

        Fast path: the uncapped oracle's set, if its cheapest routes meet the cap, is optimal
        (C_phi >= C everywhere). Otherwise the named VRP chooses y and its routes together
        (collecting trucks named, the rest an anonymous pool by net cost). A set already
        costed keeps its cached cost, so the catalogue and the oracle always agree.
        Sets `_last_oracle_obj_bound`, a proven upper bound on the oracle's objective.
        """
        key = (branch.forced_match, branch.forced_unmatch,
               tuple(sorted(intermediary_id_to_prize.items())), tuple(sorted(self.het_costs.items())))
        if key in self._capped_oracle_memo:
            self.capped_stats["memo_hits"] += 1
            result, self._last_oracle_obj_bound = self._capped_oracle_memo[key]
            return result
        result = self._capped_oracle_solve(intermediary_id_to_prize, branch)
        self._capped_oracle_memo[key] = (result, self._last_oracle_obj_bound)
        return result

    def _capped_oracle_solve(
        self,
        intermediary_id_to_prize: dict[str, float],
        branch: Branch
    ) -> tuple[frozenset[str], float, float] | None:
        """`_capped_best_intermediary_set` without the memo."""
        base = self._uncapped_best_intermediary_set(intermediary_id_to_prize, branch)
        
        # shortcut: if uncapped VRP already below the cap then just use it
        if base is not None and self._cheapest_routes_meet_cap(base[0]):
            self._last_oracle_obj_bound = base[1]
            return base

        # otherwise call the oracle on the named set
        self.capped_stats["oracle_mip"] += 1
        free = set(self.intermediary_ids) - branch.forced_match - branch.forced_unmatch
        net_cost = {
            t: self.het_costs[t] - intermediary_id_to_prize[t] for t in self.intermediary_ids
        }
        # named intermediaries are (a) forced or (b) free and collecting
        named = (free & self._collecting) | set(branch.forced_match)
        # pooled intermediaries are everyone else
        pool = sorted(((t, net_cost[t]) for t in free - self._collecting),
                      key=lambda pair: (pair[1], pair[0]))
        result = self.vrp_solver.solve_named(
            named_costs={t: net_cost[t] for t in sorted(named)}, pool_costs=pool,
            forced=set(branch.forced_match), home=self._home, min_kept=self._min_kept, weights=self._keep_weight,
            threads=self.params.threads, time_limit_seconds=self.params.vrp_time_limit_seconds,
            mip_gap=self.params.vrp_mip_gap,
        )
        if result is None:
            return None
        best_set = result["trucks"]
        if self._capped_routing.get(best_set) is None:
            self._capped_routing[best_set] = (result["routing_cost"], result["routes"])
        
        # reconstruct matched set cost
        routing_cost = self._capped_routing[best_set][0]
        cost = routing_cost + sum(self.het_costs[t] for t in best_set)
        obj = sum(intermediary_id_to_prize[t] for t in best_set) - cost
        self._last_oracle_obj_bound = max(obj, -result["bound"])
        return best_set, obj, cost

    def routes_for_set(self, intermediary_set) -> tuple[float | None, list[Route] | None]:
        """Routing cost (edges + F per truck) and routes behind a matched set's cost: C(|y|)
        and its VRP routes without the cap, R_phi(y) and its named routes with it."""
        intermediary_set = frozenset(intermediary_set)
        if self.max_broken_share is None:
            matching = self.routing_matching_by_truck_count.get(len(intermediary_set))
            return (self.routing_cost_by_truck_count.get(len(intermediary_set)),
                    None if matching is None else matching.routes)
        cost = self._capped_routing_cost(intermediary_set)
        if cost is None:
            return None, None
        named = self._capped_routing[intermediary_set][1]
        return cost, [named[t] for t in sorted(named)]

    def _is_valid_intermediary_set(
        self,
        branch: Branch, 
        intermediary_set: frozenset[str]
    ) -> bool:
        """
        Check whether a candidate selection respects a branch's restrictions.

        Returns:
            bool: `True` if `intermediary_set` does not violate any forced match or
                unmatch assignments, `False` otherwise.
        """
        for intermediary_id in branch.forced_unmatch:
            if intermediary_id in intermediary_set:
                return False

        for intermediary_id in branch.forced_match:
            if intermediary_id not in intermediary_set:
                return False

        return True

    def _configure_hist_sets(
        self,
        hist_set_method: str,
    ) -> None:
        """
        Sets the active historical sets, which the stability constraints are built
        against, according to `hist_set_method`. See `domain.hist_sets` for the rules.

        Args:
            hist_set_method (str): describes which method to use.

        Raises:
            ValueError: `hist_set_method` invalid.
        """
        self.active_hist_sets = configure_hist_sets(self.instance, hist_set_method)

    def _compute_status_quo_quantities(self) -> None:
        """
        Sets the expected status-quo quantity of each intermediary, derived from the
        currently active historical sets. Must be called after `_configure_hist_sets`.
        """
        self.status_quo_quantities = status_quo_quantities(
            self.instance,
            self.active_hist_sets,
        )

    def _calc_dominance(self) -> list[tuple[str, str]]:
        """Compute pairwise dominance relations between intermediaries.

        An intermediary ``i`` is said to dominate ``j`` if ``i`` has lower
        heterogeneous costs and at least as much expected historical fruit.
        The method returns a list of tuples *(i, j)* that satisfy this
        condition.  Dominance is used to enforce ordering constraints in the
        optimization models.

        Returns:
            list[tuple[str, str]]: list of dominance relationships where each
                entry is a tuple `(int_1, int_2)` with the convention that
                `int_1` dominates `int_2`.
        """

        # compare intermediaries
        def _dominates(i, j):
            return (
                self.het_costs[i.id] < self.het_costs[j.id]
                and self.status_quo_quantities[i.id] >= self.status_quo_quantities[j.id]
            )

        dominance_relations = []
        for intermediary_1, intermediary_2 in combinations(self.instance.intermediaries, 2):
            if _dominates(intermediary_1, intermediary_2):
                dominance_relations.append((intermediary_1.id, intermediary_2.id))
            if _dominates(intermediary_2, intermediary_1):
                dominance_relations.append((intermediary_2.id, intermediary_1.id))

        self.output.section("Dominance Relations")
        self.output.metric("Number of relations", len(dominance_relations))
        self.output.collection("Relations", dominance_relations)
        return dominance_relations

    def _initialize_routing_cost_by_truck_count(self) -> dict[int, float]:
        """
        Routing cost C(k) of serving every farmer with exactly k trucks.

        The cheapest fleet (k0 trucks, from a VRP over 1..max_fleet_size trucks) is solved
        first; its proven lower bound is a lower bound on C(k) for every k. Smaller fleets
        cost more to route but may still be cheapest once the intermediaries' fixed costs
        are added, so every count below k0 is solved exactly, down to the capacity bound
        ceil(total quantity / truck capacity) or the first infeasible count.

        Counts above k0: in approximate VRP mode, C(k) = C(k0) + (k - k0) * F for every k up
        to max_fleet_size. In exact mode they are solved on demand: the min-cost oracle
        solves C(k) only when the lower bound `_routing_cost_lower_bound(k)` says k trucks
        could beat the best count it already knows (`_get_best_intermediary_set`), and
        `intermediary_set_cost` solves the count of the set it is asked about.

        Capacity VRP mode (`_initialize_capacity_routing_costs`) solves one VRP instead, at
        the capacity bound, and fills every larger count with the closed form.

        Sets `routing_matching_by_truck_count` (the routes behind each exact cost),
        `min_cost_trucks` (k0) and `routing_cost_floor` (the lower bound on every C(k)).

        Returns:
            dict[int, float]: routing cost by truck count, in increasing truck count.
        """

        self.output.section("VRP Initialization")
        if self.params.vrp_mode == "capacity":
            return self._initialize_capacity_routing_costs()

        self.output.subsection("Solving for minimum cost matching")
        min_cost_matching = self.vrp_solver.solve(
            n_vehicles_lower_bound=1,
            n_vehicles_upper_bound=self.max_fleet_size,
            threads=self.params.threads,
            time_limit_seconds=self.params.vrp_time_limit_seconds,
            mip_gap=self.params.vrp_mip_gap,
        )
        min_trucks = len(min_cost_matching.routes)
        self.min_cost_trucks = min_trucks
        # proven lower bound of the cheapest-fleet VRP: no fleet size routes for less
        self.routing_cost_floor = min(
            self.vrp_solver.solve_log[-1]["best_bound"], min_cost_matching.cost
        )

        self.output.metric("Minimum-cost objective", min_cost_matching.cost)
        self.output.metric("Trucks used", min_trucks, precision=0)

        # the routes behind each exact routing cost (approximate costs have none)
        self.routing_matching_by_truck_count = {min_trucks: min_cost_matching}

        # fewer trucks than the cheapest fleet: exact solves down to the capacity bound
        total_quantity = sum(farmer.quantity for farmer in self.instance.farmers)
        capacity_bound = max(1, math.ceil(
            (total_quantity - Route.CAPACITY_TOL) / self.instance.truck_capacity_tons
        ))
        smaller_fleet_costs = {}
        for n_trucks in range(min_trucks - 1, capacity_bound - 1, -1):
            self.output.subsubsection(f"Number of Trucks = {n_trucks}")
            matching = self.vrp_solver.solve(
                n_vehicles_lower_bound=n_trucks,
                n_vehicles_upper_bound=n_trucks,
                threads=self.params.threads,
                time_limit_seconds=self.params.vrp_time_limit_seconds,
                mip_gap=self.params.vrp_mip_gap,
                allow_infeasible=True,
            )
            if matching is None:  # fewer trucks cannot carry every farmer either
                self.output.metric("Cost", "infeasible")
                break
            self.output.metric("Cost", matching.cost, precision=0)
            smaller_fleet_costs[n_trucks] = matching.cost
            self.routing_matching_by_truck_count[n_trucks] = matching

        routing_cost_by_truck_count = {
            n_trucks: smaller_fleet_costs[n_trucks] for n_trucks in sorted(smaller_fleet_costs)
        }

        self.output.blank()
        self.output.subsection(f"Routing costs using at least {min_trucks} trucks")
        self.output.metric("VRP mode", self.params.vrp_mode)
        self.output.blank()
        self.output.subsubsection(f"Number of Trucks = {min_trucks}")
        self.output.metric("Cost", min_cost_matching.cost, precision=0)
        routing_cost_by_truck_count[min_trucks] = min_cost_matching.cost

        if self.params.vrp_mode == "approximate":  # closed form: fill every count
            for n_trucks in range(min_trucks + 1, self.max_fleet_size + 1):
                routing_cost_by_truck_count[n_trucks] = (
                    min_cost_matching.cost
                    + (n_trucks - min_trucks) * self.instance.truck_fixed_cost
                )
        elif self.params.vrp_mode != "exact":
            raise ValueError("VRP Mode Not Recognized")

        self.output.section("Initial Routing Costs by Truck Count")
        self.output.metric("Number of Trucks", "Cost")
        for n_trucks in routing_cost_by_truck_count:
            self.output.metric(str(n_trucks), routing_cost_by_truck_count[n_trucks])

        return routing_cost_by_truck_count

    def _resolve_from_packing(self, n_trucks: int):
        """Capacity VRP mode, after a VRP with no solution within its limit: pack the farmers into
        n_trucks loads and re-solve the VRP from that packing (None if no packing exists)."""
        limit = self.params.vrp_time_limit_seconds
        packing = self.vrp_solver.pack(n_trucks, self.params.threads, limit)
        info = {"status": packing["status"], "runtime_seconds": packing["runtime_seconds"]}
        self.output.metric("No solution within the limit; packing", f'{packing["status"]} ({packing["runtime_seconds"]:.1f} s)')
        if packing["status"] == "infeasible":  # no packing, so no VRP solution either
            self.vrp_solver.solve_log.append({
                "n_vehicles_lower_bound": n_trucks, "n_vehicles_upper_bound": n_trucks,
                "status": "packing infeasible", "proven_optimal": False, "objective": None,
                "packing": info})
            return None
        if packing["status"] != "found":
            raise RuntimeError(f"VRP with {n_trucks} trucks: no solution, and no packing found within {limit} s")
        matching = self.vrp_solver.solve(
            n_vehicles_lower_bound=n_trucks,
            n_vehicles_upper_bound=n_trucks,
            threads=self.params.threads,
            time_limit_seconds=max(1.0, limit - packing["runtime_seconds"]),
            mip_gap=self.params.vrp_mip_gap,
            start=packing["groups"],
        )
        self.vrp_solver.solve_log[-1]["packing"] = info
        return matching

    def _initialize_capacity_routing_costs(self) -> dict[int, float]:
        """Capacity VRP mode: one VRP, with the fleet fixed at the capacity bound
        k0 = ceil(total quantity / truck capacity) (k0 + 1, ... if the farmers cannot be packed
        into k0 trucks), solved within vrp_time_limit_seconds; every larger count is
        C(k) = C(k0) + (k - k0) * F (the k0 routes plus k - k0 trucks at F each), as in
        approximate mode. Fewer than k0 trucks cannot carry every farmer, so no smaller count
        exists. If a VRP ends its time limit with no feasible solution (with little spare
        capacity it may neither find a packing nor prove there is none; scaling instance
        T120_r02 has 0.3 t spare over 47 trucks), the count is re-solved once from a packing of
        the farmers into its loads (`pack`, no routes; any packing is a feasible VRP solution),
        within vrp_time_limit_seconds minus the packing time; a proof that no packing exists
        skips the count. Solves that find a solution are unchanged. One solve per instance, so the routing time is bounded and the cost curve is
        increasing in k (scaling runs: experiments/scaling/case_study_scaling.py)."""
        if self.params.precomputed_routing is not None:
            return self._load_precomputed_routing(self.params.precomputed_routing)
        total_quantity = sum(farmer.quantity for farmer in self.instance.farmers)
        n_trucks = max(1, math.ceil(
            (total_quantity - Route.CAPACITY_TOL) / self.instance.truck_capacity_tons
        ))
        self.output.subsection("Solving the VRP at the capacity bound")
        matching = None
        while matching is None:
            if n_trucks > self.max_fleet_size:
                raise RuntimeError("no fleet up to max_fleet_size can carry every farmer")
            self.output.subsubsection(f"Number of Trucks = {n_trucks}")
            matching = self.vrp_solver.solve(
                n_vehicles_lower_bound=n_trucks,
                n_vehicles_upper_bound=n_trucks,
                threads=self.params.threads,
                time_limit_seconds=self.params.vrp_time_limit_seconds,
                mip_gap=self.params.vrp_mip_gap,
                allow_infeasible=True,
                allow_no_solution=True,
            )
            if matching is None and self.vrp_solver.solve_log[-1].get("no_solution_within_limit"):
                matching = self._resolve_from_packing(n_trucks)
            if matching is None:  # the farmers do not pack into n_trucks loads
                self.output.metric("Cost", "infeasible")
                n_trucks += 1
        self.output.metric("Cost", matching.cost, precision=0)
        return self._capacity_routing_costs(matching, self.vrp_solver.solve_log[-1]["best_bound"])

    def _load_precomputed_routing(self, record: Mapping) -> dict[int, float]:
        """Capacity VRP mode with OptimizerParams.precomputed_routing: rebuild the saved VRP
        solution's routes from their farmer ids (tree order, as GurobiVRPSolver does) instead of
        solving the VRP. Raises if the routes do not cover every farmer exactly once or do not
        reproduce the saved route costs and objective. The record is appended to the VRP solve
        log, flagged `precomputed`."""
        routes = [self.instance.calculate_tree_path(list(r["farmers"])) for r in record["routes"]]
        covered = [farmer.id for route in routes for farmer in route.farmers]
        if sorted(covered) != sorted(farmer.id for farmer in self.instance.farmers):
            raise ValueError("precomputed routes do not cover every farmer exactly once")
        for route, saved in zip(routes, record["routes"], strict=True):
            if "cost" in saved and abs(route.cost - saved["cost"]) > max(
                GurobiVRPSolver.OBJ_TOL, GurobiVRPSolver.OBJ_REL_TOL * abs(saved["cost"])
            ):
                raise ValueError(f"precomputed route cost {route.cost} != saved {saved['cost']}")
        matching = Matching(self.instance, routes)
        if abs(matching.cost - record["objective"]) > max(
            GurobiVRPSolver.OBJ_TOL, GurobiVRPSolver.OBJ_REL_TOL * abs(record["objective"])
        ):
            raise ValueError(
                f"precomputed routing cost {matching.cost} != saved objective {record['objective']}"
            )
        self.vrp_solver.solve_log.append(dict(record) | {"precomputed": True})
        self.output.subsection("Precomputed VRP solution at the capacity bound")
        self.output.metric("Number of Trucks", len(routes), precision=0)
        self.output.metric("Cost", matching.cost, precision=0)
        return self._capacity_routing_costs(matching, record["best_bound"])

    def _capacity_routing_costs(self, matching: "Matching", best_bound: float) -> dict[int, float]:
        """Capacity VRP mode: the routing state from the VRP solution at k0 = len(routes)
        trucks, C(k) = C(k0) + (k - k0) F for every larger count."""
        n_trucks = len(matching.routes)
        self.min_cost_trucks = n_trucks
        # a lower bound on every C(k) used: C(k0) >= its proven bound, larger counts cost more
        self.routing_cost_floor = min(best_bound, matching.cost)
        self.routing_matching_by_truck_count = {n_trucks: matching}
        routing_cost_by_truck_count = {
            k: matching.cost + (k - n_trucks) * self.instance.truck_fixed_cost
            for k in range(n_trucks, self.max_fleet_size + 1)
        }

        self.output.section("Initial Routing Costs by Truck Count")
        self.output.metric("Number of Trucks", "Cost")
        for k, cost in routing_cost_by_truck_count.items():
            self.output.metric(str(k), cost)
        return routing_cost_by_truck_count

    def _routing_cost(self, n_trucks: int) -> float | None:
        """C(n_trucks), solving its VRP (exact mode) the first time it is needed; None for
        a count the oracle cannot use (more than max_fleet_size trucks, or fewer than the
        smallest feasible fleet)."""
        cost = self.routing_cost_by_truck_count.get(n_trucks)
        if cost is not None:
            return cost
        if not self.min_cost_trucks < n_trucks <= self.max_fleet_size:
            return None
        # only exact mode leaves counts above k0 unsolved
        matching = self.vrp_solver.solve(
            n_vehicles_lower_bound=n_trucks,
            n_vehicles_upper_bound=n_trucks,
            threads=self.params.threads,
            time_limit_seconds=self.params.vrp_time_limit_seconds,
            mip_gap=self.params.vrp_mip_gap,
        )
        self.routing_matching_by_truck_count[n_trucks] = matching
        self.routing_cost_by_truck_count[n_trucks] = matching.cost
        self.output.metric(f"Lazily computed routing cost for {n_trucks} trucks", matching.cost)
        return matching.cost

    def _routing_cost_lower_bound(self, n_trucks: int) -> float:
        """A lower bound on C(n_trucks) without solving it: the cheapest fleet's proven
        bound, and n_trucks truck fixed costs (every truck used pays F)."""
        cost = self.routing_cost_by_truck_count.get(n_trucks)
        if cost is not None:
            return cost
        return max(self.routing_cost_floor, n_trucks * self.instance.truck_fixed_cost)

    def complete_routing_costs(self) -> dict[int, float]:
        """Solve C(k) for every usable truck count (analysis code that needs all of them;
        the search itself only solves the counts that could matter)."""
        for n_trucks in range(self.min_cost_trucks + 1, self.max_fleet_size + 1):
            self._routing_cost(n_trucks)
        return dict(sorted(self.routing_cost_by_truck_count.items()))

    def _initialize_intermediary_set_to_cost(self) -> dict[frozenset[str], float]:
        """Initialize the catalogue of all explored intermediary selections.

        Begins with the cheapest-fixed-cost intermediaries for the cheapest fleet's truck
        count (min_cost_trucks) and
        records its cost. Additional sets will be added during column
        generation.

        Returns:
            dict[frozenset[str], float]: a dict that records the cost associated with each matching.
        """
        if self.max_broken_share is not None:  # the cheapest set that meets the cap
            zero_prizes = {intermediary_id: 0.0 for intermediary_id in self.intermediary_ids}
            result = self._capped_best_intermediary_set(zero_prizes, Branch(set(), set()))
            if result is None:
                raise RuntimeError("No intermediary set meets the broken-relationships cap.")
            return {result[0]: result[2]}

        # sort intermediaries by heterogeneous costs.
        ordered_intermediaries = sorted(
            self.instance.intermediaries, 
            key=lambda x: self.het_costs[x.id], 
            reverse=False
        )
        # include the min_cost_trucks intermediaries with the lowest fixed costs
        min_set = set(
            [intermediary.id for intermediary in ordered_intermediaries[: self.min_cost_trucks]]
        )

        return {frozenset(min_set): self._intermediary_set_cost(min_set)}

    def _intermediary_set_cost(self, intermediary_set: frozenset[str] | set[str]) -> float:
        """Return the total cost of a given set of intermediaries.

        Combines the base VRP cost for the appropriate truck count with the
        heterogeneous costs of the selected intermediaries.

        Args:
            intermediary_set (set[str]): set of selected intermediaries.

        Returns:
            float: total cost associated with the set of intermediaries.
        """
        n_trucks = len(intermediary_set)
        vrp_cost = self.routing_cost_by_truck_count[n_trucks]
        het_costs = sum(
            self.het_costs[intermediary_id] for intermediary_id in intermediary_set
        )
        return vrp_cost + het_costs

    def _verify_farmer_distances(self):
        for farmer in self.instance.farmers:
            if farmer.paved_to_mill is None or farmer.dirt_to_mill is None:
                raise RuntimeError("Farmer distances not calculated.")

    # fallback LP settings, tried in order when the default solve returns no solution.
    # The primal LPs are always feasible (eta = 0 and large enough farmer payments
    # satisfy every stability cut), yet Gurobi's default dual simplex occasionally
    # misreports them as infeasible on badly scaled instances.
    LP_FALLBACK_PARAMS: tuple[dict[str, int], ...] = (
        {"Method": 0},                 # primal simplex
        {"Method": 2, "Crossover": 1},  # barrier, with crossover to a basic solution
        {"Method": 0, "Presolve": 0},  # primal simplex without presolve
    )

    def _optimize_lp(self, model: gp.Model, context: str) -> None:
        """Optimize `model`; if it returns no solution, retry with fallback settings.

        Successful default solves are untouched, so results are identical to a plain
        `model.optimize()` whenever that succeeds. Retries are logged and counted in
        `self.state.lp_fallbacks`; if every fallback also fails, raises via `_require_solution`.
        """
        previous_limit = model.Params.TimeLimit
        try:
            self._optimize_within_search_limit(model, context)
            if model.SolCount > 0:
                return

            first_status = model.Status
            for params in Optimizer.LP_FALLBACK_PARAMS:
                defaults = {name: model.getParamInfo(name)[2] for name in params}
                for name, value in params.items():
                    model.setParam(name, value)
                try:
                    self._optimize_within_search_limit(model, context)
                finally:
                    for name, value in defaults.items():
                        model.setParam(name, value)
                if model.SolCount > 0:
                    self.state.lp_fallbacks.append(
                        {"context": context, "first_status": first_status, "params": params}
                    )
                    self.output.warning(
                        f"{context}: default LP solve returned status {first_status}; "
                        f"solved with fallback {params}."
                    )
                    return

            self._require_solution(model, context)
        finally:
            if model.Params.TimeLimit != previous_limit:
                model.Params.TimeLimit = previous_limit

    def _search_time_left(self) -> float | None:
        """Seconds left before SolverOptions.time_limit_seconds inside an interruptible search;
        None outside one, or with no limit."""
        if not self.state.interruptible or not math.isfinite(self.options.time_limit_seconds):
            return None
        return self.options.time_limit_seconds - (time.perf_counter() - self.state.search_start)

    def _optimize_within_search_limit(self, model: gp.Model, context: str) -> None:
        """model.optimize(), stopped at the search time limit inside an interruptible search:
        Gurobi's TimeLimit is set to the time left, and a solve that reaches it raises
        SearchTimeLimit (its solution is not optimal, so it is not used). Outside an
        interruptible search, or with no limit, a plain model.optimize().
        TimeLimit only stops Gurobi; it does not change the path of a solve that ends before it,
        so a solve that finishes in time returns the same solution as without the limit."""
        left = self._search_time_left()
        if left is not None:
            if left <= 0:
                raise SearchTimeLimit(context)
            model.Params.TimeLimit = left
        model.optimize()
        if left is not None and model.Status == gp.GRB.TIME_LIMIT:
            raise SearchTimeLimit(context)

    @staticmethod
    def _require_solution(model: gp.Model, context: str) -> None:
        if model.SolCount == 0:
            raise RuntimeError(
                f"{context} produced no feasible solution; status={model.Status}."
            )

    def _print_optimizer_params(self) -> None:
        self.output.section("Optimizer Parameters")

        for param_field in fields(self.params):
            value = getattr(self.params, param_field.name)
            label = param_field.name

            if isinstance(value, Mapping):
                formatted = pformat(
                    dict(value),
                    width=self.output.width,
                    sort_dicts=True,
                    compact=False,
                )
                self.output.subsection(label)
                self.output.message(formatted, indent=1)
            else:
                self.output.metric(label, value)

    def _print_solver_options(self) -> None:
        self.output.section("Solver Options")

        for option in fields(self.options):
            value = getattr(self.options, option.name)

            label = option.name.replace("_", " ").title()
            self.output.metric(label, value)

        self.output.subsection("epsilons")
        self.output.message(
            pformat(dict(self.epsilons), width=self.output.width, sort_dicts=True, compact=False),
            indent=1,
        )
