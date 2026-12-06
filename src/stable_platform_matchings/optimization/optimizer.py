import time
from collections.abc import Mapping
from dataclasses import fields, replace
from itertools import combinations
from pprint import pformat

import gurobipy as gp
import numpy as np

from ..domain.hist_sets import configure_hist_sets, status_quo_quantities
from ..domain.instance import Instance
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
from .options import OptimizerParams, SolverOptions, validate_epsilons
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


class Optimizer:
    """Main optimization engine for the platform model.

    The optimizer maintains a catalogue of intermediary sets, solves primal and dual
    LPs, and handles branching decisions. ``solve`` dispatches to a search strategy:
    the paper's branch-and-bound (``paper_bnb``, ``paper_bnb_random``), the
    Lagrangian branch-and-price benchmark (``lagrangian_bnp``), the
    network-prioritized heuristic (``npm_capped``, ``npm_uncapped``), or
    ``enumeration``.
    """

    BRANCH_PRUNE_TOL = 1.0
    PRIMARY_OBJECTIVE_TOL = 1.0
    GLOBAL_LB_UPDATE_TOL = 1e-9

    RANDOM_BRANCH_TOL = 1.0
    CUT_TOL = 1.0
    COLUMN_TOL = 1.0
    INT_TOL = 1e-9

    N_MATCHINGS = 20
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

        self.min_trucks = min(self.routing_cost_by_truck_count)
        self.max_trucks = max(self.routing_cost_by_truck_count)

        self.route_by_farmer_ids_set = {}
        self.lp_fallbacks: list[dict[str, object]] = []  # reset by each solve()

        self.time_usage = {
            "tsp": 0.0,
            "adding_constraints_start": 0.0,
            "adding_constraints_found": 0.0,
            "solving": 0.0,
            "callback": 0.0,
            "total": 0.0,
        }

        self.best_lb_result: BranchPrimalResult | None = None
        self.best_lb_set: frozenset[str] | None = None

        self.het_costs: Mapping[str, float] = params.het_costs

        initial_set_to_cost = self._initialize_intermediary_set_to_cost()

        self._initial_intermediary_set_to_cost = initial_set_to_cost.copy()
        self.intermediary_set_to_cost = initial_set_to_cost.copy()

        # Ambiguity levels are set per solve. Nothing cached above depends on them, so
        # one Optimizer can be reused across an ambiguity sweep.
        self.epsilons: Mapping[str, float] = {}

        self.dominance_relations: list[tuple[str, str]] = []
        self.best_lb, self.best_ub = -float("inf"), float("inf")
        self.rng = None

        self.total_oracle_calls = 0
        self.oracle_calls = []

        # set by search strategies around node solves that may be abandoned on timeout
        self.interruptible = False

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
        supported by the branch-and-bound strategies (`paper_bnb`, `paper_bnb_random`).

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
        bnb_strategies = {"paper_bnb", "paper_bnb_random"}
        if (forced_match or forced_unmatch) and options.strategy not in bnb_strategies:
            raise ValueError(
                f"Forced restrictions are not supported by strategy {options.strategy!r}"
            )
        self.root_forced_match = forced_match
        self.root_forced_unmatch = forced_unmatch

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

        self.rng = np.random.default_rng(options.seed)

        self.intermediary_set_to_cost = self._initial_intermediary_set_to_cost.copy()
        self.route_by_farmer_ids_set = {}

        # reset solver state 
        self.best_lb, self.best_ub = -float("inf"), float("inf")
        self.best_lb_result = None
        self.best_lb_set = None
        self.total_oracle_calls = 0
        self.oracle_calls = []

        self.time_usage = {
            "tsp": 0.0,
            "adding_constraints_start": 0.0,
            "adding_constraints_found": 0.0,
            "solving": 0.0,
            "callback": 0.0,
            "total": 0.0,
        }

        # construct instance summary
        self.instance_summary = InstanceSummary(
            instance_snapshot=self.instance.to_snapshot(),
            params=self.params,
            strategy=self.options.strategy,
            epsilons=dict(self.epsilons)
        )
        # shared with the solver, so VRPs solved lazily during this solve are included
        self.instance_summary.vrp_solves = self.vrp_solver.solve_log
        self.lp_fallbacks: list[dict[str, object]] = []
        self.instance_summary.lp_fallbacks = self.lp_fallbacks

        self.output.section(f"Strategy: {self.options.strategy}")
        self.output.metric("Farmers", self.n_farmers, precision=0)
        self.output.metric("Intermediaries", self.n_intermediaries, precision=0)

        # search clock: time_limit_reached() and the search_* times measure from here
        self.interruptible = False
        self._search_start_wall = time.perf_counter()
        search_start_cpu = time.process_time()

        # solve using specified search strategy
        if self.options.strategy == "lagrangian_bnp":
            solve_lagrangian_bnp(self)
        elif self.options.strategy == "paper_bnb_random":
            solve_paper_bnb(self, max_violation_branching=False)
        elif self.options.strategy == "paper_bnb":
            solve_paper_bnb(self, max_violation_branching=True)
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

        self.instance_summary.search_wall_time = time.perf_counter() - self._search_start_wall
        self.instance_summary.search_cpu_time = time.process_time() - search_start_cpu

        self.instance_summary.time_usage = dict(self.time_usage)

        # raise error if optimization fails to find a solution, unless the time limit cut the
        # search off before any incumbent was found (then the method has no solution)
        no_incumbent = self.best_lb_result is None or self.best_lb_set is None
        if no_incumbent and self.instance_summary.termination != "time_limit":
            raise RuntimeError(
                "Optimization finished without finding a feasible incumbent."
            )

        if self.options.stabilize_final_solution and not no_incumbent:
            final_set = frozenset(self.best_lb_set)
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
            # record solution and print details
            self.best_lb_result = final_result
            self.best_lb = final_result.platform_profit

            self.record_summary()

        abs_gap = (
            self.best_ub - self.best_lb 
            if np.isfinite(self.best_lb) and np.isfinite(self.best_ub) 
            else float("inf")
        )
    
        if not np.isfinite(self.best_lb) or not np.isfinite(self.best_ub):
            rel_gap = float("inf")
        else:
            denominator = max(abs(self.best_lb), 1.0)
            rel_gap = max(0.0, abs_gap) / denominator

        # self.instance_summary.platform_solve_result = final_result
        self.instance_summary.platform_solve_result = self.best_lb_result
        self.instance_summary.total_time = time.time() - self.instance_summary.start_time
        self.instance_summary.total_oracle_calls = self.total_oracle_calls

        self.instance_summary.abs_gap = abs_gap
        self.instance_summary.rel_gap = rel_gap

        self.output.section("Solver Complete", fill="=")
        self.output.metric("Total time (seconds)", self.instance_summary.total_time)
        self.output.metric("Oracle calls", self.total_oracle_calls, precision=0)
        self.output.metric("Best lower bound", self.best_lb)
        self.output.metric("Best upper bound", self.best_ub)
        self.output.metric("Absolute gap", abs_gap)
        self.output.metric(
            "Relative gap (%)", 
            f"{100 * rel_gap:.3f}%" if np.isfinite(rel_gap) else "undefined"
        )

        return self.instance_summary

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

        initial_set_to_cost = self._initialize_intermediary_set_to_cost()
        self._initial_intermediary_set_to_cost = initial_set_to_cost.copy()
        self.intermediary_set_to_cost = initial_set_to_cost.copy()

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

        if min_cost_set not in self.intermediary_set_to_cost:
            self.intermediary_set_to_cost[min_cost_set] = min_cost

        return True

    def solve_primal_for_branch(
        self, 
        branch: Branch, 
        sol_type: str,
        compute_intermediary_welfare: bool,
        compute_farmer_welfare: bool
    ) -> BranchPrimalResult:
        """
        Solve the primal LP under given branch and solution type in-place.

        `sol_type` may be `exact`, `forced_lower_bound` or
        `forced_upper_bound' and controls additional constraints.
        The LP is re-optimized to find optimal solutions that maximize either
        farmer or intermediary welfare.

        Args:
            branch (Branch): branch whose primal LP is to be solved.
            sol_type (str): controls which constraints are imposed.

        Returns:
            PrimalSolution: summarizes the solution including profits and cut information.
        """

        # first get all valid intermediary selections
        # consistent with branch forced match/unmatch restrictions
        valid_intermediary_sets = [
            intermediary_set
            for intermediary_set in self.intermediary_set_to_cost
            if self._is_valid_intermediary_set(branch, intermediary_set)
        ]
        n_valid_intermediary_sets = len(valid_intermediary_sets)

        # create a new model
        model = gp.Model("Primal")
        model.setParam("OutputFlag", 0)
        model.setParam("Threads", self.params.threads)
        if self.params.lp_method is not None:
            model.setParam("Method", self.params.lp_method)

        # create payment variables for each farmer and intermediary
        farmer_payment_vars = model.addVars(
            self.farmer_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="farmer_payment"
        )

        intermediary_profit_vars = model.addVars(
            self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="intermediary_profit"
        )

        # create variables to indicate if intermediary set is used
        intermediary_set_prob_vars = model.addVars(
            list(range(n_valid_intermediary_sets)),
            vtype=gp.GRB.CONTINUOUS,
            lb=0.0,
            ub=1.0,
            name="intermediary_set_probs",
        )

        # create variables for stability constraints
        eta = model.addVars(self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="eta")
        kappa = model.addVars(
            [
                (intermediary.id, hist_set_index)
                for intermediary in self.instance.intermediaries
                for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
            ],
            vtype=gp.GRB.CONTINUOUS,
            lb=-float("inf"),
            name="kappa",
        )

        # constraint 1: sum of set selection probabilities equal one
        model.addConstr(
            gp.quicksum(intermediary_set_prob_vars[k] for k in range(n_valid_intermediary_sets))
            == 1,
            "set_probs_sum",
        )

        # constraints 2, 3: forced matched/unmatched intermediaries must be matched/unmatched
        intermediary_matched = {}
        for intermediary_id in self.intermediary_ids:
            intermediary_matched[intermediary_id] = gp.quicksum(
                intermediary_set_prob_vars[k]
                for k in range(n_valid_intermediary_sets)
                if intermediary_id in valid_intermediary_sets[k]
            )

        for intermediary_id in branch.forced_match:
            model.addConstr(
                intermediary_matched[intermediary_id] == 1,
                f"intermediary_matched_{intermediary_id}",
            )

        for intermediary_id in branch.forced_unmatch:
            model.addConstr(
                intermediary_matched[intermediary_id] == 0,
                f"intermediary_unmatched_{intermediary_id}",
            )

        # constraint 4: if applicable, do not pay unmatched intermediaries
        if sol_type in ["exact", "forced_lower_bound"]:
            if not self.options.pay_unmatched:
                for intermediary in self.instance.intermediaries:
                    model.addConstr(
                        intermediary_profit_vars[intermediary.id]
                        <= intermediary_matched[intermediary.id]
                        * intermediary.capacity
                        * self.instance.fruit_price_per_ton
                    )

        # constraint 5: if applicable, do not pay unmatched intermediaries (forced unmatch)
        if not self.options.pay_unmatched:
            model.addConstrs(
                intermediary_profit_vars[intermediary_id] <= 0
                for intermediary_id in branch.forced_unmatch
            )

        # constraint 6: if applicable, force to use min cost set
        if sol_type in ["forced_upper_bound", "forced_lower_bound"]:
            index_min_cost_set = valid_intermediary_sets.index(branch.min_cost_set)
            model.addConstr(
                intermediary_set_prob_vars[index_min_cost_set] == 1, 
                "forced_selection"
            )

        # constraint 7: constrain kappa to be the max deviation
        #   opportunity from historical set (for subset)
        # cuts kept per route for SolverOptions.record_deviation_routes
        route_cuts: dict[frozenset[str], tuple[Route, dict[tuple[str, int], gp.Constr]]] = {}
        for route in self.route_by_farmer_ids_set:
            route_cuts[route] = (
                self.route_by_farmer_ids_set[route],
                self._add_stability_cuts_for_route(
                    model, eta, kappa, farmer_payment_vars, self.route_by_farmer_ids_set[route]
                ),
            )

        # constraint 8: payment must be >= avg worst-case deviation
        #   opportunity from hist set + robust premium
        epsilons = self.epsilons
        stability_constrs = {}
        for intermediary in self.instance.intermediaries:
            # note that constraint 7 makes kappa equal to max deviation
            #   opportunity from historical set
            n_hist_sets = len(self.active_hist_sets[intermediary.id])
            avg_deviation_payoff = (
                1
                / n_hist_sets
                * gp.quicksum(
                    kappa[intermediary.id, hist_set_index]
                    for hist_set_index in range(n_hist_sets)
                )
            )
            stability_constrs[intermediary.id] = model.addConstr(
                intermediary_profit_vars[intermediary.id]
                >= avg_deviation_payoff + eta[intermediary.id] * epsilons[intermediary.id],
                f"stability_{intermediary.id}",
            )

        # impose optional constraints for farmer structured payments and intermediary domination
        fixed_payment = None
        payment_per_quantity = None
        paved_distance_penalty = None
        dirt_distance_penalty = None
        if self.options.structured_farmer_payments:
            fixed_payment = model.addVar(
                vtype=gp.GRB.CONTINUOUS, lb=-float("inf"), name="fixed_payment"
            )
            payment_per_quantity = model.addVar(
                vtype=gp.GRB.CONTINUOUS, lb=0.0, name="payment_per_quantity"
            )
            paved_distance_penalty = model.addVar(
                vtype=gp.GRB.CONTINUOUS, lb=0.0, name="paved_distance_penalty"
            )
            dirt_distance_penalty = model.addVar(
                vtype=gp.GRB.CONTINUOUS, lb=0.0, name="dirt_distance_penalty"
            )

            for farmer in self.instance.farmers:
                base_payments = fixed_payment + payment_per_quantity * farmer.quantity
                paved_penalty = (
                    paved_distance_penalty
                    * (farmer.paved_to_mill > self.PAVED_THRESHOLD)
                    * farmer.quantity
                )
                dirt_penalty = (
                    dirt_distance_penalty
                    * (farmer.dirt_to_mill > self.DIRT_THRESHOLD)
                    * farmer.quantity
                )
                # net payment should equal fixed payment plus per-quantity payment minus penalties
                model.addConstr(
                    farmer_payment_vars[farmer.id] == base_payments - paved_penalty - dirt_penalty,
                    f"structured_farmer_payment_{farmer.id}",
                )

        if self.options.dominance_constraints:
            self.output.collection("Applied dominance relations", self.dominance_relations)

            if not self.dominance_relations:
                self.output.warning(
                    "Domination is enabled, but no dominance relations were generated."
                )
            for intermediary_id_1, intermediary_id_2 in self.dominance_relations:
                model.addConstr(
                    intermediary_profit_vars[intermediary_id_1]
                    >= intermediary_profit_vars[intermediary_id_2],
                    f"domination_constraint_{intermediary_id_1}_{intermediary_id_2}",
                )

        # set objective
        total_fruit_value = sum(
            farmer.quantity * self.instance.fruit_price_per_ton 
            for farmer in self.instance.farmers
        )
        total_farmer_payments = gp.quicksum(
            farmer_payment_vars[farmer.id] for farmer in self.instance.farmers
        )
        total_intermediary_profits = gp.quicksum(
            intermediary_profit_vars[intermediary.id]
            for intermediary in self.instance.intermediaries
        )
        expected_intermediary_costs = gp.quicksum(
            intermediary_set_prob_vars[k]
            * self.intermediary_set_to_cost[valid_intermediary_sets[k]]
            for k in range(n_valid_intermediary_sets)
        )
        platform_profit_expr = (
            total_fruit_value
            - total_farmer_payments
            - total_intermediary_profits
            - expected_intermediary_costs
        )

        def add_violated_stability_cuts() -> int:
            """
            Check whether optimizer solution violates stability constraints
            and adds cuts accordingly.

            Returns:
                int: number of new stability cuts added to prevent current violations.
            """
            start_callback_time = time.perf_counter()
            eta_val = model.getAttr("X", eta)
            kappa_val = model.getAttr("X", kappa)
            farmer_payments = model.getAttr("X", farmer_payment_vars)

            new_route_by_farmer_ids_set = {}

            new_rows = 0
            for intermediary in self.instance.intermediaries:
                for hist_set_index, hist_set in enumerate(self.active_hist_sets[intermediary.id]):
                    # construct prize for each farmer, with quantity
                    # outside historical set incurring eta penalty
                    prizes = {}
                    for farmer in self.instance.farmers:
                        farmer_payment = farmer_payments[farmer.id]

                        quantity_outside_hist_set = (
                            farmer.quantity if farmer.id not in hist_set else 0.0
                        )

                        prizes[farmer.id] = (
                            farmer.quantity * self.instance.fruit_price_per_ton
                            - farmer_payment
                            - eta_val[intermediary.id] * quantity_outside_hist_set
                        )

                    # solve the prize-collecting TSP
                    start_tsp_time = time.perf_counter()
                    candidate_routes, candidate_objs = self.tsp_solver.solve(prizes)
                    
                    if not candidate_routes:
                        self.output.warning(
                            f"TSP returned no feasible routes for {intermediary.id}; "
                            f"hist_set_index={hist_set_index}"
                        )
                    self.time_usage["tsp"] += time.perf_counter() - start_tsp_time

                    # loop through routes and add cuts to stabilize violations
                    for route, obj in zip(candidate_routes, candidate_objs, strict=True):
                        if not route.farmers:
                            continue

                        violation = (
                            obj
                            - kappa_val[intermediary.id, hist_set_index]
                            - self.het_costs[intermediary.id]
                        )

                        farmer_ids_set = frozenset([farmer.id for farmer in route.farmers])
                        
                        # add cuts if unstable and farmer set not encountered before
                        if (
                            violation > Optimizer.CUT_TOL
                            and farmer_ids_set not in new_route_by_farmer_ids_set
                            and farmer_ids_set not in self.route_by_farmer_ids_set 
                        ):
                            start_time = time.perf_counter()
                            route_cuts[farmer_ids_set] = (
                                route,
                                self._add_stability_cuts_for_route(
                                    model, eta, kappa, farmer_payment_vars, route
                                ),
                            )
                            new_rows += 1
                            self.time_usage["adding_constraints_found"] += (
                                time.perf_counter() - start_time
                            )

                            new_route_by_farmer_ids_set[farmer_ids_set] = route

            self.route_by_farmer_ids_set.update(new_route_by_farmer_ids_set)

            self.time_usage["callback"] += time.perf_counter() - start_callback_time

            return new_rows

        def optimize_with_stabilization(
            objective: gp.LinExpr,
            context: str,
        ) -> tuple[int, float]:
            
            model.setObjective(objective, gp.GRB.MAXIMIZE)

            rows_added = 0

            while True:
                if self.interruptible and self.time_limit_reached():
                    raise SearchTimeLimit(context)
                start = time.perf_counter()
                self._optimize_lp(model, context)
                self.time_usage["solving"] += time.perf_counter() - start

                new_rows = add_violated_stability_cuts()
                rows_added += new_rows

                if new_rows == 0:
                    return rows_added, model.ObjVal

        def _extract_result(
            model, 
            platform_profit, 
            payment_per_quantity, 
            paved_distance_penalty, 
            dirt_distance_penalty
        ):
            intermediary_profits = {
                intermediary.id: intermediary_profit_vars[intermediary.id].X
                for intermediary in self.instance.intermediaries
            }
            farmer_payments = {
                farmer.id: farmer_payment_vars[farmer.id].X 
                for farmer in self.instance.farmers
            }
            raw_set_probabilities = model.getAttr(
                "X",
                intermediary_set_prob_vars,
            )

            set_probabilities = {
                valid_intermediary_sets[k]: raw_set_probabilities[k]
                for k in range(n_valid_intermediary_sets)
            }
            expected_intermediary_cost = gp.quicksum(
                intermediary_set_prob_vars[k]
                * self.intermediary_set_to_cost[valid_intermediary_sets[k]]
                for k in range(n_valid_intermediary_sets)
            ).getValue()

            result = OptimizationResult(
                intermediary_set_probabilities=set_probabilities,
                farmer_payments=farmer_payments,
                intermediary_profits=intermediary_profits,
                platform_profit=platform_profit,
                expected_intermediary_cost=expected_intermediary_cost
            )

            if (
                payment_per_quantity is not None
                and paved_distance_penalty is not None
                and dirt_distance_penalty is not None
            ):
                result.payment_per_quantity = payment_per_quantity.X
                result.paved_distance_penalty = paved_distance_penalty.X
                result.dirt_distance_penalty = dirt_distance_penalty.X

            return result


        # extract solution information and add to solution summary
        primary_rows, platform_profit = optimize_with_stabilization(
            platform_profit_expr,
            f"Primary primal solve ({sol_type})",
        )

        primary_result = _extract_result(
            model=model,
            platform_profit=platform_profit,
            payment_per_quantity=payment_per_quantity,
            paved_distance_penalty=paved_distance_penalty,
            dirt_distance_penalty=dirt_distance_penalty
        )
        # duals of the primary solve, read before the welfare re-optimizations change the model
        primary_result.eta = {
            intermediary_id: eta[intermediary_id].X for intermediary_id in self.intermediary_ids
        }
        primary_result.stability_duals = {
            intermediary_id: constr.Pi for intermediary_id, constr in stability_constrs.items()
        }
        if self.options.record_deviation_routes:
            primary_result.deviation_routes = self._deviation_routes_from_duals(
                route_cuts, farmer_payment_vars
            )

        if not compute_intermediary_welfare and not compute_farmer_welfare:
            return BranchPrimalResult(
                primary_result=primary_result,
                primary_n_added_rows=primary_rows
            )

        # re-optimization of degenerate solutions (since there can be multiple optimal solutions)
        model.addConstr(
            platform_profit_expr >= model.ObjVal - Optimizer.PRIMARY_OBJECTIVE_TOL, "optimality"
        )

        if compute_intermediary_welfare:
            # re-optimize to get max intermediary welfare solution
            intermediary_welfare = gp.quicksum(
                intermediary_profit_vars[intermediary_id] 
                for intermediary_id in self.intermediary_ids
            )

            _, max_intermediary_welfare = optimize_with_stabilization(
                intermediary_welfare,
                "Maximum intermediary-welfare solve",
            )

            # extract solution information and add to solution summary
            max_intermediary_welfare_platform_profit = platform_profit_expr.getValue()
            max_intermediary_welfare_result = _extract_result(
                model=model,
                platform_profit=max_intermediary_welfare_platform_profit,
                payment_per_quantity=payment_per_quantity,
                paved_distance_penalty=paved_distance_penalty,
                dirt_distance_penalty=dirt_distance_penalty
            )
        else:
            max_intermediary_welfare = None
            max_intermediary_welfare_result = None

        if compute_farmer_welfare:
            # re-optimize to get max farmer welfare solution
            farmer_welfare = gp.quicksum(
                farmer_payment_vars[farmer.id] for farmer in self.instance.farmers
            )

            _, max_farmer_welfare = optimize_with_stabilization(
                farmer_welfare,
                "Maximum farmer-welfare solve",
            )

            max_farmer_welfare_platform_profit = platform_profit_expr.getValue()
            max_farmer_welfare_result = _extract_result(
                model=model,
                platform_profit=max_farmer_welfare_platform_profit,
                payment_per_quantity=payment_per_quantity,
                paved_distance_penalty=paved_distance_penalty,
                dirt_distance_penalty=dirt_distance_penalty
            )
        else:
            max_farmer_welfare = None
            max_farmer_welfare_result = None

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


    def solve_dual_for_branch(self, branch: Branch) -> BranchDualResult:
        """Construct and solve the dual LP for a given branch.

        The dual problem is used to generate new columns via a
        pricing subproblem.  It returns the objective value and the number of
        columns added.

        Args:
            branch (Branch): branch whose dual LP is to be solved.

        Returns:
            dict[str, float | int]: a dict containing the objective value
                and the number of columns added.
        """

        model = gp.Model("Dual")
        model.setParam("OutputFlag", 0)
        model.setParam("Threads", self.params.threads)
        if self.params.lp_method is not None:
            model.setParam("Method", self.params.lp_method)

        # create dual variables
        # dual variable corresponding to route-based stability cuts
        alpha = model.addVars(
            [
                (intermediary.id, hist_set_index, route_set_index)
                for intermediary in self.instance.intermediaries            
                for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
                for route_set_index in self.route_by_farmer_ids_set
            ],
            vtype=gp.GRB.CONTINUOUS,
            lb=0.0,
        )

        # dual variable corresponding to constraint that intermediary set probabilities sum to one
        beta = model.addVar(vtype=gp.GRB.CONTINUOUS, lb=-float("inf"), name="beta")

        # dual variable corresponding to constraint that unmatched intermediaries are not paid
        lamb: gp.tupledict | None = None

        if not self.options.pay_unmatched:
            lamb = model.addVars(
                self.intermediary_ids, 
                vtype=gp.GRB.CONTINUOUS, 
                lb=0.0, 
                name="lamb"
            )

        # dual variables corresponding to intermediary-payment stability constraints
        mu = model.addVars(self.intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="mu")

        # optional dual variables corresponding to optional primal
        #   structured farmer payment and domination constraints
        gamma: gp.tupledict | None = None
        if self.options.structured_farmer_payments:
            gamma = model.addVars(
                self.farmer_ids, vtype=gp.GRB.CONTINUOUS, lb=-float("inf"), name="gamma"
            )

        D: gp.tupledict | None = None
        if self.options.dominance_constraints:
            self.output.collection("Applied dominance relations", self.dominance_relations)

            if not self.dominance_relations:
                self.output.warning(
                    "Domination is enabled, but no dominance relations were generated."
                )
            D = model.addVars(
                self.dominance_relations, vtype=gp.GRB.CONTINUOUS, lb=0.0, name="D"
            )

        # dual constraint 1: corresponds to farmer_payment_vars in primal
        if gamma is not None:
            for farmer in self.instance.farmers:
                model.addConstr(
                    gamma[farmer.id]
                    - 1
                    + gp.quicksum(
                        alpha[intermediary.id, hist_set_index, route_set_index]
                        * (farmer.id in route_set_index)
                        for intermediary in self.instance.intermediaries
                        for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
                        for route_set_index in self.route_by_farmer_ids_set
                    )
                    <= 0
                )
        else:
            for farmer in self.instance.farmers:
                model.addConstr(
                    -1
                    + gp.quicksum(
                        alpha[intermediary.id, hist_set_index, route_set_index]
                        * (farmer.id in route_set_index)
                        for intermediary in self.instance.intermediaries
                        for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
                        for route_set_index in self.route_by_farmer_ids_set
                    )
                    <= 0
                )
        # dual constraint 2: corresponds to intermediary_profit_vars in primal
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

                model.addConstr(
                    lhs <= 0,
                    f"domination_constraint_{intermediary.id}",
                )
        else:
            if lamb is not None:
                for intermediary in self.instance.intermediaries:
                    model.addConstr(-1 + mu[intermediary.id] - lamb[intermediary.id] <= 0)
            else:
                for intermediary in self.instance.intermediaries:
                    model.addConstr(-1 + mu[intermediary.id] <= 0)
        # dual constraint 3: corresponds to intermediary_set_prob_vars in primal
        if lamb is not None:
            model.addConstrs(
                -self.intermediary_set_to_cost[intermediary_set]
                + gp.quicksum(
                    lamb[intermediary_id]
                    * self.intermediary_id_to_capacity[intermediary_id]
                    * self.instance.fruit_price_per_ton
                    for intermediary_id in intermediary_set
                )
                - beta
                <= 0
                for intermediary_set in self.intermediary_set_to_cost
                if self._is_valid_intermediary_set(branch, intermediary_set)
            )
        else:
            model.addConstrs(
                -self.intermediary_set_to_cost[intermediary_set] - beta <= 0 
                for intermediary_set in self.intermediary_set_to_cost 
                if self._is_valid_intermediary_set(branch, intermediary_set)
            )
        # dual constraint 4: corresponds to eta variable in primal
        for intermediary in self.instance.intermediaries:
            model.addConstr(
                -self.epsilons[intermediary.id] * mu[intermediary.id]
                + gp.quicksum(
                    alpha[intermediary.id, hist_set_index, route_set_index]
                    * sum(
                        farmer.quantity
                        for farmer in self.route_by_farmer_ids_set[route_set_index].farmers
                        if farmer.id not in self.active_hist_sets[intermediary.id][hist_set_index]
                    )
                    for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
                    for route_set_index in self.route_by_farmer_ids_set
                )
                <= 0
            )
        # dual constraint 5: corresponds to kappa variable in primal
        for intermediary in self.instance.intermediaries:
            for hist_set_index in range(len(self.active_hist_sets[intermediary.id])):
                model.addConstr(
                    -1 / len(self.active_hist_sets[intermediary.id]) * mu[intermediary.id]
                    + gp.quicksum(
                        alpha[intermediary.id, hist_set_index, route_set_index]
                        for route_set_index in self.route_by_farmer_ids_set
                    )
                    == 0
                )
        # optional dual constraints corresponding to optional
        #   primal structured farmer payments variables
        if gamma is not None:
            # dual constraint corresponding to fixed_payment variable in primal
            model.addConstr(
                gp.quicksum(gamma[farmer.id] for farmer in self.instance.farmers) == 0,
                "gamma_sum_zero",
            )
            # dual constraint corresponding to payment_per_quantity variable in primal
            model.addConstr(
                gp.quicksum(
                    -gamma[farmer.id] * farmer.quantity for farmer in self.instance.farmers
                ) <= 0,
                "gamma_quantity_zero",
            )

            # dual constraint corresponding to paved_distance_penalty variable in primal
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
            # dual constraint corresponding to dirt_distance_penalty variable in primal
            model.addConstr(
                gp.quicksum(
                    gamma[farmer.id] * (farmer.dirt_to_mill>self.DIRT_THRESHOLD) * farmer.quantity
                    for farmer in self.instance.farmers
                )
                <= 0,
                "gamma_dist_zero_2",
            )

        # set objective
        total_fruit_revenue = sum(
            self.instance.fruit_price_per_ton * farmer.quantity 
            for farmer in self.instance.farmers
        )
        fruit_revenue_by_route = {
            route_set_idx: sum(
                self.instance.fruit_price_per_ton * farmer.quantity 
                for farmer in route.farmers
            )
            for route_set_idx, route in self.route_by_farmer_ids_set.items()
        }
        stability_cut_constant_terms = gp.quicksum(
            alpha[intermediary.id, hist_set_index, route_set_index]
            * (
                route.cost
                + self.het_costs[intermediary.id]
                - fruit_revenue_by_route[route_set_index]
            )
            for intermediary in self.instance.intermediaries
            for hist_set_index in range(len(self.active_hist_sets[intermediary.id]))
            for route_set_index, route in self.route_by_farmer_ids_set.items()
        )

        objective = total_fruit_revenue + beta + stability_cut_constant_terms
        model.setObjective(objective, gp.GRB.MINIMIZE)
        model.update()

        # optimize with a subset of columns
        self._optimize_lp(model, "Initial dual solve")

        # column generation
        n_added_cols = 0
        if lamb is not None:
            while True:
                if self.interruptible and self.time_limit_reached():
                    raise SearchTimeLimit("Dual column-generation solve")
                # prize new intermediary sets
                intermediary_id_to_prize = {
                    self.intermediary_ids[i]: (
                        lamb[self.intermediary_ids[i]].X
                        * self.intermediary_id_to_capacity[self.intermediary_ids[i]]
                        * self.instance.fruit_price_per_ton
                    )
                    for i in range(self.n_intermediaries)
                }

                # get best intermediary set, objective, and costs given prizes
                result = self._get_best_intermediary_set(intermediary_id_to_prize, branch)
                if result is None:
                    raise RuntimeError(
                        "Branch became infeasible during dual column generation "
                        "after passing branch initialization."
                    )
                
                best_intermediary_set, best_obj, best_cost = result
                best_intermediary_set = frozenset(best_intermediary_set)

                # add the most violated intermediary set constraint and re-solve.
                # stop when the pricing problem finds no intermediary set
                # whose dual constraint is violated beyond COLUMN_TOL.
                if best_obj > beta.X + Optimizer.COLUMN_TOL:
                    constr = (
                        gp.quicksum(
                            lamb[intermediary_id]
                            * self.intermediary_id_to_capacity[intermediary_id]
                            * self.instance.fruit_price_per_ton
                            for intermediary_id in best_intermediary_set
                        )
                        - beta
                        - best_cost
                        <= 0
                    )

                    if best_intermediary_set in self.intermediary_set_to_cost:
                        raise RuntimeError(
                            f"Intermediary set {best_intermediary_set} already exists"
                        )
                    
                    if not self._is_valid_intermediary_set(branch, best_intermediary_set):
                        raise RuntimeError(
                            f"Intermediary set {best_intermediary_set}"
                            f"is not valid for branch {branch}"
                        )

                    self.intermediary_set_to_cost[best_intermediary_set] = best_cost

                    model.addConstr(constr, f"intermediary_set_constraint_{n_added_cols}")
                    n_added_cols += 1
                    self._optimize_lp(model, "Dual column-generation solve")

                else:
                    break

        return BranchDualResult(objective_value=model.ObjVal, n_added_columns=n_added_cols)

    def exceeds_global_lb(self, value: float, tolerance: float) -> bool:
        return value > self.best_lb + tolerance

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
        (`_add_stability_cuts_for_route`, `tsp_solver`, and the prizes and `CUT_TOL` of
        `add_violated_stability_cuts`). By LP duality this is the intermediary's worst-case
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
            price = self.instance.fruit_price_per_ton

            with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
                model.setParam("Threads", self.params.threads)
                if self.params.lp_method is not None:
                    model.setParam("Method", self.params.lp_method)
                fixed = [farmer_payments[farmer_id] for farmer_id in self.farmer_ids]
                # fix farmer payments
                farmer_payment_vars = model.addVars(self.farmer_ids, lb=fixed, ub=fixed)
                eta = model.addVars(self.intermediary_ids, lb=0.0)
                kappa = model.addVars(
                    [
                        (intermediary.id, k)
                        for intermediary in self.instance.intermediaries
                        for k in range(len(self.active_hist_sets[intermediary.id]))
                    ],
                    lb=-float("inf"),
                )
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
                    # the prizes of add_violated_stability_cuts
                    prizes = {
                        farmer.id: farmer.quantity * price
                        - farmer_payments[farmer.id]
                        - eta_value * (farmer.quantity if farmer.id not in hist_set else 0.0)
                        for farmer in self.instance.farmers
                    }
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
                            if violation > Optimizer.CUT_TOL and add_route(route):
                                added += 1
                    if not added:
                        break
                else:
                    raise RuntimeError(
                        f"Worst-case deviation for {intermediary_id} did not converge "
                        f"within {max_rounds} separation rounds."
                    )

                # duals of the cuts give the worst-case distribution, which carries
                # weight 1/n_sets per historical set in the objective
                routes = []
                for route, cuts in own_cuts.values():
                    for k, cut in enumerate(cuts):
                        probability = -cut.Pi * n_sets
                        if probability > 1e-9:
                            routes.append((k, route, probability))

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
        return time.perf_counter() - self._search_start_wall >= self.options.time_limit_seconds

    def record_summary(self) -> None:
        elapsed = time.time() - self.instance_summary.start_time

        if np.isfinite(self.best_lb) and np.isfinite(self.best_ub):
            absolute_gap = max(0.0, self.best_ub - self.best_lb)
            relative_gap_value = absolute_gap / max(abs(self.best_lb), 1.0)
        else:
            absolute_gap = float("inf")
            relative_gap_value = float("inf")

        self.instance_summary.timestamps.append(elapsed)
        self.instance_summary.lower_bounds.append(self.best_lb)
        self.instance_summary.upper_bounds.append(self.best_ub)
        self.instance_summary.optimality_gaps.append(absolute_gap)
        self.instance_summary.relative_optimality_gaps.append(
            relative_gap_value
        )
        self.instance_summary.oracle_calls.append(
            self.total_oracle_calls
        )

    def _deviation_routes_from_duals(
        self,
        route_cuts: dict[frozenset[str], tuple[Route, dict[tuple[str, int], gp.Constr]]],
        farmer_payment_vars: gp.tupledict,
    ) -> dict[str, list[dict[str, object]]]:
        """
        Worst-case deviation distribution of each `record_deviation_routes` intermediary.

        At the optimum of the primal, the duals of an intermediary's stability cuts are
        proportional to its worst-case distribution over deviation routes (the same
        distribution `worst_case_deviation` returns at the solution's payments). They are
        normalized to sum to one within each historical set; an intermediary whose cuts all
        have zero dual (its stability constraint does not bind) gets an empty list.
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
                        "route_cost": route.cost - self.instance.truck_fixed_cost,
                        "value": route.value - self.het_costs[intermediary_id]
                        - sum(payments[farmer.id] for farmer in route.farmers),
                    })
            records[intermediary_id] = sorted(entries, key=lambda e: (e["hist_set"], -e["weight"]))
        return records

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
        self._ensure_routing_costs_up_to(len(intermediary_set))
        routing_cost = self.routing_cost_by_truck_count.get(len(intermediary_set))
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
            self.total_oracle_calls += 1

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

        self._ensure_routing_costs_up_to(len_required)

        ordered_intermediaries = sorted(
            net_prizes.keys(), key=lambda x: net_prizes[x], reverse=True
        )
        objs = {}
        for n_trucks in self.routing_cost_by_truck_count:
            n_optional_needed = n_trucks - len_required

            if n_optional_needed < 0:
                continue

            if n_optional_needed > len(ordered_intermediaries):
                continue

            selected_optional = ordered_intermediaries[:n_optional_needed]

            prizes_sum = sum(
                net_prizes[intermediary_id] for intermediary_id in selected_optional
            )

            intermediary_set = frozenset(required_intermediaries.union(selected_optional))

            objs[intermediary_set] = (
                prizes_sum + required_prizes_sum - self.routing_cost_by_truck_count[n_trucks]
            )

        if not objs:
            return None

        max_obj = max(objs.values())
        max_intermediary_set = [
            intermediary_set for intermediary_set, obj in objs.items() if obj == max_obj
        ]
        max_cost = (
            self.routing_cost_by_truck_count[len(max_intermediary_set[0])] + 
            sum(
                self.het_costs[intermediary_id] 
                for intermediary_id in max_intermediary_set[0]
            )
        )

        return max_intermediary_set[0], max_obj, max_cost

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
        """Compute an initial set of matchings by solving simple VRPs.

        The method solves a sequence of vehicle routing problems with
        increasing minimum truck counts to populate ``self.base_matchings``.
        These provide starting points for column generation.  The results are
        also used to determine ``min_trucks`` and ``max_trucks``.

        Returns:
            dict[int, Matching]: a dict that associates the number of trucks with
                a Matching corresponding to it.
        """

        self.output.section("VRP Initialization")

        # solve for min cost matchin
        self.output.subsection("Solving for minimum cost matching")
        min_cost_matching = self.vrp_solver.solve(
            n_vehicles_lower_bound=1,
            n_vehicles_upper_bound=self.max_fleet_size,
            threads=self.params.threads,
            time_limit_seconds=self.params.vrp_time_limit_seconds,
            mip_gap=self.params.vrp_mip_gap,
        )
        min_trucks = len(min_cost_matching.routes)

        self.output.metric("Minimum-cost objective", min_cost_matching.cost)
        self.output.metric("Trucks used", min_trucks, precision=0)

        self.output.blank()
        self.output.subsection(f"Populating routing costs using at least {min_trucks} trucks")
        self.output.metric("VRP mode", self.params.vrp_mode)
        self.output.blank()
        self.output.subsubsection(f"Number of Trucks = {min_trucks}")
        self.output.metric("Cost", min_cost_matching.cost, precision=0)
        routing_cost_by_truck_count = {min_trucks: min_cost_matching.cost}
        # the routes behind each exact routing cost (approximate costs have none)
        self.routing_matching_by_truck_count = {min_trucks: min_cost_matching}

        for n_trucks in range(
            min_trucks + 1, min(self.max_fleet_size + 1, min_trucks + Optimizer.N_MATCHINGS)
        ):
            self.output.blank()
            self.output.subsubsection(f"Number of Trucks = {n_trucks}")
            if self.params.vrp_mode == "exact":
                matching = self.vrp_solver.solve(
                    n_vehicles_lower_bound=n_trucks, 
                    n_vehicles_upper_bound=n_trucks, 
                    threads=self.params.threads,
                    time_limit_seconds=self.params.vrp_time_limit_seconds,
                    mip_gap=self.params.vrp_mip_gap,
                )
                cost = matching.cost
                self.routing_matching_by_truck_count[n_trucks] = matching

            elif self.params.vrp_mode == "approximate":
                cost = (
                    min_cost_matching.cost
                    + (n_trucks - min_trucks) * self.instance.truck_fixed_cost
                )
            else:
                raise ValueError("VRP Mode Not Recognized")
            self.output.metric("Cost", cost, precision=0)
            routing_cost_by_truck_count[n_trucks] = cost

        self.output.section("Initial Routing Costs by Truck Count")
        self.output.metric("Number of Trucks", "Cost")
        for n_trucks in routing_cost_by_truck_count:
            self.output.metric(str(n_trucks), routing_cost_by_truck_count[n_trucks])

        return routing_cost_by_truck_count

    def _ensure_routing_costs_up_to(self, n_trucks: int) -> None:
        """Make sure routing_cost_by_truck_count has an entry for every
        truck count up to n_trucks (capped at max_fleet_size, the smaller of the
        number of intermediaries and of farmers), computing and caching any
        missing values on demand.
        """
        n_trucks = min(n_trucks, self.max_fleet_size)
        current_max = max(self.routing_cost_by_truck_count)

        if n_trucks <= current_max:
            return

        for k in range(current_max + 1, n_trucks + 1):
            if self.params.vrp_mode == "exact":
                matching = self.vrp_solver.solve(
                    n_vehicles_lower_bound=k,
                    n_vehicles_upper_bound=k,
                    threads=self.params.threads,
                    time_limit_seconds=self.params.vrp_time_limit_seconds,
                    mip_gap=self.params.vrp_mip_gap,
                )
                cost = matching.cost
                self.routing_matching_by_truck_count[k] = matching
            elif self.params.vrp_mode == "approximate":
                base_n, base_cost = next(iter(self.routing_cost_by_truck_count.items()))
                cost = base_cost + (k - base_n) * self.instance.truck_fixed_cost
            else:
                raise ValueError("VRP Mode Not Recognized")

            self.routing_cost_by_truck_count[k] = cost
            self.output.metric(f"Lazily computed routing cost for {k} trucks", cost)

        self.max_trucks = max(self.max_trucks, n_trucks)

    def _initialize_intermediary_set_to_cost(self) -> dict[frozenset[str], float]:
        """Initialize the catalogue of all explored intermediary selections.

        Begins with the cheapest matching for the minimum truck count and
        records its cost. Additional sets will be added during column
        generation.

        Returns:
            dict[frozenset[str], float]: a dict that records the cost associated with each matching.
        """
        # sort intermediaries by heterogeneous costs.
        ordered_intermediaries = sorted(
            self.instance.intermediaries, 
            key=lambda x: self.het_costs[x.id], 
            reverse=False
        )
        # include first min_trucks intermediaries in min_set.
        min_set = set(
            [intermediary.id for intermediary in ordered_intermediaries[: self.min_trucks]]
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
        `self.lp_fallbacks`; if every fallback also fails, raises via `_require_solution`.
        """
        model.optimize()
        if model.SolCount > 0:
            return

        first_status = model.Status
        for params in Optimizer.LP_FALLBACK_PARAMS:
            defaults = {name: model.getParamInfo(name)[2] for name in params}
            for name, value in params.items():
                model.setParam(name, value)
            model.optimize()
            for name, value in defaults.items():
                model.setParam(name, value)
            if model.SolCount > 0:
                self.lp_fallbacks.append(
                    {"context": context, "first_status": first_status, "params": params}
                )
                self.output.warning(
                    f"{context}: default LP solve returned status {first_status}; "
                    f"solved with fallback {params}."
                )
                return

        self._require_solution(model, context)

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

        for field in fields(self.options):
            value = getattr(self.options, field.name)

            label = field.name.replace("_", " ").title()
            self.output.metric(label, value)

        self.output.subsection("epsilons")
        self.output.message(
            pformat(dict(self.epsilons), width=self.output.width, sort_dicts=True, compact=False),
            indent=1,
        )
