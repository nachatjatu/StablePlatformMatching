import gurobipy as gp

from ...domain.instance import Instance
from ...domain.matching import Matching


class GurobiVRPSolver:
    """Gurobi-based solver for the vehicle routing problem (VRP).

    This formulation selects a set of farmers for each truck (int)
    respecting capacity and attempts to minimize total routing and fixed costs.
    It also handles lower- and upper-bounds on the number of vehicles.

    Attributes:
        instance (Instance): the current platform instance.
    """

    OBJ_TOL = 1.0
    OBJ_REL_TOL = 1e-6
    SEL_TOL = 0.5
    # broken-relationships cap: slack on "kept >= min_kept" (in farmers or tons), so a cap equal to
    # a float sum of tons (e.g. share 0: every ton kept) is not lost to rounding
    KEPT_TOL = 1e-6

    def __init__(self, instance: Instance, verbose: bool = False) -> None:
        """
        Initialize a VRP solver for the given platform instance.

        Args:
            instance (Instance): the current platform instance.
            verbose (bool, optional): print Gurobi's MIP log. Defaults to False. The log
                does not affect the solve; solves that are not proven optimal are always
                reported, and every solve is recorded in `solve_log`.
        """
        self.instance = instance
        self.verbose = verbose
        # one diagnostics record per solve: status, achieved gap, bound, runtime, and the
        # solution's routes (farmer ids, tons, cost per truck)
        self.solve_log: list[dict[str, object]] = []

    def solve(
        self,
        n_vehicles_lower_bound: int,
        n_vehicles_upper_bound: int,
        threads: int,
        time_limit_seconds: int | float = 4 * 60 * 60,
        mip_gap: float = 1e-4,
        allow_infeasible: bool = False,
        allow_no_solution: bool = False,
        start: list[list[str]] | None = None,
    ) -> Matching | None:
        """
        Solve the VRP with a bound on number of vehicles.

        Args:
            n_vehicles_lower_bound (int): minimum number of trucks to use.
            n_vehicles_upper_bound (int): maximum number of trucks available.
            time_limit_seconds (int, optional): time limit for VRP solver.
                defaults to 4 hours.
            mip_gap (float, optional): relative MIP optimality gap (Gurobi's MIPGap).
                defaults to 1e-4, Gurobi's default.
            allow_infeasible (bool, optional): return None instead of raising when the
                model is proven infeasible (no fleet in the bounds can carry every farmer).
            allow_no_solution (bool, optional): also return None when the time limit ends
                before any feasible solution is found (feasibility unknown); the log entry
                records it as no_solution_within_limit.
            start (list[list[str]], optional): a feasible solution to start from, one list
                of farmer IDs per truck (e.g. from `pack`); trucks beyond its length start
                unused. Any split of the farmers into loads within the truck capacity is
                feasible: a truck's route is the tree path to its farmers.

        Raises:
            RuntimeError: graph tree not initialized.
            RuntimeError: VRP optimization produced no solution.
            ValueError: objective mismatch.

        Returns:
            Matching | None: a Matching object describing the chosen routes; None if the
                model is infeasible and `allow_infeasible`.
        """
        if self.instance.tree is None:
            raise RuntimeError("graph tree not initialized.")

        # Gurobi params
        model = gp.Model("VRP")
        model.setParam("OutputFlag", int(self.verbose))
        model.setParam("Threads", threads)
        model.setParam("TimeLimit", time_limit_seconds)
        model.setParam("MIPGap", mip_gap)

        # add binary variables for each farmer and intermediary
        farmer_ids = [farmer.id for farmer in self.instance.farmers]
        intermediary_ids = list(range(n_vehicles_upper_bound))

        # add binary variables for each truck and each farmer
        matching_vars = model.addVars(
            intermediary_ids, farmer_ids, vtype=gp.GRB.BINARY, name="visit"
        )

        # add continuous variables for each edge in the tree and each intermediary
        edge_vars = model.addVars(
            intermediary_ids,
            list(range(len(self.instance.tree_edges))),
            vtype=gp.GRB.CONTINUOUS,
            lb=0.0,
            ub=1.0,
            name="edge",
        )
        edge_to_index = {edge: index for index, edge in enumerate(self.instance.tree_edges)}

        # add continuous variables for each used intermediary
        used = model.addVars(
            intermediary_ids, vtype=gp.GRB.CONTINUOUS, lb=0.0, ub=1.0, name="int_used"
        )

        # make sure that all edges of a node are transversed
        for intermediary_id in intermediary_ids:
            for farmer in self.instance.farmers:
                for edge in self.instance.root_edges[farmer.id]:
                    model.addConstr(
                        edge_vars[intermediary_id, edge_to_index[edge]]
                        >= matching_vars[intermediary_id, farmer.id]
                    )

        # make sure that if a truck picks up a farmer, then it is used
        for intermediary_id in intermediary_ids:
            model.addConstrs(
                (
                    used[intermediary_id] >= matching_vars[intermediary_id, farmer_id]
                    for farmer_id in farmer_ids
                ),
                f"used_lower_{intermediary_id}",
            )

        # make sure that if a truck is used, then it picks up at least one farmer
        for intermediary_id in intermediary_ids:
            model.addConstr(
                gp.quicksum(
                    matching_vars[intermediary_id, farmer_id]
                    for farmer_id in self.instance.farmer_by_id
                )
                >= used[intermediary_id],
                f"used_upper_{intermediary_id}",
            )

        # make sure that at least n_vehicles_lower_bound trucks are used
        model.addConstr(
            gp.quicksum(used[intermediary_id] for intermediary_id in intermediary_ids)
            >= n_vehicles_lower_bound,
            "num_vehicles",
        )

        # make sure that each farmer is picked up by exactly one truck
        model.addConstrs(
            (
                gp.quicksum(
                    matching_vars[intermediary_id, farmer_id]
                    for intermediary_id in intermediary_ids
                )
                == 1
                for farmer_id in self.instance.farmer_by_id
            ),
            "one_truck",
        )

        # add capacity constraint for each truck
        for intermediary_id in intermediary_ids:
            model.addConstr(
                gp.quicksum(
                    matching_vars[intermediary_id, farmer.id] * farmer.quantity
                    for farmer in self.instance.farmers
                )
                <= self.instance.truck_capacity_tons,
                "capacity",
            )

        # add an ordering of used trucks to break symmetry
        for intermediary_id in intermediary_ids[1:]:
            model.addConstr(
                used[intermediary_id] <= used[intermediary_id - 1], f"order_{intermediary_id}"
            )

        if start is not None:  # MIP start: visits, used trucks and the tree edges each route needs
            if len(start) > n_vehicles_upper_bound or len(start) < n_vehicles_lower_bound:
                raise ValueError(f"start has {len(start)} trucks, bounds {n_vehicles_lower_bound}-{n_vehicles_upper_bound}")
            model.update()
            truck_of = {f: j for j, group in enumerate(start) for f in group}
            if sorted(truck_of) != sorted(farmer_ids) or sum(map(len, start)) != len(farmer_ids):
                raise ValueError("start must assign every farmer to exactly one truck")
            for j in intermediary_ids:
                group = start[j] if j < len(start) else []
                used[j].Start = 1.0 if group else 0.0
                needed = {edge_to_index[e] for f in group for e in self.instance.root_edges[f]}
                for e in range(len(self.instance.tree_edges)):
                    edge_vars[j, e].Start = 1.0 if e in needed else 0.0
            for (j, f), var in matching_vars.items():
                var.Start = 1.0 if truck_of[f] == j else 0.0

        # objective: minimize the total cost
        edge_costs = gp.quicksum(
            2
            * edge_vars[intermediary_id, edge_index]
            * self.instance.tree[edge[0]][edge[1]]["weight"]
            * self.instance.truck_cost_per_m
            for intermediary_id in intermediary_ids
            for edge_index, edge in enumerate(self.instance.tree_edges)
        )

        truck_costs = gp.quicksum(
            used[intermediary_id] * self.instance.truck_fixed_cost
            for intermediary_id in intermediary_ids
        )

        model.setObjective(edge_costs + truck_costs, gp.GRB.MINIMIZE)

        model.optimize()

        no_solution = model.Status == gp.GRB.TIME_LIMIT and model.SolCount == 0
        if (allow_infeasible and model.Status == gp.GRB.INFEASIBLE) or (allow_no_solution and no_solution):
            self.solve_log.append({
                "n_vehicles_lower_bound": n_vehicles_lower_bound,
                "n_vehicles_upper_bound": n_vehicles_upper_bound,
                "status": int(model.Status),
                "proven_optimal": False,
                "objective": None,
                "runtime_seconds": model.Runtime,
            } | ({"no_solution_within_limit": True} if no_solution else {})
              | ({"mip_start": True} if start is not None else {}))
            return None
        self._require_solution(model, "VRP")

        total_cost = model.ObjVal

        # record diagnostics; a time-limited solve returns its incumbent, so flag it
        proven_optimal = model.Status == gp.GRB.OPTIMAL
        self.solve_log.append({
            "n_vehicles_lower_bound": n_vehicles_lower_bound,
            "n_vehicles_upper_bound": n_vehicles_upper_bound,
            "status": int(model.Status),
            "proven_optimal": proven_optimal,
            "objective": total_cost,
            "best_bound": model.ObjBound,
            "achieved_mip_gap": model.MIPGap,
            "mip_gap_tolerance": mip_gap,
            "time_limit_seconds": time_limit_seconds,
            "runtime_seconds": model.Runtime,
        } | ({"mip_start": True} if start is not None else {}))
        if not proven_optimal:
            print(
                f"WARNING: VRP ({n_vehicles_lower_bound}-{n_vehicles_upper_bound} trucks) "
                f"not proven optimal (status={model.Status}, gap={model.MIPGap:.4%}); "
                "using incumbent."
            )

        # extract the matching
        routes = []
        for intermediary_id in intermediary_ids:
            selected_farmers = [
                farmer.id
                for farmer in self.instance.farmers
                if matching_vars[intermediary_id, farmer.id].X > GurobiVRPSolver.SEL_TOL
            ]

            if len(selected_farmers) > 0:
                route = self.instance.calculate_tree_path(selected_farmers)
                routes.append(route)

        matching = Matching(self.instance, routes)
        alt_cost = matching.cost
        # keep the solution with its diagnostics: when the solve is time-limited (not proven
        # optimal) these are the incumbent routes every routing cost is computed from
        self.solve_log[-1]["routes"] = [
            {"farmers": [farmer.id for farmer in route.farmers],
             "tons": float(route.total_quantity), "cost": float(route.cost)}
            for route in routes
        ]

        # check that the objective matches the cost of the extracted routes
        # Gurobi's integrality tolerance (1e-5) times large coefficients (e.g. the truck
        # fixed cost) can shift ObjVal by a few dollars, so allow a small relative slack
        tolerance = max(GurobiVRPSolver.OBJ_TOL, GurobiVRPSolver.OBJ_REL_TOL * abs(alt_cost))
        if abs(total_cost - alt_cost) > tolerance:
            raise ValueError(f"Objective mismatch: {total_cost} != {alt_cost}")

        return matching

    def pack(self, n_trucks: int, threads: int, time_limit_seconds: int | float) -> dict[str, object]:
        """
        Split the farmers into exactly `n_trucks` nonempty loads of at most the truck capacity,
        ignoring routes (bin packing). A packing is a feasible VRP solution for `n_trucks`
        trucks, so it serves as the VRP's MIP start; a proof that none exists proves the VRP
        with `n_trucks` trucks infeasible.

        Returns:
            dict: status ("found", "infeasible" or "unknown": no packing and no proof within
                the time limit), groups (one list of farmer IDs per truck, or None) and
                runtime_seconds.
        """
        model = gp.Model("packing")
        model.setParam("OutputFlag", int(self.verbose))
        model.setParam("Threads", threads)
        model.setParam("TimeLimit", time_limit_seconds)
        farmers = self.instance.farmers
        quantity = {f.id: f.quantity for f in farmers}
        trucks = list(range(n_trucks))
        x = model.addVars(trucks, list(quantity), vtype=gp.GRB.BINARY)
        model.addConstrs(x.sum("*", fid) == 1 for fid in quantity)
        model.addConstrs(gp.quicksum(q * x[j, fid] for fid, q in quantity.items())
                         <= self.instance.truck_capacity_tons for j in trucks)
        model.addConstrs(x.sum(j, "*") >= 1 for j in trucks)
        model.optimize()
        if model.SolCount > 0:
            groups = [[f.id for f in farmers if x[j, f.id].X > GurobiVRPSolver.SEL_TOL] for j in trucks]
            status = "found"
        else:
            groups, status = None, "infeasible" if model.Status == gp.GRB.INFEASIBLE else "unknown"
        return {"status": status, "groups": groups, "runtime_seconds": model.Runtime}

    def solve_named(
        self,
        named_costs: dict[str, float],
        pool_costs: list[tuple[str, float]],
        forced: set[str],
        home: dict[str, str],
        min_kept: float,
        threads: int,
        time_limit_seconds: int | float = 4 * 60 * 60,
        mip_gap: float = 1e-4,
        weights: dict[str, float] | None = None,
    ) -> dict[str, object] | None:
        """
        Choose the matched trucks and their routes together, with at least `min_kept`
        farmers picked up by their own status-quo truck (the broken-relationships cap).
        With `weights` (farmer id -> weight, e.g. tons) the cap counts sum of weights kept
        instead of farmers kept; min_kept is then in the same unit. A slack of KEPT_TOL applies.

        Vehicles of two kinds share the farmers:
            named   one slot per truck in `named_costs` (trucks that can keep a farmer, and
                    the forced ones); a farmer f is kept iff the slot of home[f] carries it.
            pool    anonymous slots for trucks that cannot keep anyone: slot j costs
                    pool_costs[j][1] (sorted ascending) and is used only if slot j - 1 is
                    (exact: any optimal solution using m pool trucks can use the m cheapest).
        A used slot pays the truck fixed cost F plus its own cost (sigma_t - prize_t in the
        oracle, 0 when the set is fixed); trucks in `forced` must be used.

        The routing part of the objective is the plain VRP's (tree edges and F per truck),
        so with min_kept = 0 the routing cost of a set equals the anonymous VRP's.

        Returns:
            dict | None: None if no solution meets the cap and the forced set; otherwise
                trucks (matched ids), routes {truck id: Route}, routing_cost (edges + F per
                truck: the analogue of C(k)), objective (routing_cost + the slot costs),
                bound (proven lower bound on the objective), proven_optimal.
        """
        if self.instance.tree is None:
            raise RuntimeError("graph tree not initialized.")
        if sorted(cost for _, cost in pool_costs) != [cost for _, cost in pool_costs]:
            raise ValueError("pool_costs must be sorted ascending")
        if not forced <= set(named_costs):
            raise ValueError("forced trucks must be named")

        model = gp.Model("VRP_named")
        model.setParam("OutputFlag", int(self.verbose))
        model.setParam("Threads", threads)
        model.setParam("TimeLimit", time_limit_seconds)
        model.setParam("MIPGap", mip_gap)

        farmer_ids = [farmer.id for farmer in self.instance.farmers]
        # slots are integers (Gurobi flattens tuple keys): named trucks first, then the pool
        named = list(named_costs)
        slot_truck = named + [t for t, _ in pool_costs]
        slot_cost = [named_costs[t] for t in named] + [cost for _, cost in pool_costs]
        slots = list(range(len(slot_truck)))
        named_slot = {t: i for i, t in enumerate(named)}
        pool_slot = [len(named) + j for j in range(len(pool_costs))]

        # x[s, f] is whether truck named s visits farmer f
        x = model.addVars(slots, farmer_ids, vtype=gp.GRB.BINARY, name="visit")
        n_edges = len(self.instance.tree_edges)
        edge_vars = model.addVars(slots, range(n_edges), lb=0.0, ub=1.0, name="edge")
        edge_to_index = {edge: index for index, edge in enumerate(self.instance.tree_edges)}
        used = model.addVars(slots, lb=0.0, ub=1.0, name="used")

        for s in slots:
            for farmer in self.instance.farmers:
                for edge in self.instance.root_edges[farmer.id]:
                    # truck s can use edge only if s picks up from that farmer
                    model.addConstr(edge_vars[s, edge_to_index[edge]] >= x[s, farmer.id])
                # if s is not used then s cannot pick up
                model.addConstr(used[s] >= x[s, farmer.id])
            # a used truck picks up someone (so used is integral given x)
            model.addConstr(gp.quicksum(x[s, f] for f in farmer_ids) >= used[s])
            # truck s must respect its own capacity
            model.addConstr(
                gp.quicksum(x[s, farmer.id] * farmer.quantity for farmer in self.instance.farmers)
                <= self.instance.truck_capacity_tons
            )
        # each farmer's fruit must be picked up
        model.addConstrs(gp.quicksum(x[s, f] for s in slots) == 1 for f in farmer_ids)

        # force certain intermediaries to be used
        for t in forced:
            model.addConstr(used[named_slot[t]] == 1)

        # pooled trucks are those not observed but still participate -> sqq = 0
        # trick: no names needed, they are otherwise interchangeable
        # so Gurobi might as well just use the cheapest pooled trucks
        # use truck j only if j - 1 is used
        for j in range(1, len(pool_costs)):
            model.addConstr(used[pool_slot[j]] <= used[pool_slot[j - 1]])

        # the cap: farmers (or their weights) carried by their own truck's slot
        w = {f: 1.0 for f in farmer_ids} if weights is None else weights
        kept = gp.quicksum(w[f] * x[named_slot[home[f]], f] for f in farmer_ids
                           if home[f] in named_slot)
        model.addConstr(kept >= min_kept - GurobiVRPSolver.KEPT_TOL, "kept")

        edge_costs = gp.quicksum(
            2 * edge_vars[s, e] * self.instance.tree[edge[0]][edge[1]]["weight"]
            * self.instance.truck_cost_per_m
            for s in slots for e, edge in enumerate(self.instance.tree_edges)
        )
        truck_costs = gp.quicksum(used[s] * (self.instance.truck_fixed_cost + slot_cost[s])
                                  for s in slots)
        model.setObjective(edge_costs + truck_costs, gp.GRB.MINIMIZE)
        model.optimize()

        record = {"kind": "named", "n_named": len(named), "n_pool": len(pool_costs),
                  "n_forced": len(forced), "min_kept": min_kept,
                  "weighted": weights is not None, "status": int(model.Status),
                  "runtime_seconds": model.Runtime, "time_limit_seconds": time_limit_seconds,
                  "mip_gap_tolerance": mip_gap}
        if model.Status == gp.GRB.INFEASIBLE:
            # proven infeasible is an exact answer (e.g. a branch forcing in a truck the cap rules
            # out), so it counts as proven: run_case_study's vrp_all_proven_optimal reads this flag
            self.solve_log.append(record | {"proven_optimal": True, "infeasible": True, "objective": None})
            return None
        self._require_solution(model, "Named VRP")
        proven_optimal = model.Status == gp.GRB.OPTIMAL
        record.update(proven_optimal=proven_optimal, objective=model.ObjVal,
                      best_bound=model.ObjBound, achieved_mip_gap=model.MIPGap)
        self.solve_log.append(record)
        if not proven_optimal:
            print(f"WARNING: named VRP not proven optimal (status={model.Status}, "
                  f"gap={model.MIPGap:.4%}); using incumbent.")

        routes, slot_total = {}, 0.0
        for s in slots:
            farmers = [f for f in farmer_ids if x[s, f].X > GurobiVRPSolver.SEL_TOL]
            if not farmers:
                continue
            routes[slot_truck[s]] = self.instance.calculate_tree_path(farmers)
            slot_total += slot_cost[s]
        routing_cost = sum(route.cost for route in routes.values())
        objective = routing_cost + slot_total
        tolerance = max(GurobiVRPSolver.OBJ_TOL, GurobiVRPSolver.OBJ_REL_TOL * abs(objective))
        if abs(model.ObjVal - objective) > tolerance:
            raise ValueError(f"Objective mismatch: {model.ObjVal} != {objective}")
        n_kept = sum(w[f.id] for t, route in routes.items() for f in route.farmers
                     if home[f.id] == t)
        # rounding x to 0/1 can move a weighted sum by IntFeasTol x weights: check with 1e-4 of the total
        if n_kept < min_kept - GurobiVRPSolver.KEPT_TOL - (0.0 if weights is None else 1e-4 * sum(w.values())):
            raise ValueError(f"Named VRP keeps {n_kept} < {min_kept} "
                             f"{'farmers' if weights is None else '(weighted)'}")
        record["routes"] = [{"truck": t, "farmers": [f.id for f in r.farmers],
                             "tons": float(r.total_quantity), "cost": float(r.cost)}
                            for t, r in routes.items()]
        return {"trucks": frozenset(routes), "routes": routes, "routing_cost": routing_cost,
                "objective": objective, "bound": min(model.ObjBound, objective),
                "proven_optimal": proven_optimal, "n_kept": n_kept}

    @staticmethod
    def _require_solution(model: gp.Model, context: str) -> None:
        if model.SolCount == 0:
            raise RuntimeError(f"{context} produced no feasible solution; status={model.Status}.")