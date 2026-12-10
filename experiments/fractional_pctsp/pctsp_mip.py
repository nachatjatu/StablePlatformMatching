"""
Prize-collecting TSP on the instance tree as a Gurobi MIP, with whole or fractional farmers.

The route oracle (12) on a tree: the truck leaves the mill, uses a subtree containing the mill, and
returns, so every used edge is traversed twice. Variables:

    y_v in {0,1}    edge (v, parent(v)) is used                    (non-root tree nodes v)
    x_f in [0,1]    share of farmer f's quantity collected        (binary if fractional=False)

    max  sum_f w_f x_f - sum_v 2 c_v y_v
    s.t. y_v <= y_parent(v)            used edges form a subtree containing the mill
         x_f <= y_node(f)              collect only at visited nodes
         sum_f q_f x_f <= K            truck capacity

The value excludes the truck fixed cost F (the DP's convention: route objective = value - F) and
allows the empty route (value 0). Prizes are linear in the share: a partial collection of farmer f
earns w_f x_f, i.e. revenue and payment pro rata.

Only nodes on a path from the mill to some farmer are modeled (other edges are never worth using).
The model is built once per instance; `solve(prizes)` only changes the objective, as in column
generation.
"""

from __future__ import annotations

from dataclasses import dataclass

import gurobipy as gp
import numpy as np


@dataclass
class PCTSPResult:
    value: float                  # sum_f w_f x_f - tour cost (excludes F); 0 for the empty route
    shares: dict[int, float]      # farmer index -> x_f, for x_f > 0
    tour_cost: float
    runtime: float
    node_count: float


class TreePCTSP:
    SHARE_TOL = 1e-9

    def __init__(self, instance, fractional: bool, threads: int = 1, mip_gap: float = 0.0,
                 fixed_charges: bool = False):
        """fixed_charges: add z_f in {0,1} (any of f collected; x_f <= z_f <= y_node(f)) so that
        `solve(prizes, fixed)` can charge fixed[f] once per collected farmer."""
        if instance.tree is None:
            raise RuntimeError("tree graph not initialized.")
        self.instance = instance
        self.fractional = fractional
        tree, mill = instance.tree, instance.mill.id
        parent = instance.child_to_parent
        farmers = instance.farmers
        self.q = np.array([f.quantity for f in farmers])

        # nodes on a mill->farmer path
        keep: set = set()
        for f in farmers:
            v = f.id
            while v != mill and v not in keep:
                keep.add(v)
                v = parent[v]
        self.nodes = sorted(keep, key=str)
        self.cost = {
            v: 2.0 * tree[v][parent[v]]["weight"] * instance.truck_cost_per_m for v in self.nodes
        }

        self.env = gp.Env(params={"OutputFlag": 0})
        m = gp.Model(env=self.env)
        m.Params.Threads = threads
        m.Params.MIPGap = mip_gap
        # default IntFeasTol (1e-5) lets y = 0.99999 undercount an edge's cost by ~0.1 Rp
        m.Params.IntFeasTol = 1e-9
        m.Params.FeasibilityTol = 1e-9
        # y in {0,1}; y = 1 if visit node in the walk
        self.y = {v: m.addVar(vtype=gp.GRB.BINARY, name=f"y[{v}]") for v in self.nodes}
        # x in [0,1] or {0,1}, x<=y is the share you pick up from the farmer
        vtype = gp.GRB.CONTINUOUS if fractional else gp.GRB.BINARY
        self.x = [m.addVar(lb=0.0, ub=1.0, vtype=vtype, name=f"x[{i}]") for i in range(len(farmers))]

        # constraint: y_v <= y_parent(v), can't use an edge unless you use edge above it
        for v in self.nodes:
            if parent[v] != mill:
                m.addConstr(self.y[v] <= self.y[parent[v]])
        # constraint: collect only where you go
        for i, f in enumerate(farmers):
            m.addConstr(self.x[i] <= self.y[f.id])
        # capacity constraint
        m.addConstr(gp.quicksum(self.q[i] * self.x[i] for i in range(len(farmers)))
                    <= instance.truck_capacity_tons)
        self.travel = gp.quicksum(self.cost[v] * self.y[v] for v in self.nodes)
        # z_f = 1 if any of farmer f is collected (only needed for fixed per-farmer charges)
        self.z = None
        if fixed_charges:
            self.z = [m.addVar(vtype=gp.GRB.BINARY, name=f"z[{i}]") for i in range(len(farmers))]
            for i, f in enumerate(farmers):
                m.addConstr(self.x[i] <= self.z[i])
                m.addConstr(self.z[i] <= self.y[f.id])
        self.model = m

    def solve(self, prizes, fixed=None) -> PCTSPResult:
        m = self.model
        # objective = total prize - per-farmer fixed charges - travel cost
        obj = gp.quicksum(float(w) * x for w, x in zip(prizes, self.x)) - self.travel
        if fixed is not None:
            if self.z is None:
                raise ValueError("fixed charges need TreePCTSP(..., fixed_charges=True)")
            obj -= gp.quicksum(float(c) * z for c, z in zip(fixed, self.z))
        m.setObjective(obj, gp.GRB.MAXIMIZE)
        m.optimize()
        if m.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"MIP status {m.Status}")
        # exact value of the returned route: edges rounded, shares clipped to [0,1] and capacity
        shares = {i: min(1.0, x.X) for i, x in enumerate(self.x) if x.X > self.SHARE_TOL}
        load = float(sum(self.q[i] * s for i, s in shares.items()))
        cap = self.instance.truck_capacity_tons
        if load > cap:
            scale = cap / load
            shares = {i: s * scale for i, s in shares.items()}
        parent, mill = self.instance.child_to_parent, self.instance.mill.id
        used: set = set()
        for i in shares:
            v = self.instance.farmers[i].id
            while v != mill and v not in used:
                used.add(v)
                v = parent[v]
        tour = sum(self.cost[v] for v in used)
        value = sum(float(prizes[i]) * s for i, s in shares.items()) - tour
        if fixed is not None:
            value -= sum(float(fixed[i]) for i in shares)
        return PCTSPResult(value=value, shares=shares, tour_cost=tour,
                           runtime=m.Runtime, node_count=m.NodeCount)

    def close(self):
        self.model.dispose()
        self.env.dispose()
