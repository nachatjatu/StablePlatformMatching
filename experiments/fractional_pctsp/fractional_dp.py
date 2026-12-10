"""
Prize-collecting TSP on the instance tree by dynamic programming, with whole or fractional farmers.

Reuses the solver's DP (`DynamicTSPSolver` / `PrizeMatrix` merge kernel, 0.1 t grid) and changes
only the seeding of the table:
    whole       farmer f's prize sits at its full scaled quantity Q_f:     best[node, Q_f] = w_f
    fractional  every level 1..Q_f, at a proportional prize:               best[node, a] = w_f a / Q_f
Table size and complexity are unchanged, O(|V| K^2) with K in 0.1 t units.

With linear prizes the best fractional route has at most one partial farmer, which fills the
remaining capacity (a multiple of 0.1 t), so the grid is exact for the optimum.

Values exclude the truck fixed cost F (route objective = value - F), as in the solver's DP.
The solver in src/ is not modified.
"""

from __future__ import annotations

import numpy as np

from stable_platform_matchings.optimization.solvers import dynamic_solvers as ds


class TreeDP:
    CANDIDATES = 15     # root states backtracked per call (the solver's CANDIDATE_POOL_SIZE)

    def __init__(self, instance):
        self.instance = instance
        self.pm = ds.DynamicTSPSolver(instance).prize_matrix
        self.pm._init_fast_tables()
        self.q_scaled = np.array(self.pm.quantity_by_farmer_idx, dtype=np.int64)
        self.kernel = ds._dp_merges_compiled or ds._dp_merges_python

    def solve(self, prizes, fractional: bool, unique_sets: bool = False, fixed=None):
        """Best nonempty routes, best first, as (route, value) with route a sorted list of
        (farmer index, scaled amount) and value = sum of collected prizes - tour cost.

        fixed: optional per-farmer charge paid once if any of the farmer is collected, e.g. the
        full ambiguity-budget price eta * w_f of a farmer outside the historical set. Farmer f
        then earns prizes[f] * a / Q_f - fixed[f] at load a >= 1.

        unique_sets: keep only the best route per farmer set. In fractional mode the raw
        candidates are mostly one farmer set at decreasing loads of its partial farmer; those
        are dominated (convex combinations of the best one and its subsets), so they add no
        useful cut. The best route per set is a vertex: at most one partial farmer, which then
        fills the truck."""
        pm, q1 = self.pm, self.pm.q_max + 1
        prizes = np.asarray(prizes, dtype=float)
        fixed = np.zeros_like(prizes) if fixed is None else np.asarray(fixed, dtype=float)
        best = np.full((pm.best_prizes.shape[0], q1), -np.inf) # -infty on blank array entries
        best[:, 0] = 0.0
        for f, node in enumerate(pm._farmer_nodes):
            Q = self.q_scaled[f]
            # if fractional, seed each farmer node with fractional prize
            if fractional:
                best[node, 1:Q + 1] = prizes[f] * np.arange(1, Q + 1) / Q - fixed[f]
            else:
                # otherwise give it the full prize
                best[node, Q] = prizes[f] - fixed[f]
        nonempty = pm._has_farmer.copy()
        n_m = len(pm._merge_plan)
        table = np.zeros((n_m, q1), dtype=np.int64)
        did = np.zeros(n_m, dtype=np.bool_)
        self.kernel(best, pm._plan_child, pm._plan_parent, pm._plan_cost, nonempty, table, did)
        choices = [table[m] if did[m] else None for m in range(n_m)]

        root = pm.root_node_idx
        qs = [q for q in range(1, q1) if best[root, q] > -np.inf]
        qs = sorted(qs, key=lambda q: best[root, q], reverse=True)[:self.CANDIDATES]
        out = []
        for q in qs:
            # backtrack: walk the merges top-down, splitting each parent's load with its child
            load = {root: q}
            for (child, parent, _), choice in zip(reversed(pm._merge_plan), reversed(choices)):
                if choice is None:
                    continue
                pq = load.get(parent, 0)
                if pq == 0:
                    continue
                cq = int(choice[pq])
                if cq > 0:
                    load[child] = cq
                    load[parent] = pq - cq
            route = []
            for node, nq in load.items():
                if nq == 0:
                    continue
                f = pm._farmer_at_node[node]
                if f < 0 or nq > self.q_scaled[f] or (not fractional and nq != self.q_scaled[f]):
                    raise RuntimeError("inconsistent back-pointers")
                route.append((int(f), int(nq)))
            out.append((sorted(route), float(best[root, q])))
        if unique_sets:  # out is sorted best first, so the first route per set is its best
            seen: set[frozenset] = set()
            kept = []
            for route, value in out:
                key = frozenset(f for f, _ in route)
                if key not in seen:
                    seen.add(key)
                    kept.append((route, value))
            out = kept
        return out
