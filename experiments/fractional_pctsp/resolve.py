"""
Full platform re-solve (paper_bnb) with whole vs fractional deviations, DP and MIP oracles.

Modes (one Optimizer per instance, so the VRPs are solved once):
    stock       the library's oracle (DynamicTSPSolver), unchanged
    dp_whole    TreeDP, whole farmers           (must reproduce stock Pi*)
    dp_frac     TreeDP, fractional farmers, best route per farmer set
    mip_whole   TreePCTSP MIP, binary x         (must reproduce stock Pi*)
    mip_frac    TreePCTSP MIP, continuous x

A fractional deviation takes share s_f of farmer f: it collects s_f q_f tons, pays s_f times the
farmer's payment, and uses s_f q_f of the ambiguity budget if f is outside the historical set.
Only `_separate_stability_cuts` and `_add_stability_cuts_for_route` are overridden (paper_bnb uses
the primal LP only). The library in src/ is not modified.

Output: output/resolve.csv, one row per (instance, scenario, mode).
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

import gurobipy as gp
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "case_study"))
import run_case_study as cs  # noqa: E402
import build_instances  # noqa: E402
from fractional_dp import TreeDP  # noqa: E402
from pctsp_mip import TreePCTSP  # noqa: E402
from stable_platform_matchings import Optimizer  # noqa: E402
from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams  # noqa: E402
import stable_platform_matchings.experiments.utils as utils  # noqa: E402

TOP_N = 5     # DP routes per oracle call (the stock oracle's TOP_N); the MIP returns one
# *_frac   : (a) ambiguity budget charged pro rata, eta * w_f * share
# *_frac_b : (b) ambiguity budget charged in full, eta * w_f, for any positive share of a farmer
#            outside the historical set (u binary: f must switch to supplying t at all)
MODES = ["stock", "dp_whole", "dp_frac", "mip_whole", "mip_frac", "dp_frac_b", "mip_frac_b"]
OUT = HERE / "output" / "resolve.csv"


class FractionalRoute:
    """Duck-types Route for the primal cuts: farmers, shares, total_quantity, cost (incl. F), value."""

    def __init__(self, instance, shares: dict[int, float], cost: float, key):
        self.farmers = [instance.farmers[i] for i in sorted(shares)]
        self.shares = {instance.farmers[i].id: s for i, s in shares.items()}
        self.total_quantity = sum(f.quantity * self.shares[f.id] for f in self.farmers)
        self.cost = cost
        self.value = self.total_quantity * instance.fruit_price_per_ton - cost
        self.is_feasible = self.total_quantity <= instance.truck_capacity_tons + 1e-9
        self.key = key


class FractionalOptimizer(Optimizer):
    def __init__(self, instance, **kw):
        super().__init__(instance, **kw)
        self.mode = "stock"
        self.dp = TreeDP(instance)
        self.mips = {"whole": TreePCTSP(instance, fractional=False),
                     "frac": TreePCTSP(instance, fractional=True),
                     "frac_b": TreePCTSP(instance, fractional=True, fixed_charges=True)}
        self._q = np.array([f.quantity for f in instance.farmers])
        self._ids = [f.id for f in instance.farmers]
        self._pos = {i: j for j, i in enumerate(self._ids)}
        self._cost_cache: dict[frozenset, float] = {}
        self.n_partial_cuts = 0
        self.oracle_seconds = 0.0

    def _cost(self, idx: frozenset) -> float:
        c = self._cost_cache.get(idx)
        if c is None:
            c = self.instance.calculate_tree_path(sorted(self._ids[i] for i in idx)).cost
            self._cost_cache[idx] = c
        return c

    def _make_route(self, shares: dict[int, float], fractional: bool) -> FractionalRoute:
        if fractional:
            key = frozenset((self._ids[i], round(s * self._q[i], 6)) for i, s in shares.items())
            if all(s >= 1 - 1e-9 for s in shares.values()):   # whole route: same key as stock
                key = frozenset(self._ids[i] for i in shares)
        else:
            key = frozenset(self._ids[i] for i in shares)
        return FractionalRoute(self.instance, shares, self._cost(frozenset(shares)), key)

    def _oracle(self, prizes: np.ndarray, fixed) -> list[FractionalRoute]:
        kind = self.mode.split("_", 1)[1]          # whole, frac or frac_b
        fractional = kind != "whole"
        if self.mode.startswith("dp"):
            out = self.dp.solve(prizes, fractional=fractional, unique_sets=fractional,
                                fixed=fixed)[:TOP_N]
            qs = self.dp.q_scaled
            return [self._make_route({f: a / qs[f] for f, a in r}, fractional) for r, _ in out]
        res = self.mips[kind].solve(prizes, fixed=fixed)
        return [self._make_route(res.shares, fractional)] if res.shares else []

    def _separate_stability_cuts(self, pm) -> int:
        if self.mode == "stock":
            return super()._separate_stability_cuts(pm)
        start_cb = time.perf_counter()
        eta_val = pm.model.getAttr("X", pm.eta)
        kappa_val = pm.model.getAttr("X", pm.kappa)
        pay = pm.model.getAttr("X", pm.farmer_payment)
        pay_arr = np.array([pay[i] for i in self._ids])
        p = self.instance.fruit_price_per_ton
        new = {}
        for t in self.instance.intermediaries:
            for k, hist_set in enumerate(self.active_hist_sets[t.id]):
                out = np.array([i not in hist_set for i in self._ids])
                budget = eta_val[t.id] * self._q * out     # eta * w_f for f outside H_k
                if self.mode.endswith("_b"):               # (b): charged once per farmer
                    prizes, fixed = self._q * p - pay_arr, budget
                else:                                      # whole / (a): charged pro rata
                    prizes, fixed = self._q * p - pay_arr - budget, None
                t0 = time.perf_counter()
                routes = self._oracle(prizes, fixed)
                dt = time.perf_counter() - t0
                self.state.time_usage["tsp"] += dt
                self.oracle_seconds += dt
                for route in routes:
                    obj = sum(prizes[self._pos[f.id]] * route.shares[f.id]
                              for f in route.farmers) - route.cost
                    if fixed is not None:
                        obj -= sum(fixed[self._pos[f.id]] for f in route.farmers)
                    if (obj - kappa_val[t.id, k] - self.het_costs[t.id] > self.tol.cut
                            and route.key not in new
                            and route.key not in self.state.route_by_farmer_ids_set):
                        t1 = time.perf_counter()
                        pm.route_cuts[route.key] = (route, self._add_stability_cuts_for_route(
                            pm.model, pm.eta, pm.kappa, pm.farmer_payment, route))
                        self.state.time_usage["adding_constraints_found"] += time.perf_counter() - t1
                        new[route.key] = route
                        self.n_partial_cuts += any(s < 1 - 1e-9 for s in route.shares.values())
        self.state.route_by_farmer_ids_set.update(new)
        self.state.time_usage["callback"] += time.perf_counter() - start_cb
        return len(new)

    def _add_stability_cuts_for_route(self, model, eta, kappa, farmer_payment_vars, route):
        shares = getattr(route, "shares", None)
        if shares is None:
            return super()._add_stability_cuts_for_route(model, eta, kappa, farmer_payment_vars, route)
        cuts = {}
        payments = gp.quicksum(shares[f.id] * farmer_payment_vars[f.id] for f in route.farmers)
        for t in self.instance.intermediaries:
            for k, hist_set in enumerate(self.active_hist_sets[t.id]):
                # (b): a farmer outside H_k uses its full weight w_f = q_f, whatever the share
                budget_share = (lambda f: 1.0) if self.mode.endswith("_b") else (lambda f: shares[f.id])
                out_tons = sum(f.quantity * budget_share(f) for f in route.farmers
                               if f.id not in hist_set)
                cuts[t.id, k] = model.addConstr(
                    route.value - self.het_costs[t.id] - payments - eta[t.id] * out_tons
                    - kappa[t.id, k] <= 0)
        return cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indices", type=int, nargs="+", help="instance indices in sorted order")
    ap.add_argument("--scenarios", type=int, nargs="+", default=None,
                    help="scenario indices into run_case_study.SCENARIOS (default: a spread of 8)")
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    scen_idx = args.scenarios or list(np.linspace(0, len(cs.SCENARIOS) - 1, 8).round().astype(int))

    paths = sorted((REPO / cs.INSTANCE_DIR).glob("c*_d*.yaml"))
    with (REPO / cs.GRAPH_PATH).open("rb") as fh:
        road_graph = RoadGraph(pickle.load(fh))
    out_path = args.out
    out_path.parent.mkdir(exist_ok=True)
    new_file = not out_path.exists()
    with out_path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["instance", "n_farmers", "eps_bar", "kappa_dev", "kappa_cost", "mode",
                        "profit", "time", "oracle_calls", "routes", "partial_routes",
                        "t_tsp", "t_solving", "status", "matched"])
        for idx in args.indices:
            path = paths[idx]
            instance, prov = cs.load_instance(path, road_graph)
            n = {t: float(q) for t, q in status_quo_quantities_for_method(instance, cs.HIST_SET_METHOD).items()}
            sigma = build_instances.fixed_costs(instance, prov)
            F = instance.truck_fixed_cost
            seed = int(np.random.SeedSequence([build_instances.MASTER_SEED, 1, idx])
                       .generate_state(1, dtype=np.uint32)[0])
            t0 = time.perf_counter()
            opt = FractionalOptimizer(instance, params=OptimizerParams(
                het_costs={t: s - F for t, s in sigma.items()}, backend="gurobi",
                vrp_mode=cs.VRP_MODE, vrp_time_limit_seconds=cs.VRP_TIME_LIMIT_SECONDS,
                vrp_mip_gap=cs.VRP_MIP_GAP, threads=utils.get_solver_threads(), verbose=False))
            print(f"{path.stem}: {len(instance.farmers)} farmers, setup {time.perf_counter() - t0:.1f}s",
                  flush=True)
            for si in scen_idx:
                eps_bar, kappa_dev, kappa_cost = cs.SCENARIOS[si]
                eps, _, _ = cs.ambiguity_levels(n, eps_bar, kappa_dev)
                sig = cs.spread_costs(sigma, kappa_cost)
                opt.set_het_costs({t: s - F for t, s in sig.items()})
                for mode in args.modes:
                    opt.mode, opt.n_partial_cuts = mode, 0
                    t0 = time.perf_counter()
                    res = opt.solve(cs.options("paper_bnb", seed), epsilons=eps)
                    dt = time.perf_counter() - t0
                    pr = res.platform_solve_result.primary_result
                    routes = opt.state.route_by_farmer_ids_set
                    partial = sum(1 for r in routes.values()
                                  if any(s < 1 - 1e-9 for s in getattr(r, "shares", {}).values()))
                    tu = res.time_usage
                    w.writerow([path.stem, len(instance.farmers), eps_bar, kappa_dev, kappa_cost, mode,
                                f"{pr.platform_profit:.4f}", f"{dt:.3f}", res.total_oracle_calls,
                                len(routes), partial, f"{tu.get('tsp', 0):.3f}",
                                f"{tu.get('solving', 0):.3f}", res.termination,
                                " ".join(sorted(pr.selected_intermediaries or []))])
                    fh.flush()
                    print(f"  {si:3d} {mode:9s} Pi={pr.platform_profit:14.2f} t={dt:7.2f}s "
                          f"routes={len(routes):5d} partial={partial:4d}", flush=True)
            for m in opt.mips.values():
                m.close()


if __name__ == "__main__":
    main()
