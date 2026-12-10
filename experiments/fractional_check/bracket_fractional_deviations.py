"""
Robustness check: would fractional collections in deviations change the case-study results?

For a saved case-study solution (the reference = max-intermediary-welfare optimum, whose farmer
payments and intermediary profits are stored), evaluate every intermediary's worst-case deviation
profit at those fixed payments three ways:

    dev_K      `Optimizer.worst_case_deviation`: whole farmers, capacity K (what the solver enforces)
    dev_whole  this script's evaluator in whole-farmer mode; must equal dev_K (consistency check)
    dev_frac   this script's evaluator in fractional mode: a deviating truck may collect any part
               of a farmer's quantity (on the 0.1 t grid), paying the same share of that farmer's
               platform payment (pro rata); capacity K holds on every route

The fractional evaluator is the solver's deviation LP (constraint 8 and the route cuts, same
historical sets, same tolerances) with the route oracle's DP seeded at every partial amount of each
farmer at a proportional prize. With linear prizes the best fractional route has at most one
partial farmer, which fills the remaining capacity, so the 0.1 t grid is exact for it.

Stability of the stored solution under fractional deviations:
    violation_t = max(0, dev_frac_t - profit_t)
For a matched intermediary, raising its payment by violation_t restores stability, so
    Pi* - sum_matched violation_t <= Pi*_fractional <= Pi*.
Unmatched intermediaries are paid 0 (pay_unmatched=False); a violation there would have to be fixed
through farmer payments, so it is reported separately.

Model version. The saved results predate commit 6cdedec (empty schedule, kappa >= -sigma_t), so
their solutions are stable under the old model (kappa unbounded below) but not always under the
corrected one. dev_whole_old / dev_frac_old use the old model and are the ones to compare with the
saved solutions; dev_K / dev_whole / dev_frac use the corrected model (current code).

The solver itself is not changed. The VRPs (needed only for the platform's own matching) are skipped.

Usage (repo root):
    python experiments/fractional_check/bracket_fractional_deviations.py --n-instances 30 --seed 0
Output: experiments/fractional_check/output/fractional.csv, one row per instance x scenario x
intermediary, appended as it runs; rerunning skips instances already in the file.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import gurobipy as gp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from stable_platform_matchings import Optimizer  # noqa: E402
from stable_platform_matchings.domain.instance import Instance  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams  # noqa: E402
from stable_platform_matchings.optimization.solvers import dynamic_solvers as ds  # noqa: E402

RESULTS = REPO / "results" / "case_study_12_cap_farmtree"
GRAPH_PATH = REPO / "data" / "graph_0-14960_00_new.pickle"
OUT = Path(__file__).resolve().parent / "output" / "fractional.csv"
FIELDS = ["instance", "eps_bar", "kappa_dev", "kappa_cost", "intermediary", "matched", "n", "eps", "sigma",
          "profit", "dev_K", "dev_whole", "dev_frac", "dev_whole_old", "dev_frac_old",
          "frac_routes_partial", "pi_star", "seconds"]
CANDIDATES = 15     # routes taken from the DP per oracle call (the solver's CANDIDATE_POOL_SIZE)
TOP_N = 5           # routes added per oracle call (the solver's TOP_N)
MAX_ROUNDS = 400


class DeviationOnlyOptimizer(Optimizer):
    """Optimizer without the VRP setup: only the deviation machinery is used here."""

    def _initialize_routing_cost_by_truck_count(self):
        return {}

    def _initialize_intermediary_set_to_cost(self):
        return {}


class DeviationEvaluator:
    """Worst-case deviation LP of one intermediary at fixed payments, whole or fractional farmers."""

    def __init__(self, opt: Optimizer):
        self.opt, self.instance = opt, opt.instance
        self.pm = opt.tsp_solver.prize_matrix
        if not hasattr(self.pm, "_merge_plan"):
            self.pm._init_fast_tables()
        self.farmers = self.instance.farmers
        self.q_scaled = np.array(self.pm.quantity_by_farmer_idx, dtype=np.int64)
        self.q_tons = np.array([f.quantity for f in self.farmers])
        self.price = self.instance.fruit_price_per_ton
        self.F = self.instance.truck_fixed_cost
        self._cost_cache: dict[frozenset, float] = {}

    # -- route oracle -------------------------------------------------------------------------
    def _dp(self, prizes: np.ndarray, fractional: bool):
        """Best routes as lists of (farmer_idx, scaled amount), with their DP objective."""
        pm, q1 = self.pm, self.pm.q_max + 1
        best = np.full((pm.best_prizes.shape[0], q1), -np.inf)
        best[:, 0] = 0.0
        for f, node in enumerate(pm._farmer_nodes):
            Q = self.q_scaled[f]
            if fractional:
                best[node, 1:Q + 1] = prizes[f] * np.arange(1, Q + 1) / Q
            else:
                best[node, Q] = prizes[f]
        nonempty = pm._has_farmer.copy()
        n_m = len(pm._merge_plan)
        table = np.zeros((n_m, q1), dtype=np.int64)
        did = np.zeros(n_m, dtype=np.bool_)
        kernel = ds._dp_merges_compiled or ds._dp_merges_python
        kernel(best, pm._plan_child, pm._plan_parent, pm._plan_cost, nonempty, table, did)
        choices = [table[m] if did[m] else None for m in range(n_m)]
        root = pm.root_node_idx
        qs = [q for q in range(1, q1) if best[root, q] > -np.inf]
        qs = sorted(qs, key=lambda q: best[root, q], reverse=True)[:CANDIDATES]
        out = []
        for q in qs:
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
        return out

    def _route_cost(self, farmer_idx: frozenset) -> float:
        c = self._cost_cache.get(farmer_idx)
        if c is None:
            c = self.instance.calculate_tree_path(sorted(self.farmers[f].id for f in farmer_idx)).cost
            self._cost_cache[farmer_idx] = c
        return c

    # -- deviation LP -------------------------------------------------------------------------
    def evaluate(self, t: str, payments: dict[str, float], eps: float, het: float,
                 hist_sets: list[frozenset[str]], fractional: bool, empty_schedule: bool = True):
        """empty_schedule=False is the model the saved case-study results were solved with
        (before commit 6cdedec): kappa unbounded below. Its LP can then be unbounded, which
        means a deviation profit of -inf (stability holds trivially)."""
        pay = np.array([payments[f.id] for f in self.farmers])
        ids = [f.id for f in self.farmers]
        sigma = het + self.F
        n_sets = len(hist_sets)
        out_masks = [np.array([fid not in H for fid in ids]) for H in hist_sets]
        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as m:
            m.setParam("Threads", 1)
            m.setParam("DualReductions", 0)
            eta = m.addVar(lb=0.0)
            kappa = m.addVars(n_sets, lb=-sigma if empty_schedule else -gp.GRB.INFINITY)
            m.setObjective(gp.quicksum(kappa[k] for k in range(n_sets)) / n_sets + eta * eps, gp.GRB.MINIMIZE)
            seen: set[tuple] = set()
            n_partial = [0]

            def add(route):
                key = tuple(route)
                if not route or key in seen:
                    return False
                seen.add(key)
                fidx = np.array([f for f, _ in route])
                x = np.array([a for _, a in route]) / self.q_scaled[fidx]        # share collected
                tons = x * self.q_tons[fidx]
                cost = self._route_cost(frozenset(int(f) for f in fidx))
                base = float((tons * self.price).sum() - cost - het - (x * pay[fidx]).sum())
                n_partial[0] += int((x < 1 - 1e-12).any())
                for k in range(n_sets):
                    out_t = float(tons[out_masks[k][fidx]].sum())
                    m.addConstr(base - eta * out_t - kappa[k] <= 0)
                return True

            def oracle(eta_v: float, k: int):
                prizes = self.q_tons * self.price - pay - eta_v * self.q_tons * out_masks[k]
                res = []
                for route, dp_obj in self._dp(prizes, fractional):
                    fidx = frozenset(f for f, _ in route)
                    obj = dp_obj - self.F   # DP value includes travel; objective = sum prizes - route cost
                    alt = sum(prizes[f] * a / self.q_scaled[f] for f, a in route) - self._route_cost(fidx)
                    if abs(obj - alt) > max(1e-4, 1e-9 * abs(obj)):
                        raise RuntimeError(f"objective mismatch {obj} vs {alt}")
                    res.append((route, obj))
                res.sort(key=lambda r: r[1], reverse=True)
                return res[:TOP_N]

            for k, H in enumerate(hist_sets):
                if H:
                    idx = sorted(ids.index(f) for f in H)
                    add([(f, int(self.q_scaled[f])) for f in idx])
                for route, _ in oracle(0.0, k):
                    add(route)
            for _ in range(MAX_ROUNDS):
                m.optimize()
                if m.Status == gp.GRB.UNBOUNDED:
                    return -math.inf, math.nan, n_partial[0]
                if m.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f"LP status {m.Status}")
                added = 0
                for k in range(n_sets):
                    for route, obj in oracle(eta.X, k):
                        if obj - kappa[k].X - het > self.opt.tol.cut and add(route):
                            added += 1
                if not added:
                    break
            else:
                raise RuntimeError("no convergence")
            return m.ObjVal, eta.X, n_partial[0]


def load_graph():
    with GRAPH_PATH.open("rb") as file:
        return RoadGraph(pickle.load(file))


def check_instance(job, instance_dir, road_graph, tree_terminals, writer, fh, scenarios):
    name = job["instance"]["name"]
    instance = Instance.from_yaml(instance_dir / f"{name}.yaml")
    instance.set_graph(road_graph, tree_terminals=tree_terminals)
    F = instance.truck_fixed_cost
    first = job["runs"][0]["intermediaries"]
    opt = DeviationOnlyOptimizer(instance=instance, params=OptimizerParams(
        het_costs={t: row["sigma"] - F for t, row in first.items()}, backend="gurobi",
        vrp_mode="exact", threads=1, verbose=False))
    opt._configure_hist_sets("instance_farmers")
    hist = {t: list(opt.active_hist_sets[t]) for t in opt.intermediary_ids}
    ev = DeviationEvaluator(opt)

    runs = job["runs"]
    if scenarios == "central":  # kappa_dev = kappa_cost = 1, all eps_bar
        runs = [r for r in runs if r["scenario"]["kappa_dev"] == 1.0 and r["scenario"]["kappa_cost"] == 1.0]
    for r in runs:
        if r.get("farmers") is None or r.get("max_intermediary_welfare") is None:
            continue
        s = r["scenario"]
        payments = {f: v["payment_reference"] for f, v in r["farmers"].items()}
        opt.het_costs = {t: row["sigma"] - F for t, row in r["intermediaries"].items()}
        matched = set(r["max_intermediary_welfare"]["matched"] or [])
        for t, row in r["intermediaries"].items():
            t0 = time.perf_counter()
            het = row["sigma"] - F
            dK = opt.worst_case_deviation(t, payments, row["eps"], hist_set_method="instance_farmers")
            args = (t, payments, row["eps"], het, hist[t])
            whole, _, _ = ev.evaluate(*args, fractional=False)
            frac, _, n_part = ev.evaluate(*args, fractional=True)
            whole_old, _, _ = ev.evaluate(*args, fractional=False, empty_schedule=False)
            frac_old, _, _ = ev.evaluate(*args, fractional=True, empty_schedule=False)
            writer.writerow(dict(instance=name, eps_bar=s["eps_bar"], kappa_dev=s["kappa_dev"],
                                 kappa_cost=s["kappa_cost"], intermediary=t, matched=t in matched,
                                 n=row["n"], eps=row["eps"], sigma=row["sigma"], profit=row["profit_reference"],
                                 dev_K=dK.profit, dev_whole=whole, dev_frac=frac, dev_whole_old=whole_old,
                                 dev_frac_old=frac_old, frac_routes_partial=n_part,
                                 pi_star=r["opt"]["profit"], seconds=time.perf_counter() - t0))
        fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-instances", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenarios", choices=["all", "central"], default="all")
    ap.add_argument("--only", nargs="*", help="instance names (overrides the sample)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    files = sorted(RESULTS.glob("*.json.gz"))
    names = args.only or sorted(random.Random(args.seed).sample([f.name[:-8] for f in files], args.n_instances))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.is_file():
        with args.out.open() as fh:
            done = {row["instance"] for row in csv.DictReader(fh)}
    road_graph = load_graph()
    new = not args.out.is_file()
    with args.out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for i, name in enumerate(names):
            if name in done:
                continue
            with gzip.open(RESULTS / f"{name}.json.gz", "rt", encoding="utf-8") as file:
                job = json.load(file)
            c = job["constants"]
            t0 = time.perf_counter()
            check_instance(job, REPO / c["instance_dir"], road_graph, c.get("tree_terminals", "all"),
                           writer, fh, args.scenarios)
            print(f"[{i + 1}/{len(names)}] {name}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
