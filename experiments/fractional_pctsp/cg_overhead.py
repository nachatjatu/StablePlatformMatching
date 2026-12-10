"""
Column-generation overhead of fractional deviations, at fixed payments.

For a saved case-study solution (farmer payments = payment_reference), solve every intermediary's
worst-case deviation LP (Proposition 7, current model: kappa >= -sigma_t for the empty schedule)

    min_{eta >= 0, kappa}  mean_k kappa_k + eta eps_t
    s.t. kappa_k >= value(d) - het_t - eta * (tons of d outside hist set k)   for routes d in the pool

by cut generation, with three route oracles (all the tree DP of fractional_dp.py):

    whole        whole farmers (the solver's oracle)
    frac_raw     fractional farmers, the DP's raw top candidates
    frac_unique  fractional farmers, one candidate per farmer set (vertex routes only)

Same loop as the solver: seed with the status-quo route and the oracle at eta = 0, then each round
solve the LP and add, per historical set, up to TOP_N oracle routes whose violation exceeds the
solver's cut tolerance; stop when none is added. Records rounds, cuts, oracle calls and times.
Sanity check: the whole-farmer value must equal Optimizer.worst_case_deviation.

This isolates the separation part of column generation (one intermediary, payments fixed); in the
platform LP payments move between rounds too, so a full re-solve is the next step.

Usage (repo root): python experiments/fractional_pctsp/cg_overhead.py --n-instances 20 --runs 6
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
import time
from pathlib import Path

import gurobipy as gp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate import REPO, RESULTS, DeviationOnlyOptimizer, load_graph  # noqa: E402
from fractional_dp import TreeDP  # noqa: E402
from stable_platform_matchings.domain.instance import Instance  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams  # noqa: E402

TOP_N = 5            # routes added per oracle call and historical set (the solver's TOP_N)
MAX_ROUNDS = 1000
MODES = {"whole": dict(fractional=False, unique_sets=False),
         "frac_raw": dict(fractional=True, unique_sets=False),
         "frac_unique": dict(fractional=True, unique_sets=True)}
OUT = HERE / "output" / "cg_overhead.csv"


class DeviationLP:
    def __init__(self, inst, dp: TreeDP, tol_cut: float):
        self.inst, self.dp, self.tol = inst, dp, tol_cut
        self.ids = [f.id for f in inst.farmers]
        self.q = np.array([f.quantity for f in inst.farmers])
        self.qs = dp.q_scaled
        self.p, self.F = inst.fruit_price_per_ton, inst.truck_fixed_cost
        self._cost: dict[frozenset, float] = {}

    def route_cost(self, fset: frozenset) -> float:   # includes F
        c = self._cost.get(fset)
        if c is None:
            c = self.inst.calculate_tree_path(sorted(self.ids[f] for f in fset)).cost
            self._cost[fset] = c
        return c

    def solve(self, pay, eps, het, hist_sets, mode):
        opts = MODES[mode]
        sigma = het + self.F
        out_masks = [np.array([i not in H for i in self.ids]) for H in hist_sets]
        n_sets = len(hist_sets)
        stats = dict(rounds=0, cuts=0, oracle_calls=0, t_oracle=0.0, t_lp=0.0, n_partial_cuts=0)
        t_start = time.perf_counter()
        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as m:
            m.Params.Threads = 1
            eta = m.addVar(lb=0.0)
            kappa = m.addVars(n_sets, lb=-sigma)
            m.setObjective(kappa.sum() / n_sets + eta * eps, gp.GRB.MINIMIZE)
            seen: set[tuple] = set()

            def add(route) -> bool:
                key = tuple(route)
                if not route or key in seen:
                    return False
                seen.add(key)
                fidx = np.array([f for f, _ in route])
                x = np.array([a for _, a in route]) / self.qs[fidx]
                tons = x * self.q[fidx]
                base = float((tons * self.p).sum() - self.route_cost(frozenset(fidx.tolist()))
                             - het - (x * pay[fidx]).sum())
                for k in range(n_sets):
                    m.addConstr(base - eta * float(tons[out_masks[k][fidx]].sum()) - kappa[k] <= 0)
                stats["cuts"] += 1
                stats["n_partial_cuts"] += int((x < 1 - 1e-12).any())
                return True

            def oracle(eta_v, k):
                t0 = time.perf_counter()
                prizes = self.q * self.p - pay - eta_v * self.q * out_masks[k]
                res = self.dp.solve(prizes, **opts)
                stats["oracle_calls"] += 1
                stats["t_oracle"] += time.perf_counter() - t0
                return [(r, v - self.F) for r, v in res]     # route objective = value - F

            for k, H in enumerate(hist_sets):
                if H:
                    add(sorted((self.ids.index(f), int(self.qs[self.ids.index(f)])) for f in H))
                for route, _ in oracle(0.0, k)[:TOP_N]:
                    add(route)
            for _ in range(MAX_ROUNDS):
                t0 = time.perf_counter()
                m.optimize()
                stats["t_lp"] += time.perf_counter() - t0
                if m.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f"LP status {m.Status}")
                stats["rounds"] += 1
                added = 0
                for k in range(n_sets):
                    viol = [(r, o) for r, o in oracle(eta.X, k) if o - kappa[k].X - het > self.tol]
                    for route, _ in viol[:TOP_N]:
                        added += add(route)
                if not added:
                    break
            else:
                raise RuntimeError("no convergence")
            stats.update(value=m.ObjVal, eta=eta.X, t_total=time.perf_counter() - t_start)
        return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-instances", type=int, default=20)
    ap.add_argument("--runs", type=int, default=6, help="scenarios (payment vectors) per instance")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    names = sorted(rng.sample([f.name[:-8] for f in sorted(RESULTS.glob("*.json.gz"))], args.n_instances))
    road_graph = load_graph()
    OUT.parent.mkdir(exist_ok=True)
    rows = []
    for name in names:
        t_inst = time.perf_counter()
        with gzip.open(RESULTS / f"{name}.json.gz", "rt") as fh:
            job = json.load(fh)
        c = job["constants"]
        inst = Instance.from_yaml(REPO / c["instance_dir"] / f"{name}.yaml")
        inst.set_graph(road_graph, tree_terminals=c.get("tree_terminals", "all"))
        F = inst.truck_fixed_cost
        first = job["runs"][0]["intermediaries"]
        opt = DeviationOnlyOptimizer(instance=inst, params=OptimizerParams(
            het_costs={t: r["sigma"] - F for t, r in first.items()}, backend="gurobi",
            vrp_mode="exact", threads=1, verbose=False))
        opt._configure_hist_sets("instance_farmers")
        lp = DeviationLP(inst, TreeDP(inst), opt.tol.cut)
        ids = lp.ids
        runs = [r for r in job["runs"] if r.get("farmers")]
        for r in rng.sample(runs, min(args.runs, len(runs))):
            s = r["scenario"]
            pay_d = {f: v["payment_reference"] for f, v in r["farmers"].items()}
            pay = np.array([pay_d[i] for i in ids])
            opt.het_costs = {t: row["sigma"] - F for t, row in r["intermediaries"].items()}
            for t, row in r["intermediaries"].items():
                het, H = row["sigma"] - F, list(opt.active_hist_sets[t])
                ref = opt.worst_case_deviation(t, pay_d, row["eps"], hist_set_method="instance_farmers").profit
                for mode in MODES:
                    st = lp.solve(pay, row["eps"], het, H, mode)
                    if mode == "whole" and abs(st["value"] - ref) > 1e-3 * max(1.0, abs(ref)):
                        raise RuntimeError(f"{name} {t}: whole {st['value']} != solver {ref}")
                    rows.append(dict(instance=name, eps_bar=s["eps_bar"], kappa_dev=s["kappa_dev"],
                                     kappa_cost=s["kappa_cost"], intermediary=t, eps=row["eps"],
                                     n_farmers=len(ids), mode=mode, solver_whole=ref, **st))
        print(f"{name}: {len(ids)} farmers, {time.perf_counter() - t_inst:.0f} s", flush=True)

    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"rows: {OUT}")


if __name__ == "__main__":
    main()
