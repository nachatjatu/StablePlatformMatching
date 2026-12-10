"""
Check TreePCTSP (Gurobi MIP) against the DP oracle, whole and fractional, on case-study instances.

Prizes are the deviation oracle's: w_f = p q_f - r_f - eta q_f 1(f outside t's historical set),
with farmer payments r from a saved case-study run, for every intermediary and several eta.
For each prize vector:
    whole:      MIP (x binary)      vs max(0, DP best)              (DynamicTSPSolver kernel)
    fractional: MIP (x continuous)  vs max(0, fractional DP best)   (DP seeded at every 0.1 t level)
and the MIP's tour cost is recomputed with instance.calculate_tree_path.

Usage (repo root): python experiments/fractional_pctsp/validate.py --n-instances 5 --runs 3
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

import pickle

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from fractional_dp import TreeDP  # noqa: E402
from pctsp_mip import TreePCTSP  # noqa: E402
from stable_platform_matchings import Optimizer  # noqa: E402
from stable_platform_matchings.domain.instance import Instance  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams  # noqa: E402

RESULTS = REPO / "results" / "case_study_12_cap_farmtree"
GRAPH_PATH = REPO / "data" / "graph_0-14960_00_new.pickle"


class DeviationOnlyOptimizer(Optimizer):
    """Optimizer without the VRP setup; used here only for the historical sets."""

    def _initialize_routing_cost_by_truck_count(self):
        return {}

    def _initialize_intermediary_set_to_cost(self):
        return {}


def load_graph():
    with GRAPH_PATH.open("rb") as file:
        return RoadGraph(pickle.load(file))

ETA_FRACTIONS = [0.0, 0.05, 0.2, 1.0]   # eta as a share of the fruit price
TOL = 1e-3                              # Rp
OUT = HERE / "output" / "validate.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-instances", type=int, default=5)
    ap.add_argument("--runs", type=int, default=3, help="scenarios (payment vectors) per instance")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    files = sorted(RESULTS.glob("*.json.gz"))
    names = sorted(rng.sample([f.name[:-8] for f in files], args.n_instances))
    road_graph = load_graph()
    OUT.parent.mkdir(exist_ok=True)
    rows = []
    for name in names:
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
        dp_solver = TreeDP(inst)
        mips = {fr: TreePCTSP(inst, fractional=fr) for fr in (False, True)}
        ids = [f.id for f in inst.farmers]
        q, p = np.array([f.quantity for f in inst.farmers]), inst.fruit_price_per_ton
        runs = [r for r in job["runs"] if r.get("farmers")]
        for r in rng.sample(runs, min(args.runs, len(runs))):
            pay = np.array([r["farmers"][i]["payment_reference"] for i in ids])
            for t in opt.intermediary_ids:
                for k, H in enumerate(opt.active_hist_sets[t]):
                    out = np.array([i not in H for i in ids])
                    for a in ETA_FRACTIONS:
                        prizes = q * p - pay - a * p * q * out
                        for fr, mip in mips.items():
                            t0 = time.perf_counter()
                            dp = dp_solver.solve(prizes, fractional=fr)
                            t_dp = time.perf_counter() - t0
                            dp_val = max([0.0] + [v for _, v in dp])
                            res = mip.solve(prizes)
                            # recompute the MIP route's value from the instance
                            fidx = sorted(res.shares)
                            tour = (inst.calculate_tree_path([ids[i] for i in fidx]).cost - F) if fidx else 0.0
                            check = sum(prizes[i] * x for i, x in res.shares.items()) - tour
                            partial = sum(1 for x in res.shares.values() if x < 1 - 1e-6)
                            rows.append(dict(instance=name, n_farmers=len(ids), n_nodes=len(mip.nodes),
                                             intermediary=t, hist_set=k, eta_frac=a, fractional=fr,
                                             mip=res.value, dp=dp_val, diff=res.value - dp_val,
                                             recompute_diff=res.value - check, n_partial=partial,
                                             load=float(sum(q[i] * x for i, x in res.shares.items())),
                                             t_mip=res.runtime, t_dp=t_dp, nodes_bb=res.node_count))
        for mip in mips.values():
            mip.close()
        print(f"{name}: {len(ids)} farmers, {len(mips[True].nodes)} tree nodes", flush=True)

    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for fr in (False, True):
        sub = [r for r in rows if r["fractional"] == fr]
        d = np.array([r["diff"] for r in sub])
        rc = np.array([r["recompute_diff"] for r in sub])
        tm, td = np.array([r["t_mip"] for r in sub]), np.array([r["t_dp"] for r in sub])
        print(f"\n{'fractional' if fr else 'whole'}: {len(sub)} prize vectors")
        print(f"  MIP - DP: max |diff| {np.abs(d).max():.4g} Rp, mismatches > {TOL}: {(np.abs(d) > TOL).sum()}")
        print(f"  MIP value vs recomputed route: max |diff| {np.abs(rc).max():.4g} Rp")
        print(f"  routes with a partial farmer: {sum(r['n_partial'] > 0 for r in sub)}, "
              f"max partial farmers in a route: {max(r['n_partial'] for r in sub)}")
        print(f"  time per call: MIP median {np.median(tm) * 1e3:.1f} ms, p95 {np.quantile(tm, .95) * 1e3:.1f} ms, "
              f"max {tm.max() * 1e3:.1f} ms;  DP median {np.median(td) * 1e3:.1f} ms")
    print(f"\nrows: {OUT}")


if __name__ == "__main__":
    main()
