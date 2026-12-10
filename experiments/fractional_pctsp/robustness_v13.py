"""
Robustness check on the v1.3 daily instances: whole farmers vs fractional collections (pro rata).

Draws N_PAIRS (day, scenario) pairs: N_PAIRS distinct days of InstancePipeline/output/v1.3/
instances_solver at random, each with one scenario drawn uniformly from the 144 of
run_case_study.SCENARIOS (eps_bar x kappa_dev x kappa_cost). Each pair is solved with paper_bnb twice:
    whole   the library's oracle (stock): a rival takes a farmer entirely or not at all
    frac    TreeDP with fractional shares; payment and ambiguity charge pro rata (resolve.dp_frac)
Pairs run in parallel, one single-threaded Gurobi per process.

    python experiments/fractional_pctsp/robustness_v13.py [--workers 10] [--pairs 100] [--seed S --out F]

Output: experiments/fractional_pctsp/output/robustness_v13.csv, one row per pair. Further batches use
another --seed (fresh days and scenarios) and --out; the scenario seed of each solve depends only on
the scenario, as in the first batch.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
INSTANCES = REPO.parent / "InstancePipeline" / "output" / "v1.3" / "instances_solver"
OUT = HERE / "output" / "robustness_v13.csv"
SEED = 20261209
COLUMNS = ["date", "n_farmers", "n_trucks", "tons", "scenario", "eps_bar", "kappa_dev", "kappa_cost",
           "profit_whole", "profit_frac", "gap", "gap_pct", "time_whole", "time_frac",
           "status_whole", "status_frac", "matched_whole", "matched_frac", "partial_routes", "setup_time",
           "error"]

_graph = None


def _init():
    os.environ["GUROBI_THREADS"] = "1"
    global _graph
    import pickle
    sys.path[:0] = [str(HERE), str(REPO / "experiments" / "case_study")]
    os.chdir(REPO)
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    with open(REPO / "data" / "graph_0-14960_00_new.pickle", "rb") as fh:
        _graph = RoadGraph(pickle.load(fh))


def solve_pair(task):
    path, si = task
    import run_case_study as cs
    import build_instances
    from resolve import FractionalOptimizer
    from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method
    from stable_platform_matchings.optimization.options import OptimizerParams

    eps_bar, kappa_dev, kappa_cost = cs.SCENARIOS[si]
    row = {"date": Path(path).stem, "scenario": si, "eps_bar": eps_bar, "kappa_dev": kappa_dev,
           "kappa_cost": kappa_cost, "error": ""}
    try:
        instance, prov = cs.load_instance(Path(path), _graph)
        n = {t: float(q) for t, q in status_quo_quantities_for_method(instance, cs.HIST_SET_METHOD).items()}
        row.update(n_farmers=len(instance.farmers), n_trucks=len(instance.intermediaries),
                   tons=round(sum(n.values()), 1))
        sigma = build_instances.fixed_costs(instance, prov)
        F = instance.truck_fixed_cost
        eps, _, _ = cs.ambiguity_levels(n, eps_bar, kappa_dev)
        sig = cs.spread_costs(sigma, kappa_cost)
        t0 = time.perf_counter()
        opt = FractionalOptimizer(instance, params=OptimizerParams(
            het_costs={t: s - F for t, s in sig.items()}, backend="gurobi", vrp_mode=cs.VRP_MODE,
            vrp_time_limit_seconds=cs.VRP_TIME_LIMIT_SECONDS, vrp_mip_gap=cs.VRP_MIP_GAP,
            threads=1, verbose=False))
        row["setup_time"] = round(time.perf_counter() - t0, 2)
        seed = int(np.random.SeedSequence([SEED, si]).generate_state(1, dtype=np.uint32)[0])
        for mode, key in (("stock", "whole"), ("dp_frac", "frac")):
            opt.mode, opt.n_partial_cuts = mode, 0
            t0 = time.perf_counter()
            res = opt.solve(cs.options("paper_bnb", seed), epsilons=eps)
            row[f"time_{key}"] = round(time.perf_counter() - t0, 3)
            pr = res.platform_solve_result.primary_result
            row[f"profit_{key}"] = round(pr.platform_profit, 2)
            row[f"status_{key}"] = res.termination
            row[f"matched_{key}"] = " ".join(sorted(pr.selected_intermediaries or []))
            if key == "frac":
                row["partial_routes"] = sum(1 for r in opt.state.route_by_farmer_ids_set.values()
                                            if any(s < 1 - 1e-9 for s in getattr(r, "shares", {}).values()))
        for m in opt.mips.values():
            m.close()
        row["gap"] = round(row["profit_whole"] - row["profit_frac"], 2)
        row["gap_pct"] = (round(100 * row["gap"] / abs(row["profit_whole"]), 3)
                          if row["profit_whole"] else "")
    except Exception as exc:  # record and continue
        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=SEED, help="draws the (day, scenario) pairs")
    args = ap.parse_args()
    sys.path[:0] = [str(REPO / "experiments" / "case_study")]
    os.chdir(REPO)
    import run_case_study as cs
    paths = sorted(INSTANCES.glob("*.yaml"))
    rng = np.random.default_rng(args.seed)
    days = rng.choice(len(paths), size=min(args.pairs, len(paths)), replace=False)
    scen = rng.integers(0, len(cs.SCENARIOS), size=len(days))
    tasks = sorted(((str(paths[d]), int(s)) for d, s in zip(days, scen)),
                   key=lambda t: -os.path.getsize(t[0]))  # largest first, for load balance
    args.out.parent.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    with args.out.open("w", newline="") as fh, Pool(args.workers, initializer=_init) as pool:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for k, row in enumerate(pool.imap_unordered(solve_pair, tasks), 1):
            w.writerow(row)
            fh.flush()
            msg = row["error"] or (f"whole {row['profit_whole']:>14,.0f}  frac {row['profit_frac']:>14,.0f}  "
                                   f"gap {row['gap_pct']}%  t {row['time_whole']}/{row['time_frac']}s")
            print(f"[{k:3d}/{len(tasks)} {time.perf_counter() - t_start:7.0f}s] {row['date']} "
                  f"s{row['scenario']:03d}: {msg}", flush=True)


if __name__ == "__main__":
    main()
