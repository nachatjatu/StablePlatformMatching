"""The paper's B&B against its two benchmarks on the 124 v2 case-study days (§4.1's speedup claims).

§4.1 claims that one matching-oracle call per node "reduces runtime by at least a factor of five
compared to a Lagrangian relaxation benchmark", and that minimum-intermediary-welfare tie-breaking
"delivers nearly a twofold speedup relative to random tie-breaking". exp_19 (archived) tested this
on exp_1's instances; this runner repeats it on the v2 days, at one case-study scenario:
kappa_dev = kappa_cost = 1 and eps_bar = EPS_BAR (so eps_t = EPS_BAR for every t). Instance, fixed
costs, routing (exact VRPs, mill + farmers tree) and solver seed are run_case_study.py's.

    paper_bnb         the paper's B&B (largest-violation branching, min-W^T tie-breaking)
    paper_bnb_random     the same B&B, branching on a random violating intermediary of the
                         min-intermediary-welfare solution (the original code's alternative)
    paper_bnb_random_v2  the same B&B, branching on the largest violation of the LP's own optimal
                         solution, no welfare re-optimization, ties at random (§3.2's alternative
                         "with random tie-breaking and that ignores degeneracy")
    lagrangian_bnp    the Lagrangian branch-and-price benchmark

The VRPs are solved once per instance and shared by the three methods (timed separately). Every
method runs on the same Optimizer with a fixed thread count and LP method, without final
stabilization (the times are the search alone), and its own wall-clock limit. Results are saved
after each method; rerunning an index skips the methods already saved.

Usage (repo root):  python experiments/case_study/bench_case_study.py INSTANCE_INDEX
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import case_costs  # noqa: E402
import run_case_study as rcs  # noqa: E402

from stable_platform_matchings import Optimizer  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions  # noqa: E402
from stable_platform_matchings.optimization.solvers.dynamic_solvers import DP_KERNEL  # noqa: E402
import stable_platform_matchings.experiments.utils as utils  # noqa: E402

EXPERIMENT = "bench_v2"
SCHEMA_VERSION = 1
INSTANCE_DIR = Path("data/case_study_instances_v2")
RESULTS_DIR = Path("results") / EXPERIMENT
EPS_BAR = 3.0  # the case study's middle level; 27% of the v2 days are inefficient there
METHODS = ["paper_bnb", "paper_bnb_random", "paper_bnb_random_v2", "lagrangian_bnp"]
METHOD_TIME_LIMIT_SECONDS = 3 * 3600
SOLVER_THREADS = 4  # fixed: timings must not depend on how many CPUs SLURM hands out
LP_METHOD = 1  # dual simplex: repeatable LP vertices (see exp_18)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("index", type=int, help="instance index in sorted order (0-123)")
    args = parser.parse_args()

    path = rcs.instance_paths(INSTANCE_DIR)[args.index]  # checks MANIFEST.json
    name = path.stem
    with rcs.GRAPH_PATH.open("rb") as file:
        road_graph = RoadGraph(pickle.load(file))
    rcs.TREE_TERMINALS = "farmers"
    instance, prov = rcs.load_instance(path, road_graph)
    n = {t: float(q) for t, q in rcs.status_quo_quantities_for_method(instance, rcs.HIST_SET_METHOD).items()}
    sigma = case_costs.fixed_costs(instance, prov)
    eps, _, _ = rcs.ambiguity_levels(n, EPS_BAR, 1.0)  # kappa_dev = 1: eps_t = EPS_BAR
    seed = int(np.random.SeedSequence([case_costs.MASTER_SEED, 1, args.index])
               .generate_state(1, dtype=np.uint32)[0])  # run_case_study's seed for this index

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = RESULTS_DIR / f"{name}.json.gz"
    done = {}
    if save_path.is_file():
        with gzip.open(save_path, "rt", encoding="utf-8") as file:
            saved = json.load(file)
        if saved.get("schema_version") != SCHEMA_VERSION:
            raise SystemExit(f"{save_path} is schema {saved.get('schema_version')}, code is {SCHEMA_VERSION}")
        done = {r["method"]: r for r in saved["runs"]}
        print(f"Resuming {name}: {sorted(done)} already saved")

    t0 = time.perf_counter()
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs={t: s - instance.truck_fixed_cost for t, s in sigma.items()},  # het_t = sigma_t - F
        backend="gurobi", vrp_mode=rcs.VRP_MODE, vrp_time_limit_seconds=rcs.VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=rcs.VRP_MIP_GAP, threads=SOLVER_THREADS, lp_method=LP_METHOD, verbose=False))
    setup_time = time.perf_counter() - t0
    environment = utils.runtime_environment()
    environment.update(dp_kernel=DP_KERNEL, allocated_cpus=utils.get_solver_threads())

    payload = {
        "schema_version": SCHEMA_VERSION, "experiment": EXPERIMENT, "instance": name, "index": args.index,
        "environment": environment,
        "constants": {"eps_bar": EPS_BAR, "kappa_dev": 1.0, "kappa_cost": 1.0, "methods": METHODS,
                      "method_time_limit_seconds": METHOD_TIME_LIMIT_SECONDS, "solver_threads": SOLVER_THREADS,
                      "lp_method": LP_METHOD, "vrp_mode": rcs.VRP_MODE, "vrp_mip_gap": rcs.VRP_MIP_GAP,
                      "tree_terminals": rcs.TREE_TERMINALS, "hist_set_method": rcs.HIST_SET_METHOD,
                      "stabilize_final_solution": False, "seed": seed},
        "n_farmers": len(instance.farmers), "total_quantity": sum(f.quantity for f in instance.farmers),
        "n": n, "eps": eps, "sigma": sigma,
        "setup_time": setup_time, "vrp_solves": [dict(v) for v in optimizer.vrp_solver.solve_log],
        "runs": list(done.values()),
    }

    def save() -> None:
        with gzip.open(save_path, "wt", encoding="utf-8") as file:
            json.dump(payload, file, default=float)

    for method in METHODS:
        if method in done:
            continue
        options = SolverOptions(strategy=method, structured_farmer_payments=False, dominance_constraints=False,
                                hist_set_method=rcs.HIST_SET_METHOD, pay_unmatched=False, seed=seed,
                                stabilize_final_solution=False, time_limit_seconds=METHOD_TIME_LIMIT_SECONDS)
        t0, c0 = time.perf_counter(), time.process_time()
        summary = optimizer.solve(options, epsilons=eps)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        psr = summary.platform_solve_result
        payload["runs"].append({
            "method": method, "wall_time": wall, "cpu_time": cpu, "termination": summary.termination,
            "profit": None if psr is None else psr.platform_profit, "rel_gap": summary.rel_gap,
            "summary": summary.return_dict(),
        })
        save()
        print(f"{name} {method}: {summary.termination}, {wall:.1f} s, "
              f"profit {'none' if psr is None else f'{psr.platform_profit:,.0f}'}", flush=True)


if __name__ == "__main__":
    main()
