"""case_study_scaling: computational scaling of the exact B&B, the heuristics and the Lagrangian benchmark.

(Run as exp_18 until December 2026: exp_18_v2 generated each instance inside the job; the archived
exp_18_gen used the original calibration and exp_1's costs.)

The instances are synthetic days with T = 15..150 intermediaries, built once by
make_scaling_instances.py from the generator calibrated on the v2 case-study days (data/generator_v2)
and stored as case-study instance files in data/scaling_instances_v2 (MANIFEST.json checked at load).
Instance j = the j-th file = T_LEVELS[j // 10], replicate j % 10. Every file lists all the case-study
mills; --mill picks one (default mill_main, the case study's primary mill). Loading, fixed costs and
the routing tree are the case study's (run_case_study.load_instance, case_costs.fixed_costs), at
kappa_dev = kappa_cost = 1:
    sigma_t = F + 2 * travel_t   travel_t = one-way road cost from t's base to the mill (stored per mill)
    eps_t   = EPS_BAR            for every t
and the solver seed is the one stored in the file. The instance is solved with four methods on the
same Optimizer:

    npm_capped        network-prioritized matching, priority sigma_t / min(K, n_t + eps_t),
                      K = truck capacity (§4.3)
    paper_bnb         the exact branch-and-bound, guided branching (largest violation of the
                      min-W^T solution)
    paper_bnb_random  the same B&B, branching on a random violator of the min-W^T solution
    lagrangian_bnp    the Lagrangian branch-and-price benchmark (§4.1)

Also available with --method only (not in the default list): paper_bnb_random_v2, the same B&B
branching on the largest violation of the upper-bound LP's own solution, ties broken at random,
with no min-W^T re-optimization (the alternative "with random tie-breaking and that ignores
degeneracy" of §3.2). Its root also records the efficient heuristic.

The efficient-matching heuristic (§4.3: fix the minimum-cost matching, optimize payments) is not run
separately: it is exactly the first step of the B&B root (initialize the root, then the
forced-lower-bound solve on its minimum-cost matching, with the same routing). paper_bnb and
paper_bnb_random record its profit (summary forced_lower_bound), matching (efficient_set,
efficient_cost) and time (efficient_wall_time, efficient_cpu_time: search time until that solve
ends, i.e. the search time an `efficient` run would take). The two B&B runs give two measurements of
the same solve.

Routing (vrp_mode "capacity"): one VRP per instance, with the fleet fixed at the capacity bound
k0 = ceil(total tons / 9) (k0 + 1 if the farmers do not pack into k0 loads), solved within a 1 h
limit and shared by all methods; a larger fleet k costs C(k0) + (k - k0) F, and no smaller fleet can
carry every farmer. On the 124 case-study days the minimum-cost fleet was always k0. (Schema 4 used
approximate mode: a free-fleet VRP, then every smaller fleet down to the capacity bound, 1 h each;
at T >= 45 the free-fleet incumbents chose too many trucks and the smaller-fleet solves took up to
13 h per job.) Each method has its
own wall-clock limit and returns its incumbent and bound on reaching it, so runs that hit the limit
are recorded rather than lost. Results are saved after every method. The VRP's diagnostics (status,
proven_optimal, objective, best bound, gap) and its solution (routes: farmer ids, tons and cost per
truck) are saved under timing.vrp_solves, so time-limited VRPs can be checked or re-solved later.

    python experiments/scaling/case_study_scaling.py JOB_ID [--mill mill_main] [--instances DIR] [--results DIR]

One method per job (December 2026): with --method M the job runs only M, and with --routes-from DIR
it reuses the VRP solution saved in DIR/job_<id>/job_<id>.json.gz (timing.vrp_solves, the last
record with routes) instead of solving the VRP, so every method of an instance solves the same
routing problem and the methods can run as separate Slurm tasks (case_study_scaling_method.sbatch).
The routes are rebuilt from their farmer ids and must reproduce the saved costs. The result is
saved as job_<id>/job_<id>_<M>.json.gz; timing.routes_from names the source file, and its
routing times are copied (no VRP is solved in the job).

    python experiments/scaling/case_study_scaling.py JOB_ID --method paper_bnb \
        --routes-from results/case_study_scaling_v5 --results results/case_study_scaling_v5_methods

Time limit: each method stops at METHOD_TIME_LIMIT_SECONDS of search time and saves its incumbent and
bound. Before December 2026 the limit was checked only between LP solves and separation rounds, so a
single long LP or separation round could overrun it (paper_bnb on the largest instances by 14 h);
now each pricing LP gets the time left as Gurobi's TimeLimit and separation checks the clock before
every route-oracle call, so the overrun is at most one route-oracle call.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "case_study"))
import case_costs  # noqa: E402
import run_case_study as rcs  # noqa: E402

from stable_platform_matchings import Optimizer  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions  # noqa: E402
import stable_platform_matchings.experiments.utils as utils  # noqa: E402
from stable_platform_matchings.optimization.solvers.dynamic_solvers import DP_KERNEL  # noqa: E402

EXPERIMENT = "case_study_scaling"
SCHEMA_VERSION = 5  # 5: capacity VRP mode (one VRP at ceil(Q/9)); 4: four methods, efficient read from the B&B root; 3: instances from files, --mill
# (default mill_main), seven methods; 2: exp_18_v2 (generated in the job, mill_7)
INSTANCE_DIR = Path("data/scaling_instances_v2")  # make_scaling_instances.py
DEFAULT_MILL = "mill_main"  # the case study's primary mill
N_INSTANCES = 100

# ambiguity and fixed costs: the case study at kappa_dev = kappa_cost = 1 (module docstring)
EPS_BAR = 3.0  # the case study's middle level (its Fig. A2 center panel)
TREE_TERMINALS = "farmers"  # as run_case_study.TREE_TERMINALS

VRP_MODE = "capacity"  # one VRP at the capacity bound (module docstring)
VRP_TIME_LIMIT_SECONDS = 3600
VRP_MIP_GAP = 1e-4
METHOD_TIME_LIMIT_SECONDS = 8 * 3600  # per method; the four run in one Slurm task (sbatch --time = 4 x 8 h + 4 h)
# dual simplex for every pricing LP: Gurobi's default may race LP algorithms across threads, and
# the winner (hence the optimal vertex, B&B path and runtime) can depend on machine load
LP_METHOD = 1
# fixed Gurobi thread count for every solve: SLURM may hand a job more CPUs than requested
# (e.g. to satisfy a memory-per-CPU cap), and timings must not depend on that
SOLVER_THREADS = 4
# the heuristic first (saved even if a B&B runs long), then the paper's B&B, then the benchmark.
# efficient is not a method here: it is read from paper_bnb's and paper_bnb_random's root (docstring)
METHODS = ["npm_capped", "paper_bnb", "paper_bnb_random", "lagrangian_bnp"]
# runnable one at a time with --method (one-method jobs), but not part of the default four-method run
EXTRA_METHODS = ["paper_bnb_random_v2"]


def default_results_dir(mill: str) -> Path:
    return Path("results") / (EXPERIMENT if mill == DEFAULT_MILL else f"{EXPERIMENT}_{mill}")


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as file:
            for line in file:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("job_id", type=int, help=f"instance index in sorted order (0-{N_INSTANCES - 1})")
    parser.add_argument("--mill", default=DEFAULT_MILL, help="id of the file's mill to solve with")
    parser.add_argument("--instances", type=Path, default=INSTANCE_DIR)
    parser.add_argument("--results", type=Path, default=None,
                        help="default results/case_study_scaling (mill_main), else results/case_study_scaling_<mill>")
    parser.add_argument("--method", choices=METHODS + EXTRA_METHODS, default=None,
                        help="run only this method (saved as job_<id>_<method>.json.gz)")
    parser.add_argument("--routes-from", type=Path, default=None,
                        help="results dir whose job_<id>/job_<id>.json.gz VRP solution is reused")
    parser.add_argument("--node-selection", choices=("best_bound", "violation"), default="best_bound",
                        help="paper_bnb* node selection: best_bound (default, best-first) or violation "
                             "(the rule before December 2026)")
    parser.add_argument("--method-time-limit", type=float, default=METHOD_TIME_LIMIT_SECONDS,
                        help=argparse.SUPPRESS)  # testing only
    args = parser.parse_args()
    methods = [args.method] if args.method else METHODS
    results_dir = args.results or default_results_dir(args.mill)

    paths = rcs.instance_paths(args.instances)  # checks MANIFEST.json (count and SHA-256 of every file)
    if len(paths) != N_INSTANCES:
        raise SystemExit(f"expected {N_INSTANCES} instances in {args.instances}, found {len(paths)}")
    if not 0 <= args.job_id < N_INSTANCES:
        raise SystemExit(f"JOB_ID must be in [0, {N_INSTANCES - 1}]")
    path = paths[args.job_id]

    # ---- setup: load the instance with the chosen mill, the routing tree and the fixed costs
    # (timed, not part of any method)
    t0 = time.perf_counter()
    with rcs.GRAPH_PATH.open("rb") as file:
        road_graph = RoadGraph(pickle.load(file))
    rcs.TREE_TERMINALS = TREE_TERMINALS
    instance, prov = rcs.load_instance(path, road_graph, mill=args.mill)
    assert prov["job_id"] == args.job_id, (path.name, prov["job_id"], args.job_id)
    sigma = case_costs.fixed_costs(instance, prov)  # total, F included
    travel = case_costs.mill_travel_costs(instance, prov)
    het_costs = {t: s - instance.truck_fixed_cost for t, s in sigma.items()}  # routes charge F per truck
    epsilons = {t.id: EPS_BAR for t in instance.intermediaries}
    optimizer_seed = int(prov["optimizer_seed"])
    setup_wall_time = time.perf_counter() - t0
    n_active = len({farmer.intermediary_id for farmer in instance.farmers})
    print(f"job {args.job_id} ({path.name}, mill {instance.mill.id}): T = {prov['t_level']}, replicate "
          f"{prov['replicate']}, day {prov['day']}; {len(instance.farmers)} farmers, "
          f"{len(instance.intermediaries)} intermediaries ({n_active} with farmers); setup {setup_wall_time:.1f} s")

    # ---- routing: one VRP, shared by all methods (timed separately), or the saved one
    source = None
    precomputed = None
    if args.routes_from is not None:
        source_path = args.routes_from / f"job_{args.job_id}" / f"job_{args.job_id}.json.gz"
        with gzip.open(source_path, "rt", encoding="utf-8") as file:
            source = json.load(file)
        constants = source["experiment_metadata"]["constants"]
        manifest_sha = json.loads((args.instances / "MANIFEST.json").read_text())["files"][path.name]
        checks = {
            "instance_file": path.name, "instance_sha256": manifest_sha, "vrp_mode": VRP_MODE,
            "tree_terminals": TREE_TERMINALS, "eps_bar": EPS_BAR,
            "fixed_cost_travel_factor": case_costs.FIXED_COST_TRAVEL_FACTOR,
        }
        for key, value in checks.items():
            if constants[key] != value:
                raise SystemExit(f"{source_path}: {key} = {constants[key]!r}, expected {value!r}")
        if constants["mill"]["id"] != instance.mill.id:
            raise SystemExit(f"{source_path}: mill {constants['mill']['id']}, expected {instance.mill.id}")
        with_routes = [r for r in source["timing"]["vrp_solves"] if r.get("routes")]
        if not with_routes:
            raise SystemExit(f"{source_path}: no saved VRP solution")
        precomputed = with_routes[-1]
        print(f"routes from {source_path}: {len(precomputed['routes'])} trucks, cost {precomputed['objective']:.0f}")
    allocated_cpus = utils.get_solver_threads()  # what SLURM gave the job; recorded, not used
    if allocated_cpus < SOLVER_THREADS:
        print(f"WARNING: {allocated_cpus} CPUs allocated but {SOLVER_THREADS} solver threads requested")
    params = OptimizerParams(
        het_costs=het_costs,
        backend="gurobi",
        vrp_mode=VRP_MODE,
        vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=VRP_MIP_GAP,
        threads=SOLVER_THREADS,
        lp_method=LP_METHOD,
        precomputed_routing=precomputed,
    )
    t0, c0 = time.perf_counter(), time.process_time()
    optimizer = Optimizer(instance=instance, params=params)
    routing_wall_time, routing_cpu_time = time.perf_counter() - t0, time.process_time() - c0
    vrp_log = [dict(record) for record in optimizer.vrp_solver.solve_log]
    print(f"routing {routing_wall_time:.1f} s; VRP log {vrp_log}")
    load_wall_time = None
    if source is not None:  # the routing times are the source job's; this job only rebuilt the routes
        load_wall_time = routing_wall_time
        routing_wall_time = source["timing"]["routing_wall_time"]
        routing_cpu_time = source["timing"]["routing_cpu_time"]
        vrp_log = source["timing"]["vrp_solves"]

    environment = utils.runtime_environment()
    environment["cpu_model"] = cpu_model()
    environment["dp_kernel"] = DP_KERNEL
    environment["allocated_cpus"] = allocated_cpus
    print("Runtime environment:", json.dumps(environment, indent=2))

    results_path = results_dir / f"job_{args.job_id}"
    results_path.mkdir(parents=True, exist_ok=True)
    save_path = results_path / (
        f"job_{args.job_id}_{args.method}.json.gz" if args.method else f"job_{args.job_id}.json.gz"
    )
    manifest = json.loads((args.instances / "MANIFEST.json").read_text())

    job_payload = utils.JobPayload(
        schema_version=SCHEMA_VERSION,
        job_id=args.job_id,
        experiment_metadata={
            "experiment": EXPERIMENT,
            "job_id": args.job_id,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "stable_platform_matchings_version": utils.package_version("stable-platform-matchings"),
            "gurobipy_version": utils.package_version("gurobipy"),
            "solver_threads": SOLVER_THREADS,
            "environment": environment,
            "constants": {
                "instance_dir": str(args.instances),
                "instance_file": path.name,
                "instance_sha256": manifest["files"][path.name],
                "mill": {"id": instance.mill.id, "location": list(instance.mill.location)},
                "eps_bar": EPS_BAR,
                "fixed_cost_travel_factor": case_costs.FIXED_COST_TRAVEL_FACTOR,
                "tree_terminals": TREE_TERMINALS,
                "truck_fixed_cost": instance.truck_fixed_cost,
                "hist_set_method": rcs.HIST_SET_METHOD,
                "vrp_mode": VRP_MODE,
                "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
                "vrp_mip_gap": VRP_MIP_GAP,
                "method_time_limit_seconds": args.method_time_limit,
                "lp_method": LP_METHOD,
                "solver_threads": SOLVER_THREADS,
                "methods": methods,
                "node_selection": args.node_selection,
            },
        },
        instance={
            "name": path.stem,
            "n_intermediaries_level": prov["t_level"],
            "replicate": prov["replicate"],
            "day": prov["day"],
            "n_farmers": len(instance.farmers),
            "total_quantity": sum(f.quantity for f in instance.farmers),
            "sigma": sigma,
            "travel_cost_to_mill": travel,
            "epsilons": epsilons,
            "n_intermediaries": len(instance.intermediaries),
            "n_active_intermediaries": n_active,
            "intermediary_seed": prov["intermediary_seed"],
            "calendar_seed": prov["calendar_seed"],
            "optimizer_seed": optimizer_seed,
        },
        timing={
            "setup_wall_time": setup_wall_time,
            "routing_wall_time": routing_wall_time,
            "routing_cpu_time": routing_cpu_time,
            "vrp_solves": vrp_log,
            "routes_from": None if source is None else str(source_path),
            "routes_load_wall_time": load_wall_time,
        },
    )

    for method in methods:
        options = SolverOptions(
            strategy=method,
            structured_farmer_payments=False,
            dominance_constraints=False,
            hist_set_method=rcs.HIST_SET_METHOD,
            pay_unmatched=False,
            seed=optimizer_seed,
            stabilize_final_solution=False,
            time_limit_seconds=args.method_time_limit,
            node_selection=args.node_selection,
        )
        print(f"Solving {method}...")
        t0, c0 = time.perf_counter(), time.process_time()
        summary = optimizer.solve(options, epsilons=epsilons)
        wall_time, cpu_time = time.perf_counter() - t0, time.process_time() - c0

        job_payload.add_run({
            "method": method,
            "wall_time": wall_time,
            "cpu_time": cpu_time,
            "termination": summary.termination,
            "summary": summary.return_dict(),
        })
        job_payload.save(save_path)
        profit = (
            f"{summary.platform_solve_result.platform_profit:.0f}"
            if summary.platform_solve_result is not None else "none (no solution within limit)"
        )
        print(f"Saved {method} ({job_payload.n_runs}/{len(methods)}): {summary.termination}, "
              f"{wall_time:.1f} s, profit {profit}, rel gap {summary.rel_gap:.2e}")
        if summary.efficient_wall_time is not None:
            print(f"  efficient (root of {method}): profit {summary.forced_lower_bound:.0f}, "
                  f"{summary.efficient_wall_time:.1f} s, {len(summary.efficient_set)} intermediaries matched")


if __name__ == "__main__":
    main()
