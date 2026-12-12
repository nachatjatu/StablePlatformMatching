"""exp_18: computational scaling of the exact B&B and two heuristics.

Each array job generates one synthetic instance with T intermediaries using the instance
generator (as in exp_9): T intermediaries are sampled from the empirical location KDE, a
two-cycle pickup calendar is drawn for them, and the instance is one random day of the second
cycle, with the first cycle as history. The generator is calibrated on the v2 case-study
instances (data/generator_v2: build_calibration_v2.py, fit_alpha_sigma.py); the count of farmers
per intermediary varies a lot by day. Fixed costs and ambiguity follow the
case study (experiments/case_study) at kappa_dev = kappa_cost = 1:
    sigma_t = F + 2 * travel_t   travel_t = one-way road cost from t's base to the mill on the full
                                 road graph (case_costs.road_travel_costs; no noise, as the v2 days)
    eps_t   = EPS_BAR            for every t
and the routing tree spans the mill and the farmers (the case study's TREE_TERMINALS). The
instance is solved with seven methods on the same node:

    efficient         fix the minimum-cost (efficient) matching, optimize payments (§4.3)
    npm_uncapped      network-prioritized matching, priority sigma_t / (n_t + eps_t)
    npm_capped        the same with priority sigma_t / min(K, n_t + eps_t), K = truck capacity
    paper_bnb         the exact branch-and-bound (largest-violation branching, min-W^T tie-breaking)
    paper_bnb_random  the same B&B, branching on a random violator of the min-W^T solution
                      (the original code's alternative)
    paper_bnb_random_v2  the same B&B, branching on the largest violation of the LP's own optimal
                      solution, no welfare re-optimization, ties at random (§3.2's alternative
                      "with random tie-breaking and that ignores degeneracy": the "twofold" claim)
    lagrangian_bnp    the Lagrangian branch-and-price benchmark (§4.1's "factor of five" claim)

The last two repeat exp_19 (archived) on larger instances: there, on exp_1's small case-study
instances (median 2 s), Lagrangian took 4.8x the paper B&B's total time (6.2x on the hardest
fifth) and random tie-breaking was no slower (0.96x).

Routing is approximate: one VRP (the minimum-cost matching) is solved once per instance, with a
time limit, and shared by all three methods; other truck counts extrapolate its cost. Each method
has its own wall-clock limit and returns its incumbent and bound on reaching it, so runs that hit
the limit are recorded rather than lost. Results are saved after every method.

Job j: size level T_LEVELS[j // N_REPLICATES], replicate j % N_REPLICATES.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from stable_platform_matchings import InstanceGenerator, Optimizer
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions
from stable_platform_matchings.domain.instance import Instance
import stable_platform_matchings.experiments.utils as utils
from stable_platform_matchings.optimization.solvers.dynamic_solvers import DP_KERNEL

BASE_SEED = 20261129
T_LEVELS = [15, 30, 45, 60, 75, 90, 105, 120, 135, 150]  # intermediaries: ~20-300 farmers
N_REPLICATES = 10
N_JOBS = len(T_LEVELS) * N_REPLICATES

# generator calibration: the v2 case-study instances (build_calibration_v2.py, fit_alpha_sigma.py).
# The one farmers file serves as both the full history and the inactivity data: the daily
# inactivity rate is the share of the 14 trucks without farmers on a v2 day.
CALIBRATION_DIR = Path("data/generator_v2")
FARMERS_FULL_CSV_PATH = CALIBRATION_DIR / "farmers.csv"
FARMERS_14_CSV_PATH = CALIBRATION_DIR / "farmers.csv"
INTERMEDIARIES_CSV_PATH = CALIBRATION_DIR / "intermediaries.csv"
ALPHA_JSON_PATH = CALIBRATION_DIR / "alpha.json"
SIGMAS_JSON_PATH = CALIBRATION_DIR / "sigmas.json"
GRAPH_PKL_PATH = Path("data/graph_0-14960_00_new.pickle")

# generated calendar (as in exp_9): the instance is a day of the last cycle, with N_HIST_SETS
# full cycles of history behind it
CYCLE_LENGTH = 14
N_HIST_SETS = 1
N_CYCLES = N_HIST_SETS + 1
INSTANCE_DAYS = list(range(N_HIST_SETS * CYCLE_LENGTH, N_CYCLES * CYCLE_LENGTH))
# instance_farmers takes each intermediary's farmers on the instance day as its status quo, so
# the generator's day-matched historical sets are unused (see exp_9)
HIST_SET_METHOD = "instance_farmers"

# ambiguity and fixed costs: the case study at kappa_dev = kappa_cost = 1 (module docstring)
EPS_BAR = 3.0  # the case study's middle level (its Fig. A2 center panel)
FIXED_COST_TRAVEL_FACTOR = 2.0  # round trip, as case_costs.FIXED_COST_TRAVEL_FACTOR
TREE_TERMINALS = "farmers"  # as run_case_study.TREE_TERMINALS

VRP_MODE = "approximate"
VRP_TIME_LIMIT_SECONDS = 3600
VRP_MIP_GAP = 1e-4
METHOD_TIME_LIMIT_SECONDS = 6 * 3600
# dual simplex for every pricing LP: Gurobi's default may race LP algorithms across threads, and
# the winner (hence the optimal vertex, B&B path and runtime) can depend on machine load
LP_METHOD = 1
# fixed Gurobi thread count for every solve: SLURM may hand a job more CPUs than requested
# (e.g. to satisfy a memory-per-CPU cap), and timings must not depend on that
SOLVER_THREADS = 4
# heuristics first (saved even if a B&B runs long), then the paper's B&B, then the benchmarks
METHODS = ["efficient", "npm_uncapped", "npm_capped", "paper_bnb", "paper_bnb_random",
           "paper_bnb_random_v2", "lagrangian_bnp"]

EXPERIMENT = "exp_18_v2"  # exp_18_gen (archived) used the original calibration and exp_1's costs
RESULTS_DIR = Path("results") / EXPERIMENT


def road_travel_costs(instance: Instance) -> dict[str, float]:
    """
    One-way travel cost (Rp) from each intermediary's base to the mill along the shortest path on
    the full road graph, with the routing's edge weights and unit cost: case_costs.road_travel_costs
    for an Instance that already has its graph.
    """
    mill = instance.entity_id_to_graph_node[instance.mill.id]
    lengths = nx.single_source_dijkstra_path_length(instance.graph.undirected_graph, mill, weight="weight")
    return {t.id: float(lengths[instance.entity_id_to_graph_node[t.id]] * instance.truck_cost_per_m)
            for t in instance.intermediaries}


def fixed_costs(instance: Instance) -> tuple[dict[str, float], dict[str, float]]:
    """sigma_t = F + 2 * travel_t (case_costs.fixed_costs with no noise), and travel_t."""
    travel = road_travel_costs(instance)
    sigma = {t: instance.truck_fixed_cost + FIXED_COST_TRAVEL_FACTOR * c for t, c in travel.items()}
    return sigma, travel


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
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python experiments/scaling/exp_18.py JOB_ID")
    job_id = int(sys.argv[1])
    if not 0 <= job_id < N_JOBS:
        raise SystemExit(f"JOB_ID must be in [0, {N_JOBS - 1}]")

    n_intermediaries = T_LEVELS[job_id // N_REPLICATES]
    replicate = job_id % N_REPLICATES

    # seeding: generator streams (intermediaries, calendar), a sampling stream (instance day)
    # and a solver seed
    seed_sequence = np.random.SeedSequence([BASE_SEED, job_id])
    intermediary_ss, calendar_ss, sampling_ss, optimizer_ss = seed_sequence.spawn(4)
    intermediary_seed = int(intermediary_ss.generate_state(1, dtype=np.uint32)[0])
    calendar_seed = int(calendar_ss.generate_state(1, dtype=np.uint32)[0])
    rng = np.random.default_rng(sampling_ss)
    optimizer_seed = int(optimizer_ss.generate_state(1, dtype=np.uint32)[0])

    day = int(rng.choice(INSTANCE_DAYS))
    print(f"job {job_id}: T = {n_intermediaries}, replicate {replicate}, day {day}")

    # ---- setup: generate intermediaries, calendar and the day's instance (timed, not part of
    # any method)
    t0 = time.perf_counter()
    generator = InstanceGenerator(
        farmers_full_csv_path=FARMERS_FULL_CSV_PATH,
        farmers_14_csv_path=FARMERS_14_CSV_PATH,
        intermediaries_csv_path=INTERMEDIARIES_CSV_PATH,
        graph_pkl_path=GRAPH_PKL_PATH,
        alpha_json_path=ALPHA_JSON_PATH,
        sigmas_json_path=SIGMAS_JSON_PATH,
    )
    generator.gen_intermediaries(n_intermediaries=n_intermediaries, seed=intermediary_seed)
    generator.gen_calendar(n_cycles=N_CYCLES, cycle_length=CYCLE_LENGTH, seed=calendar_seed)
    instance = generator.gen_instance(
        instance_id=f"{EXPERIMENT}_{job_id}", day=day, n_hist_sets=N_HIST_SETS
    )
    instance.set_graph(generator.graph, tree_terminals=TREE_TERMINALS)  # the generator spans "all"
    sigma, travel = fixed_costs(instance)
    het_costs = {t: s - instance.truck_fixed_cost for t, s in sigma.items()}  # routes charge F per truck
    epsilons = {t.id: EPS_BAR for t in instance.intermediaries}
    setup_wall_time = time.perf_counter() - t0
    n_active = len({farmer.intermediary_id for farmer in instance.farmers})
    print(f"{len(instance.farmers)} farmers, {len(instance.intermediaries)} intermediaries "
          f"({n_active} with farmers on day {day}); setup {setup_wall_time:.1f} s")

    # ---- routing: one VRP, shared by all methods (timed separately)
    solver_threads = SOLVER_THREADS
    allocated_cpus = utils.get_solver_threads()  # what SLURM gave the job; recorded, not used
    if allocated_cpus < solver_threads:
        print(f"WARNING: {allocated_cpus} CPUs allocated but {solver_threads} solver threads requested")
    params = OptimizerParams(
        het_costs=het_costs,
        backend="gurobi",
        vrp_mode=VRP_MODE,
        vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=VRP_MIP_GAP,
        threads=solver_threads,
        lp_method=LP_METHOD,
    )
    t0, c0 = time.perf_counter(), time.process_time()
    optimizer = Optimizer(instance=instance, params=params)
    routing_wall_time, routing_cpu_time = time.perf_counter() - t0, time.process_time() - c0
    vrp_log = [dict(record) for record in optimizer.vrp_solver.solve_log]
    print(f"routing {routing_wall_time:.1f} s; VRP log {vrp_log}")

    environment = utils.runtime_environment()
    environment["cpu_model"] = cpu_model()
    environment["dp_kernel"] = DP_KERNEL
    environment["allocated_cpus"] = allocated_cpus
    print("Runtime environment:", json.dumps(environment, indent=2))

    results_path = RESULTS_DIR / f"job_{job_id}"
    results_path.mkdir(parents=True, exist_ok=True)
    save_path = results_path / f"job_{job_id}.json.gz"

    job_payload = utils.JobPayload(
        schema_version=2,  # 2: v2 calibration, case-study costs and eps, npm_capped, B&B benchmarks
        job_id=job_id,
        experiment_metadata={
            "experiment": EXPERIMENT,
            "base_seed": BASE_SEED,
            "job_id": job_id,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "stable_platform_matchings_version": utils.package_version("stable-platform-matchings"),
            "gurobipy_version": utils.package_version("gurobipy"),
            "solver_threads": solver_threads,
            "environment": environment,
            "constants": {
                "t_levels": T_LEVELS,
                "n_replicates": N_REPLICATES,
                "cycle_length": CYCLE_LENGTH,
                "n_cycles": N_CYCLES,
                "n_hist_sets": N_HIST_SETS,
                "instance_days": INSTANCE_DAYS,
                "hist_set_method": HIST_SET_METHOD,
                "calibration_dir": str(CALIBRATION_DIR),
                "eps_bar": EPS_BAR,
                "fixed_cost_travel_factor": FIXED_COST_TRAVEL_FACTOR,
                "tree_terminals": TREE_TERMINALS,
                "truck_fixed_cost": instance.truck_fixed_cost,
                "vrp_mode": VRP_MODE,
                "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
                "vrp_mip_gap": VRP_MIP_GAP,
                "method_time_limit_seconds": METHOD_TIME_LIMIT_SECONDS,
                "lp_method": LP_METHOD,
                "solver_threads": SOLVER_THREADS,
                "methods": METHODS,
            },
        },
        instance={
            "n_intermediaries_level": n_intermediaries,
            "replicate": replicate,
            "day": day,
            "n_farmers": len(instance.farmers),
            "total_quantity": sum(f.quantity for f in instance.farmers),
            "sigma": sigma,
            "travel_cost_to_mill": travel,
            "epsilons": epsilons,
            "n_intermediaries": len(instance.intermediaries),
            "n_active_intermediaries": n_active,
            "intermediary_seed": intermediary_seed,
            "calendar_seed": calendar_seed,
            "optimizer_seed": optimizer_seed,
            "seed_sequence_state": seed_sequence.state,
        },
        timing={
            "setup_wall_time": setup_wall_time,
            "routing_wall_time": routing_wall_time,
            "routing_cpu_time": routing_cpu_time,
            "vrp_solves": vrp_log,
        },
    )

    for method in METHODS:
        options = SolverOptions(
            strategy=method,
            structured_farmer_payments=False,
            dominance_constraints=False,
            hist_set_method=HIST_SET_METHOD,
            pay_unmatched=False,
            seed=optimizer_seed,
            stabilize_final_solution=False,
            time_limit_seconds=METHOD_TIME_LIMIT_SECONDS,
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
        print(f"Saved {method} ({job_payload.n_runs}/{len(METHODS)}): {summary.termination}, "
              f"{wall_time:.1f} s, profit {profit}, rel gap {summary.rel_gap:.2e}")


if __name__ == "__main__":
    main()
