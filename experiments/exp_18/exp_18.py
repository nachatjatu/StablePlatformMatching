"""exp_18: computational scaling of the exact B&B and two heuristics.

Each array job generates one synthetic instance with T intermediaries using the instance
generator (as in exp_9): T intermediaries are sampled from the empirical location KDE, a
two-cycle pickup calendar is drawn for them, and the instance is one random day of the second
cycle, with the first cycle as history. A generated day has ~1.35 farmers per intermediary
(about half the intermediaries have no pickups on a given day), so T = 15..150 gives ~20-300
farmers, covering the paper's Fig. 6 range; the count varies a lot by day. eps_t ~ U[0, 6]
and fixed costs are sampled as in exp_1. The instance is solved with three methods on the same
node:

    efficient     fix the minimum-cost (efficient) matching, optimize payments (§4.3)
    npm_uncapped  network-prioritized matching, uncapped
    paper_bnb     the exact branch-and-bound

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

DATA_DIR = Path("data")
FARMERS_FULL_CSV_PATH = DATA_DIR / "farmers.csv"
FARMERS_14_CSV_PATH = DATA_DIR / "farmers_14.csv"
INTERMEDIARIES_CSV_PATH = DATA_DIR / "intermediaries.csv"
GRAPH_PKL_PATH = DATA_DIR / "graph_0-14960_00_new.pickle"
ALPHA_JSON_PATH = DATA_DIR / "precomputed_alpha.json"
SIGMAS_JSON_PATH = DATA_DIR / "precomputed_sigmas.json"

# generated calendar (as in exp_9): the instance is a day of the last cycle, with N_HIST_SETS
# full cycles of history behind it
CYCLE_LENGTH = 14
N_HIST_SETS = 1
N_CYCLES = N_HIST_SETS + 1
INSTANCE_DAYS = list(range(N_HIST_SETS * CYCLE_LENGTH, N_CYCLES * CYCLE_LENGTH))
# instance_farmers takes each intermediary's farmers on the instance day as its status quo, so
# the generator's day-matched historical sets are unused (see exp_9)
HIST_SET_METHOD = "instance_farmers"

# epsilons and fixed costs: identical to exp_1 (farmer quantities come from the generator)
MIN_EPSILON = 0.0
MAX_EPSILON = 6.0
HET_COST_MEAN = 0.0
HET_COST_SD = 100_000.0

VRP_MODE = "approximate"
VRP_TIME_LIMIT_SECONDS = 3600
VRP_MIP_GAP = 1e-4
METHOD_TIME_LIMIT_SECONDS = 6 * 3600
# 0 = run B&B to proven optimality. A relative threshold (exp_1 uses 1e-4) divides by the profit,
# which the shared routing cost shifts, so B&B time would depend on VRP quality; pruning is absolute.
EARLY_STOP_THRESHOLD = 0.0
# dual simplex for every pricing LP: Gurobi's default may race LP algorithms across threads, and
# the winner (hence the optimal vertex, B&B path and runtime) can depend on machine load
LP_METHOD = 1
# fixed Gurobi thread count for every solve: SLURM may hand a job more CPUs than requested
# (e.g. to satisfy a memory-per-CPU cap), and timings must not depend on that
SOLVER_THREADS = 4
METHODS = ["efficient", "npm_uncapped", "paper_bnb"]  # heuristics first: saved even if B&B runs long

EXPERIMENT = "exp_18_gen"  # results/exp_18 is the earlier merged-day design
RESULTS_DIR = Path("results") / EXPERIMENT


def sample_epsilons(instance: Instance, rng: np.random.Generator) -> dict[str, float]:
    """Sample an epsilon for every intermediary (as in exp_1)."""
    return {
        intermediary.id: float(rng.uniform(MIN_EPSILON, MAX_EPSILON))
        for intermediary in instance.intermediaries
    }


def perturb_het_costs(instance: Instance, rng: np.random.Generator) -> dict[str, float]:
    """Sample heterogeneous costs for every intermediary (as in exp_1)."""
    return {
        intermediary.id: float(
            4.0 * instance.dist_to_mill[intermediary.id] + rng.normal(HET_COST_MEAN, HET_COST_SD)
        )
        for intermediary in instance.intermediaries
    }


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
        raise SystemExit("Usage: python experiments/exp_18/exp_18.py JOB_ID")
    job_id = int(sys.argv[1])
    if not 0 <= job_id < N_JOBS:
        raise SystemExit(f"JOB_ID must be in [0, {N_JOBS - 1}]")

    n_intermediaries = T_LEVELS[job_id // N_REPLICATES]
    replicate = job_id % N_REPLICATES

    # seeding: generator streams (intermediaries, calendar), a sampling stream (instance day,
    # epsilons, fixed costs) and a solver seed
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
    epsilons = sample_epsilons(instance, rng)
    het_costs = perturb_het_costs(instance, rng)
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
        schema_version=1,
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
                "min_epsilon": MIN_EPSILON,
                "max_epsilon": MAX_EPSILON,
                "het_cost_mean": HET_COST_MEAN,
                "het_cost_sd": HET_COST_SD,
                "vrp_mode": VRP_MODE,
                "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
                "vrp_mip_gap": VRP_MIP_GAP,
                "method_time_limit_seconds": METHOD_TIME_LIMIT_SECONDS,
                "early_stop_threshold": EARLY_STOP_THRESHOLD,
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
            early_stop_threshold=EARLY_STOP_THRESHOLD,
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
