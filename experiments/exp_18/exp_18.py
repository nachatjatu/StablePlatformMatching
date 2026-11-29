"""exp_18: computational scaling of the exact B&B and two heuristics.

Each array job builds one instance by merging k randomly chosen observed days (real farmer
locations, quantities and relationships; each day's intermediaries kept as distinct
intermediaries), perturbs it as in exp_1 (quantities, eps_t ~ U[0, 6], fixed costs), and solves
it with three methods on the same node:

    efficient     fix the minimum-cost (efficient) matching, optimize payments (§4.3)
    npm_uncapped  network-prioritized matching, uncapped
    paper_bnb     the exact branch-and-bound

Routing is approximate: one VRP (the minimum-cost matching) is solved once per instance, with a
time limit, and shared by all three methods; other truck counts extrapolate its cost. Each method
has its own wall-clock limit and returns its incumbent and bound on reaching it, so runs that hit
the limit are recorded rather than lost. Results are saved after every method.

Job j: size level K_LEVELS[j // N_REPLICATES], replicate j % N_REPLICATES.
"""
from __future__ import annotations

import json
import pickle
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stable_platform_matchings import Optimizer
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph
import stable_platform_matchings.experiments.utils as utils
from stable_platform_matchings.optimization.solvers.dynamic_solvers import DP_KERNEL

BASE_SEED = 20261129
K_LEVELS = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # merged days: ~23-210 farmers, the paper's Fig. 6 range
N_REPLICATES = 10
N_JOBS = len(K_LEVELS) * N_REPLICATES

# perturbations: identical to exp_1
MIN_QUANTITY = 0.1
MAX_QUANTITY = 9.0
MAX_PERTURB = 0.5
MIN_EPSILON = 0.0
MAX_EPSILON = 6.0
HET_COST_MEAN = 0.0
HET_COST_SD = 100_000.0

VRP_MODE = "approximate"
VRP_TIME_LIMIT_SECONDS = 3600
VRP_MIP_GAP = 1e-4
METHOD_TIME_LIMIT_SECONDS = 4 * 3600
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

RESULTS_DIR = Path("results") / "exp_18"


def perturb_quantities(instance: Instance, rng: np.random.Generator) -> dict[str, float]:
    """Perturb, round down, and clip each farmer's quantity (as in exp_1)."""
    quantities = {}
    for farmer in instance.farmers:
        perturbed = farmer.quantity + rng.uniform(-MAX_PERTURB, MAX_PERTURB)
        rounded_down = np.floor(perturbed * 10.0) / 10.0
        quantities[farmer.id] = float(np.clip(rounded_down, MIN_QUANTITY, MAX_QUANTITY))
    return quantities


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


def merge_days(day_paths: list[Path]) -> dict[str, Any]:
    """
    Merge daily instance files into one instance dict.

    Farmer IDs are unique across days. The same intermediaries appear every day, so each day's
    intermediaries get a day suffix and stay distinct, each with that day's historical routes.
    """
    farmers, intermediaries, mills = [], [], None
    for path in day_paths:
        with path.open("r") as file:
            day = yaml.safe_load(file)
        suffix = "_" + path.stem
        for farmer in day["farmers"]:
            farmers.append({**farmer, "intermediary_id": farmer["intermediary_id"] + suffix})
        for intermediary in day["intermediaries"]:
            intermediaries.append(
                {**intermediary, "intermediary_id": intermediary["intermediary_id"] + suffix}
            )
        mills = mills if mills is not None else day["mills"]

    farmer_ids = [farmer["farmer_id"] for farmer in farmers]
    if len(set(farmer_ids)) != len(farmer_ids):
        raise ValueError("Farmer IDs collide across the merged days.")

    return {
        "instance_id": "merged_" + "+".join(path.stem for path in day_paths),
        "farmers": farmers,
        "intermediaries": intermediaries,
        "mills": mills,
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

    k = K_LEVELS[job_id // N_REPLICATES]
    replicate = job_id % N_REPLICATES

    data_path = Path("data")
    day_paths_all = sorted((data_path / "anon_14_day_instances").glob("2020-*.yaml"))
    graph_path = data_path / "graph_0-14960_00_new.pickle"
    if len(day_paths_all) != 14:
        raise FileNotFoundError(f"Expected 14 daily instances, found {len(day_paths_all)}")

    # seeding: sampling stream (days, perturbations) and a solver seed
    seed_sequence = np.random.SeedSequence([BASE_SEED, job_id])
    sampling_seed_sequence, optimizer_seed_sequence = seed_sequence.spawn(2)
    rng = np.random.default_rng(sampling_seed_sequence)
    optimizer_seed = int(optimizer_seed_sequence.generate_state(1, dtype=np.uint32)[0])

    day_indices = sorted(rng.choice(len(day_paths_all), size=k, replace=False).tolist())
    day_paths = [day_paths_all[i] for i in day_indices]
    print(f"job {job_id}: k = {k}, replicate {replicate}, days {[p.stem for p in day_paths]}")

    # ---- setup: merge, perturb, attach road graph (timed, not part of any method)
    t0 = time.perf_counter()
    merged = merge_days(day_paths)
    quantities = perturb_quantities(Instance.from_dict(merged), rng)
    instance = Instance.from_dict(merged, force_quantities=quantities)
    with graph_path.open("rb") as file:
        graph = pickle.load(file)
    instance.set_graph(RoadGraph(graph))
    epsilons = sample_epsilons(instance, rng)
    het_costs = perturb_het_costs(instance, rng)
    setup_wall_time = time.perf_counter() - t0
    print(f"{len(instance.farmers)} farmers, {len(instance.intermediaries)} intermediaries; "
          f"setup {setup_wall_time:.1f} s")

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
            "experiment": "exp_18",
            "base_seed": BASE_SEED,
            "job_id": job_id,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "stable_platform_matchings_version": utils.package_version("stable-platform-matchings"),
            "gurobipy_version": utils.package_version("gurobipy"),
            "solver_threads": solver_threads,
            "environment": environment,
            "constants": {
                "k_levels": K_LEVELS,
                "n_replicates": N_REPLICATES,
                "min_quantity": MIN_QUANTITY,
                "max_quantity": MAX_QUANTITY,
                "max_perturb": MAX_PERTURB,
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
            "k": k,
            "replicate": replicate,
            "days": [path.stem for path in day_paths],
            "n_farmers": len(instance.farmers),
            "n_intermediaries": len(instance.intermediaries),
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
            hist_set_method="instance_farmers",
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
