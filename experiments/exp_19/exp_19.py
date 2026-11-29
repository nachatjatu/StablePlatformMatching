"""exp_19: the paper's B&B against the Lagrangian branch-and-price benchmark (§4.1).

§4.1 claims that one matching-oracle call per node "reduces runtime by at least a factor of five
compared to a Lagrangian relaxation benchmark", and that minimum-intermediary-welfare tie-breaking
"delivers nearly a twofold speedup relative to random tie-breaking". Job j takes exp_1_exact's ten
case-study instances of job j (runs 0-9: same day, quantities, epsilons, fixed costs and solver
seed), so the 196 jobs cover exp_1's 1960 instances, including the 384 "hard" ones of Table 1.
Each instance is solved with:

    paper_bnb         the paper's B&B (largest-violation branching, min-W^T tie-breaking)
    paper_bnb_random  the same B&B with random tie-breaking
    lagrangian_bnp    the Lagrangian branch-and-price benchmark

Routing is exact, as in exp_1: the VRPs behind the matching costs are solved once per instance and
shared by all methods (timed separately). Every method runs to proven optimality with its own
wall-clock limit, on the same node with the same thread count and LP method.
"""
from __future__ import annotations

import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

from stable_platform_matchings import Optimizer
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph
from stable_platform_matchings.optimization.solvers.dynamic_solvers import DP_KERNEL
import stable_platform_matchings.experiments.utils as utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp_1"))
import exp_1  # noqa: E402  (exp_1's sampling, so instances match exp_1_exact exactly)

N_JOBS = 196
N_RUNS = exp_1.N_RUNS  # exp_1_exact runs 0-9 of job j
VRP_MODE = "exact"
VRP_TIME_LIMIT_SECONDS = exp_1.VRP_TIME_LIMIT_SECONDS
VRP_MIP_GAP = exp_1.VRP_MIP_GAP
EARLY_STOP_THRESHOLD = 0.0  # proven optimality for every method
METHOD_TIME_LIMIT_SECONDS = 3600
LP_METHOD = 1  # dual simplex: repeatable LPs (see exp_18)
SOLVER_THREADS = 4
METHODS = ["paper_bnb", "paper_bnb_random", "lagrangian_bnp"]

RESULTS_DIR = Path("results") / "exp_19"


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
        raise SystemExit("Usage: python experiments/exp_19/exp_19.py JOB_ID")
    job_id = int(sys.argv[1])
    if not 0 <= job_id < N_JOBS:
        raise SystemExit(f"JOB_ID must be in [0, {N_JOBS - 1}]")

    data_path = Path("data")
    instance_paths = sorted(
        path for path in (data_path / "anon_14_day_instances").iterdir()
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}
        and not path.name.startswith("aggregate")
    )
    with (data_path / "graph_0-14960_00_new.pickle").open("rb") as file:
        graph = pickle.load(file)

    allocated_cpus = utils.get_solver_threads()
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
            "experiment": "exp_19",
            "base_seed": exp_1.BASE_SEED,
            "job_id": job_id,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "stable_platform_matchings_version": utils.package_version("stable-platform-matchings"),
            "gurobipy_version": utils.package_version("gurobipy"),
            "solver_threads": SOLVER_THREADS,
            "environment": environment,
            "constants": {
                "n_runs": N_RUNS,
                "vrp_mode": VRP_MODE,
                "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
                "vrp_mip_gap": VRP_MIP_GAP,
                "early_stop_threshold": EARLY_STOP_THRESHOLD,
                "method_time_limit_seconds": METHOD_TIME_LIMIT_SECONDS,
                "lp_method": LP_METHOD,
                "solver_threads": SOLVER_THREADS,
                "methods": METHODS,
            },
        },
    )

    for run_index in range(N_RUNS):
        # sampling: identical to exp_1.run_one for (job_id, run_index)
        seed_sequence = np.random.SeedSequence([exp_1.BASE_SEED, job_id, run_index])
        sampling_seed_sequence, optimizer_seed_sequence = seed_sequence.spawn(2)
        rng = np.random.default_rng(sampling_seed_sequence)
        optimizer_seed = int(optimizer_seed_sequence.generate_state(1, dtype=np.uint32)[0])

        instance_index = int(rng.integers(len(instance_paths)))
        instance_path = instance_paths[instance_index]
        quantities = exp_1.perturb_quantities(instance=Instance.from_yaml(instance_path), rng=rng)
        instance = Instance.from_yaml(instance_path, force_quantities=quantities)
        instance.set_graph(RoadGraph(graph))
        epsilons = exp_1.sample_epsilons(instance=instance, rng=rng)
        het_costs = exp_1.perturb_het_costs(instance=instance, rng=rng)
        print(f"job {job_id} run {run_index}: {instance_path.name}, {len(instance.farmers)} farmers")

        # routing: exact VRPs, solved once and shared by all methods (timed separately)
        params = OptimizerParams(
            het_costs=het_costs,
            backend="gurobi",
            vrp_mode=VRP_MODE,
            vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
            vrp_mip_gap=VRP_MIP_GAP,
            threads=SOLVER_THREADS,
            lp_method=LP_METHOD,
        )
        t0, c0 = time.perf_counter(), time.process_time()
        optimizer = Optimizer(instance=instance, params=params)
        routing_wall_time, routing_cpu_time = time.perf_counter() - t0, time.process_time() - c0
        instance_record = {
            "run_index": run_index,
            "instance_file": instance_path.name,
            "instance_index": instance_index,
            "n_farmers": len(instance.farmers),
            "n_intermediaries": len(instance.intermediaries),
            "optimizer_seed": optimizer_seed,
            "seed_sequence_state": seed_sequence.state,
            "routing_wall_time": routing_wall_time,
            "routing_cpu_time": routing_cpu_time,
            "vrp_solves": [dict(record) for record in optimizer.vrp_solver.solve_log],
        }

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
                "instance": instance_record,
                "method": method,
                "wall_time": wall_time,
                "cpu_time": cpu_time,
                "termination": summary.termination,
                "summary": summary.return_dict(),
            })
            job_payload.save(save_path)
            profit = (
                f"{summary.platform_solve_result.platform_profit:.0f}"
                if summary.platform_solve_result is not None else "none"
            )
            print(f"Saved run {run_index} {method} ({job_payload.n_runs}/{N_RUNS * len(METHODS)}): "
                  f"{summary.termination}, {wall_time:.1f} s, profit {profit}, "
                  f"oracle calls {summary.total_oracle_calls}")


if __name__ == "__main__":
    main()
