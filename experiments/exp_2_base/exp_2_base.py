"""
exp_2_base: exp_2's three no-pay solves on the 14 observed (base) instances, with no perturbation.

These give the "Average (observed)" lines in the exp_2 figures. One job per (instance, epsilon):
job_id = instance_index * len(EPSILONS) + epsilon_index, so 14 x 10 = 140 jobs.

Differences from exp_2:
  - farmer quantities are the recorded ones (no perturbation, rounding or clipping);
  - heterogeneous costs are the noise-free mean, 4 * dist_to_mill (exp_2 adds N(0, 100k) noise);
  - every intermediary gets the same epsilon, swept over all of EPSILONS rather than sampled.
  - only the no-pay solves (vanilla, structured, dominance) are run.
Solver options are identical to exp_2 (exact VRPs, 1800 s limit, MIP gap 1e-4, early stop 1e-4).
Results are saved in exp_2's run format, without the pay keys, to results/exp_2_base_exact
(the older approximate-VRP results stay in results/exp_2_base).
"""

from __future__ import annotations

import pickle
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from stable_platform_matchings import Optimizer
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph
import stable_platform_matchings.experiments.utils as utils

BASE_SEED = 20261124
RESULTS_DIR = "exp_2_base_exact"
VRP_MODE = "exact"
VRP_TIME_LIMIT_SECONDS = 1800
VRP_MIP_GAP = 1e-4  # matches exp_2
EARLY_STOP_THRESHOLD = 1e-4  # matches exp_2
EPSILONS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
HET_COST_PER_DIST = 4.0  # exp_2's het cost mean: 4 * dist_to_mill (+ zero-mean noise there)

# exp_2's no-pay solves only (the base averages are drawn for no pay unmatched only):
# (summary key, structured_farmer_payments, dominance_constraints, pay_unmatched, early_stop)
SOLVES = [
    ("summary_vanilla_no_pay", False, False, False, EARLY_STOP_THRESHOLD),
    ("summary_structured_no_pay", True, False, False, EARLY_STOP_THRESHOLD),
    ("summary_dominance_no_pay", False, True, False, EARLY_STOP_THRESHOLD),
]


def instance_paths(instances_path: Path) -> list[Path]:
    """The 14 daily instances, in the same (sorted) order as exp_2."""
    paths = sorted(
        path for path in instances_path.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".yaml", ".yml"}
        and not path.name.startswith("aggregate")
    )
    if not paths:
        raise FileNotFoundError(f"No YAML instance files found in {instances_path}")
    return paths


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python exp_2_base.py JOB_ID")
    job_id = int(sys.argv[1])

    data_path = Path("data")
    instances_path = data_path / "anon_14_day_instances"
    graph_path = data_path / "graph_0-14960_00_new.pickle"
    if not instances_path.is_dir():
        raise FileNotFoundError(f"Instance directory does not exist: {instances_path}")
    if not graph_path.is_file():
        raise FileNotFoundError(f"Graph file does not exist: {graph_path}")

    paths = instance_paths(instances_path)
    n_jobs = len(paths) * len(EPSILONS)
    if not 0 <= job_id < n_jobs:
        raise SystemExit(f"JOB_ID must be in [0, {n_jobs - 1}], got {job_id}")
    instance_index, epsilon_index = divmod(job_id, len(EPSILONS))
    instance_path = paths[instance_index]
    epsilon = float(EPSILONS[epsilon_index])

    results_path = Path("results") / RESULTS_DIR / f"job_{job_id}"
    results_path.mkdir(parents=True, exist_ok=True)
    save_path = results_path / f"job_{job_id}.json.gz"

    print(f"Loading base instance {instance_path} (epsilon = {epsilon})...")
    instance = Instance.from_yaml(instance_path)
    with graph_path.open("rb") as file:
        graph = pickle.load(file)
    instance.set_graph(RoadGraph(graph))

    het_costs = {
        intermediary.id: HET_COST_PER_DIST * float(instance.dist_to_mill[intermediary.id])
        for intermediary in instance.intermediaries
    }
    epsilons = {intermediary.id: epsilon for intermediary in instance.intermediaries}

    optimizer_seed = int(
        np.random.SeedSequence([BASE_SEED, instance_index, epsilon_index]).generate_state(1, dtype=np.uint32)[0]
    )
    solver_threads = utils.get_solver_threads()
    environment = utils.runtime_environment()
    optimizer = Optimizer(
        instance=instance,
        params=OptimizerParams(
            het_costs=het_costs,
            backend="gurobi",
            vrp_mode=VRP_MODE,
            vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
            vrp_mip_gap=VRP_MIP_GAP,
            threads=solver_threads,
        ),
    )

    run: dict[str, Any] = {
        "schema_version": 1,
        "metadata": {
            "run_index": 0,
            "optimizer_seed": optimizer_seed,
            "instance_file": instance_path.name,
            "instance_index": instance_index,
            "epsilon": epsilon,
            "base_instance": True,
        },
    }
    for key, structured, dominance, pay_unmatched, early_stop in SOLVES:
        print(f"Solving {key}...")
        options = SolverOptions(
            strategy="paper_bnb",
            structured_farmer_payments=structured,
            dominance_constraints=dominance,
            early_stop_threshold=float(early_stop),
            hist_set_method="instance_farmers",
            pay_unmatched=pay_unmatched,
            seed=optimizer_seed,
            stabilize_final_solution=True,
        )
        run[key] = optimizer.solve(options, epsilons=epsilons).return_dict()

    job_payload = utils.JobPayload(
        schema_version=1,
        job_id=job_id,
        experiment_metadata={
            "experiment": "exp_2_base",
            "base_seed": BASE_SEED,
            "job_id": job_id,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "stable_platform_matchings_version": utils.package_version("stable-platform-matchings"),
            "gurobipy_version": utils.package_version("gurobipy"),
            "solver_threads": solver_threads,
            "environment": environment,
            "constants": {
                "epsilons": EPSILONS,
                "het_cost_per_dist": HET_COST_PER_DIST,
                "vrp_mode": VRP_MODE,
                "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
                "vrp_mip_gap": VRP_MIP_GAP,
                "early_stop_threshold": EARLY_STOP_THRESHOLD,
            },
        },
    )
    job_payload.add_run(run)
    job_payload.save(save_path)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
