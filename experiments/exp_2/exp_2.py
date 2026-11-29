"""exp_2: platform outcomes vs. a common ambiguity level epsilon.

Each array job samples one semi-synthetic instance and solves it at every
epsilon in EPSILONS (the same epsilon for every intermediary), so each epsilon
level has one solve per job and solves are paired across epsilon levels.

The instance for job j is exp_1_exact's job j, run 0: same seed, same farmer
quantities and heterogeneous costs. exp_1's per-intermediary epsilon draws are
made and discarded so the random stream stays aligned with exp_1.
"""
from __future__ import annotations

import json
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

BASE_SEED = 20260806  # exp_1's seed
RUN_INDEX = 0  # seed run index: matches exp_1_exact run 0
MIN_QUANTITY = 0.1
MAX_QUANTITY = 9.0
MAX_PERTURB = 0.5
EXP_1_MIN_EPSILON = 0.0  # exp_1's epsilon range, only to keep the random stream aligned
EXP_1_MAX_EPSILON = 6.0
HET_COST_MEAN = 0.0
HET_COST_SD = 100_000.0
VRP_MODE = "exact"
VRP_TIME_LIMIT_SECONDS = 1800
VRP_MIP_GAP = 1e-4  # relative gap for VRP solves; Gurobi's default MIPGap
EARLY_STOP_THRESHOLD = 1e-4  # relative B&B gap at which solves stop; matches VRP_MIP_GAP
EPSILONS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
RESULTS_DIR = Path("results") / "exp_2_sweep"


def perturb_quantities(
    instance: Instance,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Perturb, round down, and clip each farmer's quantity."""
    quantities = {}

    for farmer in instance.farmers:
        perturbation = rng.uniform(-MAX_PERTURB, MAX_PERTURB)
        perturbed = farmer.quantity + perturbation
        rounded_down = np.floor(perturbed * 10.0) / 10.0
        clipped = np.clip(
            rounded_down,
            MIN_QUANTITY,
            MAX_QUANTITY,
        )

        quantities[farmer.id] = float(clipped)

    return quantities


def skip_exp_1_epsilon_draws(
    instance: Instance,
    rng: np.random.Generator,
) -> None:
    """Make (and discard) exp_1's per-intermediary epsilon draws."""
    for _ in instance.intermediaries:
        rng.uniform(EXP_1_MIN_EPSILON, EXP_1_MAX_EPSILON)


def common_epsilons(
    instance: Instance,
    epsilon: float,
) -> dict[str, float]:
    """Give every intermediary the same epsilon."""
    return {
        intermediary.id: float(epsilon)
        for intermediary in instance.intermediaries
    }


def perturb_het_costs(
    instance: Instance,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Sample heterogeneous costs for every intermediary."""
    return {
        intermediary.id: float(
            4.0 * instance.dist_to_mill[intermediary.id]
            + rng.normal(HET_COST_MEAN, HET_COST_SD)
        )
        for intermediary in instance.intermediaries
    }


VARIANTS = {
    # name: (structured_farmer_payments, dominance_constraints, pay_unmatched)
    "vanilla_no_pay": (False, False, False),
    "vanilla_pay": (False, False, True),
    "structured_no_pay": (True, False, False),
    "structured_pay": (True, False, True),
    "dominance_no_pay": (False, True, False),
    "dominance_pay": (False, True, True),
}


def run_job(
    *,
    job_id: int,
    instance_paths: list[Path],
    graph: Any,
    solver_threads: int,
):
    """Sample one instance and yield a run payload for each epsilon in EPSILONS."""

    # set random seeding
    print("Setting random seeding...")
    seed_sequence = np.random.SeedSequence(
        [BASE_SEED, job_id, RUN_INDEX]
    )
    sampling_seed_sequence, optimizer_seed_sequence = (
        seed_sequence.spawn(2)
    )
    rng = np.random.default_rng(sampling_seed_sequence)
    optimizer_seed = int(
        optimizer_seed_sequence.generate_state(
            1,
            dtype=np.uint32,
        )[0]
    )

    # load instance and perturb quantities
    print("Loading instance...")
    instance_index = int(rng.integers(len(instance_paths)))
    instance_path = instance_paths[instance_index]
    initial_instance = Instance.from_yaml(instance_path)
    quantities = perturb_quantities(
        instance=initial_instance,
        rng=rng,
    )
    instance = Instance.from_yaml(
        instance_path,
        force_quantities=quantities,
    )
    print(f"Loaded instance {instance_path}, setting graph...")
    instance.set_graph(RoadGraph(graph))

    # sample inputs
    print("Sampling inputs...")
    skip_exp_1_epsilon_draws(
        instance=instance,
        rng=rng,
    )
    het_costs = perturb_het_costs(
        instance=instance,
        rng=rng,
    )

    # initialize optimizer
    print("Initializing optimizer...")
    params = OptimizerParams(
        het_costs=het_costs,
        backend="gurobi",
        vrp_mode=VRP_MODE,
        vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=VRP_MIP_GAP,
        threads=solver_threads
    )
    optimizer = Optimizer(
        instance=instance,
        params=params,
    )

    for epsilon_index, epsilon in enumerate(EPSILONS):
        epsilons = common_epsilons(instance, epsilon)

        summaries = {}
        for name, (structured, dominance, pay_unmatched) in VARIANTS.items():
            print(f"Solving {name}, epsilon = {epsilon}...")
            options = SolverOptions(
                strategy="paper_bnb",
                structured_farmer_payments=structured,
                dominance_constraints=dominance,
                early_stop_threshold=EARLY_STOP_THRESHOLD,
                hist_set_method="instance_farmers",
                pay_unmatched=pay_unmatched,
                seed=optimizer_seed,
                stabilize_final_solution=True
            )
            summary = optimizer.solve(options, epsilons=epsilons)
            summaries[f"summary_{name}"] = summary.return_dict()

        yield {
            "schema_version": 1,
            "metadata": {
                "run_index": epsilon_index,
                "epsilon": float(epsilon),
                "seed_run_index": RUN_INDEX,
                "optimizer_seed": optimizer_seed,
                "seed_sequence_state": seed_sequence.state,
                "sampling_seed_sequence_state": (
                    sampling_seed_sequence.state
                ),
                "optimizer_seed_sequence_state": (
                    optimizer_seed_sequence.state
                ),
                "instance_file": instance_path.name,
                "instance_index": instance_index,
            },
            # epsilons and het_costs are recorded by the summary itself
            # (summary.params); farmer quantities by its instance_snapshot.
            **summaries,
        }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python experiment.py JOB_ID")

    job_id = int(sys.argv[1])

    # get data paths
    data_path = Path("data")
    instances_path = data_path / "anon_14_day_instances"
    graph_path = data_path / "graph_0-14960_00_new.pickle"

    # check if data is well-formed
    if not instances_path.is_dir():
        raise FileNotFoundError(f"Instance directory does not exist: {instances_path}")
    if not graph_path.is_file():
        raise FileNotFoundError(f"Graph file does not exist: {graph_path}")

    # load instance paths
    instance_paths = sorted(
        path for path in instances_path.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".yaml", ".yml"}
        and not path.name.startswith("aggregate")
    )
    if not instance_paths:
        raise FileNotFoundError(f"No YAML instance files found in {instances_path}")

    # make results path
    results_path = RESULTS_DIR / f"job_{job_id}"
    results_path.mkdir(parents=True, exist_ok=True)

    with graph_path.open("rb") as file:
        graph = pickle.load(file)

    solver_threads = utils.get_solver_threads()
    environment = utils.runtime_environment()
    print("Runtime environment:", json.dumps(environment, indent=2))

    experiment_metadata = {
        "experiment": "exp_2",
        "design": "epsilon_sweep",
        "base_seed": BASE_SEED,
        "job_id": job_id,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "stable_platform_matchings_version": utils.package_version(
            "stable-platform-matchings"
        ),
        "gurobipy_version": utils.package_version("gurobipy"),
        "solver_threads": solver_threads,
        "environment": environment,
        "constants": {
            "seed_run_index": RUN_INDEX,
            "epsilons": EPSILONS,
            "min_quantity": MIN_QUANTITY,
            "max_quantity": MAX_QUANTITY,
            "max_perturb": MAX_PERTURB,
            "exp_1_min_epsilon": EXP_1_MIN_EPSILON,
            "exp_1_max_epsilon": EXP_1_MAX_EPSILON,
            "het_cost_mean": HET_COST_MEAN,
            "het_cost_sd": HET_COST_SD,
            "vrp_mode": VRP_MODE,
            "vrp_time_limit_seconds": (
                VRP_TIME_LIMIT_SECONDS
            ),
            "vrp_mip_gap": VRP_MIP_GAP,
            "early_stop_threshold": EARLY_STOP_THRESHOLD,
        },
    }

    save_path = results_path / f"job_{job_id}.json.gz"

    job_payload = utils.JobPayload(
        schema_version=1,
        job_id=job_id,
        experiment_metadata=experiment_metadata,
    )

    for run_payload in run_job(
        job_id=job_id,
        instance_paths=instance_paths,
        graph=graph,
        solver_threads=solver_threads,
    ):
        # format results for correctness
        job_payload.add_run(run_payload)
        job_payload.save(save_path)

        epsilon = run_payload["metadata"]["epsilon"]
        print(f"Saved epsilon {epsilon:g} ({job_payload.n_runs}/{len(EPSILONS)}) to {save_path}")


if __name__ == "__main__":
    main()
