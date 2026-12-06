"""
exp_17: intermediary heterogeneity and departures from the efficient matching.

Each job is one synthetic instance, solved in every cell of a grid over three dials:

  - strength eps_bar: the average ambiguity level across intermediaries (tons);
  - network spread kappa_net: eps_t = max(a + (kappa_net - 1) * (n_t - n_bar), 0),
    with a chosen so that mean(eps_t) = eps_bar. eps_t is not capped at truck capacity
    (the capped version is results/exp_17 on the cluster; locally archived as
    results/archive/superseded/exp_17_capped), so only the floor at 0 can bind. Deviation potential rho_t = n_t + eps_t
    then has mean n_bar + eps_bar in every cell. kappa_net = 1 gives everyone eps_bar,
    0 equalizes rho, 2 doubles the existing differences (up to clipping);
  - cost spread kappa_cost: het_t(kappa_cost) = het_bar + kappa_cost * (het_t - het_bar).
    The truck fixed cost is common to all, so this is the same as stretching the full
    fixed cost sigma_t = truck_fixed_cost + het_t around its mean.

Grid A: eps_bar in {1, 3, 5, 7} x kappa_net in {0, 0.5, 1, 1.5, 2}, kappa_cost = 1.
Grid B: eps_bar = 3 x kappa_net as above x kappa_cost in {0, 0.5, 1.5, 2} (kappa_cost = 1
is already in grid A).

Instances. Instance i uses day i mod 14 (so days are balanced) and exp_2's synthetic
recipe with its own seed: farmer quantities perturbed by U[-0.5, 0.5], rounded down to
0.1 t and clipped to [0.1, 9]; het costs 4 * dist_to_mill + N(0, 100k). Every cell of a
job uses the same instance, so cells are paired. The kappa_net = 1, kappa_cost = 1 cells
are exp_2's common-epsilon design and should match exp_2_exact in distribution.

Routing costs depend only on the number of trucks, so the exact VRPs are solved once per
job and reused across all cells (Optimizer.set_het_costs swaps fixed costs).

Every cell is one paper_bnb solve with no payments to unmatched intermediaries, using the
same options as exp_2's vanilla no-pay solve. Cells in PAY_CHECK_KAPPA_NET also get a
pay-unmatched solve as a sanity check (Corollary 1: it should always be efficient).

Results are checkpointed after every cell; rerunning a job skips cells already saved.

Usage: python experiments/exp_17/exp_17.py JOB_ID {A,B}
"""

from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

from stable_platform_matchings import Optimizer
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method
from stable_platform_matchings.graphs.road_graphs import RoadGraph
import stable_platform_matchings.experiments.utils as utils

EXPERIMENT = "exp_17_uncapped"  # results/exp_17 holds the earlier run with eps_t capped at K_t
N_INSTANCES = 140  # 10 per day: instance i uses day i mod 14
BASE_SEED = 20261127

# synthetic-instance recipe, as in exp_2
MIN_QUANTITY = 0.1
MAX_QUANTITY = 9.0
MAX_PERTURB = 0.5
HET_COST_PER_DIST = 4.0
HET_COST_SD = 100_000.0

# solver settings, as in exp_2
VRP_MODE = "exact"
VRP_TIME_LIMIT_SECONDS = 1800
VRP_MIP_GAP = 1e-4  # relative gap for VRP solves; Gurobi's default MIPGap
EARLY_STOP_THRESHOLD = 1e-4  # relative B&B gap at which solves stop

HIST_SET_METHOD = "instance_farmers"  # must match the solves: n_t is computed under it

KAPPA_NETS = [0.0, 0.5, 1.0, 1.5, 2.0]
GRIDS: dict[str, list[tuple[float, float, float]]] = {
    # (eps_bar, kappa_net, kappa_cost)
    "A": [
        (eps_bar, kappa_net, 1.0)
        for eps_bar in [1.0, 3.0, 5.0, 7.0]
        for kappa_net in KAPPA_NETS
    ],
    "B": [
        (3.0, kappa_net, kappa_cost)
        for kappa_cost in [0.0, 0.5, 1.5, 2.0]
        for kappa_net in KAPPA_NETS
    ],
}
# cells with these kappa_net values (and kappa_cost = 1) also get a pay-unmatched solve
PAY_CHECK_KAPPA_NET = {2.0}

BISECTION_TOL = 1e-10
EPS_SNAP_TOL = 1e-9  # epsilons within this of 0 are set exactly to 0


def sample_instance(
    instance_id: int,
    instance_paths: list[Path],
    graph: Any,
) -> dict[str, Any]:
    """
    Build synthetic instance `instance_id`: day instance_id mod 14, perturbed farmer
    quantities, and het costs 4 * dist_to_mill + N(0, HET_COST_SD), all from a seed that
    depends only on BASE_SEED and instance_id.
    """
    seed_sequence = np.random.SeedSequence([BASE_SEED, instance_id])
    sampling_seed_sequence, optimizer_seed_sequence = seed_sequence.spawn(2)
    rng = np.random.default_rng(sampling_seed_sequence)
    optimizer_seed = int(optimizer_seed_sequence.generate_state(1, dtype=np.uint32)[0])

    instance_index = instance_id % len(instance_paths)
    instance_path = instance_paths[instance_index]

    base = Instance.from_yaml(instance_path)
    quantities = {}
    for farmer in base.farmers:
        perturbed = farmer.quantity + rng.uniform(-MAX_PERTURB, MAX_PERTURB)
        rounded_down = np.floor(perturbed * 10.0) / 10.0
        quantities[farmer.id] = float(np.clip(rounded_down, MIN_QUANTITY, MAX_QUANTITY))

    instance = Instance.from_yaml(instance_path, force_quantities=quantities)
    instance.set_graph(RoadGraph(graph))  # sets dist_to_mill

    het_costs = {
        t.id: float(HET_COST_PER_DIST * instance.dist_to_mill[t.id] + rng.normal(0.0, HET_COST_SD))
        for t in instance.intermediaries
    }

    return {
        "instance": instance,
        "instance_path": instance_path,
        "instance_index": instance_index,
        "het_costs": het_costs,
        "optimizer_seed": optimizer_seed,
        "seed_sequence_state": seed_sequence.state,
    }


def spread_epsilons(
    status_quo: dict[str, float],
    eps_bar: float,
    kappa_net: float,
) -> tuple[dict[str, float], float]:
    """
    eps_t = max(a + (kappa_net - 1) * (n_t - n_bar), 0), with a found by bisection so
    that mean(eps_t) = eps_bar. The offsets have mean 0, so mean(eps_t) >= a; the mean is
    continuous and nondecreasing in a, so the bisection on [-max|offset| - 1, eps_bar + 1]
    converges for any eps_bar >= 0.

    Returns:
        the epsilons and the constant a.
    """
    ids = sorted(status_quo)
    n = np.array([status_quo[i] for i in ids])
    if eps_bar < 0.0:
        raise ValueError(f"eps_bar={eps_bar} must be nonnegative")

    offsets = (kappa_net - 1.0) * (n - n.mean())

    def mean_eps(a: float) -> float:
        return float(np.maximum(a + offsets, 0.0).mean())

    low = -np.abs(offsets).max() - 1.0
    high = eps_bar + 1.0
    while high - low > BISECTION_TOL:
        mid = 0.5 * (low + high)
        if mean_eps(mid) < eps_bar:
            low = mid
        else:
            high = mid
    a = 0.5 * (low + high)

    epsilons = np.maximum(a + offsets, 0.0)
    # bisection leaves a ~1e-11 residue on intermediaries whose epsilon belongs at 0;
    # snap those to 0. A near-zero epsilon makes eta (whose only cost is eta * eps)
    # nearly free, so the stability LP becomes numerically unbounded in eta.
    epsilons[epsilons < EPS_SNAP_TOL] = 0.0
    return {i: float(e) for i, e in zip(ids, epsilons)}, float(a)


def spread_het_costs(het_costs: dict[str, float], kappa_cost: float) -> dict[str, float]:
    """het_t(kappa) = het_bar + kappa * (het_t - het_bar); keeps the mean and the ranking."""
    het_bar = float(np.mean(list(het_costs.values())))
    return {i: het_bar + kappa_cost * (h - het_bar) for i, h in het_costs.items()}


def efficient_margin(optimizer: Optimizer) -> float | None:
    """
    Cost gap between the best and second-best intermediary set, relative to the best.

    A set's transport cost is routing(|S|) + sum of its het costs, so for each truck
    count the cheapest set is the cheapest-het intermediaries; the runner-up is either
    the same count with the boundary intermediary swapped, or another truck count. A
    margin near zero (e.g. at kappa_cost = 0) means the efficient matching is not unique,
    so swaps measured against it are not meaningful.
    """
    het = sorted(optimizer.het_costs.values())
    costs = []
    # every truck count: the runner-up may use a count the search never had to solve
    for k, routing in optimizer.complete_routing_costs().items():
        if k > len(het):
            continue
        best_k = routing + sum(het[:k])
        costs.append(best_k)
        if 0 < k < len(het):
            costs.append(best_k - het[k - 1] + het[k])  # swap the boundary intermediary
    costs.sort()
    if len(costs) < 2:
        return None
    return (costs[1] - costs[0]) / abs(costs[0])


def solver_options(optimizer_seed: int, pay_unmatched: bool) -> SolverOptions:
    """exp_2's vanilla options, with or without payments to unmatched intermediaries."""
    return SolverOptions(
        strategy="paper_bnb",
        structured_farmer_payments=False,
        dominance_constraints=False,
        early_stop_threshold=EARLY_STOP_THRESHOLD,
        hist_set_method=HIST_SET_METHOD,
        pay_unmatched=pay_unmatched,
        seed=optimizer_seed,
        stabilize_final_solution=True,
    )


def describe(
    summary: Any,
    *,
    status_quo: dict[str, float],
    epsilons: dict[str, float],
    het_costs: dict[str, float],
    truck_fixed_cost: float,
    fruit_value: float,
) -> dict[str, Any]:
    """Compact per-solve record: efficiency, swaps and per-intermediary outcomes."""
    primary = summary.platform_solve_result.primary_result
    matched = primary.selected_intermediaries
    efficient = set(summary.efficient_set or [])

    profit_opt = primary.platform_profit
    profit_eff = summary.forced_lower_bound
    cost_opt = primary.expected_intermediary_cost
    cost_eff = summary.efficient_cost

    def profits(result: Any) -> dict[str, float] | None:
        return None if result is None else dict(result.intermediary_profits)

    psr = summary.platform_solve_result
    intermediaries = [
        {
            "id": i,
            "n": status_quo[i],
            "epsilon": epsilons[i],
            "rho": status_quo[i] + epsilons[i],
            "sigma": truck_fixed_cost + het_costs[i],
            "in_efficient": i in efficient,
            "matched": None if matched is None else i in matched,
            "profit_primary": primary.intermediary_profits[i],
        }
        for i in sorted(status_quo)
    ]
    max_int = profits(psr.max_intermediary_welfare_result)
    max_farm = profits(psr.max_farmer_welfare_result)
    for row in intermediaries:
        row["profit_max_intermediary_welfare"] = None if max_int is None else max_int[row["id"]]
        row["profit_max_farmer_welfare"] = None if max_farm is None else max_farm[row["id"]]

    return {
        "profit_opt": profit_opt,
        "profit_eff": profit_eff,
        # profit gain from leaving the efficient matching; >= 0 up to solver tolerance
        "profit_gain_share": (profit_opt - profit_eff) / fruit_value,
        "cost_opt": cost_opt,
        "cost_eff": cost_eff,
        "cost_increase_rel": None if not cost_eff else (cost_opt - cost_eff) / cost_eff,
        "is_integral": primary.is_integral,
        "matched_set": None if matched is None else sorted(matched),
        "efficient_set": sorted(efficient),
        "swapped_in": None if matched is None else sorted(set(matched) - efficient),
        "swapped_out": None if matched is None else sorted(efficient - set(matched)),
        "rel_gap": summary.rel_gap,
        "total_time": summary.total_time,
        "lp_fallbacks": [dict(record) for record in summary.lp_fallbacks],
        "intermediaries": intermediaries,
    }


def realized_heterogeneity(
    status_quo: dict[str, float], epsilons: dict[str, float], sigmas: dict[str, float]
) -> dict[str, float]:
    ids = sorted(status_quo)
    eps = np.array([epsilons[i] for i in ids])
    rho = np.array([status_quo[i] + epsilons[i] for i in ids])
    sig = np.array([sigmas[i] for i in ids])
    corr = float(np.corrcoef(sig, rho)[0, 1]) if rho.std() > 0 and sig.std() > 0 else None
    return {
        "eps_mean": float(eps.mean()), "eps_sd": float(eps.std()),
        "rho_mean": float(rho.mean()), "rho_sd": float(rho.std()),
        "sigma_mean": float(sig.mean()), "sigma_sd": float(sig.std()),
        "corr_sigma_rho": corr,
    }


def cell_key(eps_bar: float, kappa_net: float, kappa_cost: float) -> str:
    return f"eps{eps_bar:g}_net{kappa_net:g}_cost{kappa_cost:g}"


def load_existing(save_path: Path) -> list[dict[str, Any]]:
    """Runs already saved by an earlier attempt at this job, for resuming."""
    if not save_path.is_file():
        return []
    with gzip.open(save_path, "rt", encoding="utf-8") as file:
        return json.load(file)["runs"]


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[2] not in GRIDS:
        raise SystemExit(f"Usage: python {sys.argv[0]} JOB_ID {{{','.join(GRIDS)}}}")
    job_id, grid = int(sys.argv[1]), sys.argv[2]
    if not 0 <= job_id < N_INSTANCES:
        raise SystemExit(f"JOB_ID must be in [0, {N_INSTANCES})")

    data_path = Path("data")
    instances_path = data_path / "anon_14_day_instances"
    graph_path = data_path / "graph_0-14960_00_new.pickle"
    instance_paths = sorted(
        path for path in instances_path.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".yaml", ".yml"}
        and not path.name.startswith("aggregate")
    )
    if not instance_paths:
        raise FileNotFoundError(f"No YAML instance files found in {instances_path}")
    with graph_path.open("rb") as file:
        graph = pickle.load(file)

    drawn = sample_instance(job_id, instance_paths, graph)
    instance: Instance = drawn["instance"]
    base_het_costs: dict[str, float] = drawn["het_costs"]

    status_quo = {
        i: float(q)
        for i, q in status_quo_quantities_for_method(instance, HIST_SET_METHOD).items()
    }
    fruit_value = sum(instance.fruit_price_per_ton * f.quantity for f in instance.farmers)

    solver_threads = utils.get_solver_threads()
    environment = utils.runtime_environment()
    print("Runtime environment:", json.dumps(environment, indent=2))

    results_path = Path("results") / EXPERIMENT / f"grid_{grid}" / f"job_{job_id}"
    results_path.mkdir(parents=True, exist_ok=True)
    save_path = results_path / f"job_{job_id}.json.gz"

    job_payload = utils.JobPayload(
        schema_version=1,
        job_id=job_id,
        grid=grid,
        experiment_metadata={
            "experiment": EXPERIMENT,
            "grid": grid,
            "cells": GRIDS[grid],
            "pay_check_kappa_net": sorted(PAY_CHECK_KAPPA_NET),
            "hist_set_method": HIST_SET_METHOD,
            "solver_threads": solver_threads,
            "environment": environment,
            "constants": {
                "base_seed": BASE_SEED,
                "min_quantity": MIN_QUANTITY,
                "max_quantity": MAX_QUANTITY,
                "max_perturb": MAX_PERTURB,
                "het_cost_per_dist": HET_COST_PER_DIST,
                "het_cost_sd": HET_COST_SD,
                "vrp_mode": VRP_MODE,
                "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
                "vrp_mip_gap": VRP_MIP_GAP,
                "early_stop_threshold": EARLY_STOP_THRESHOLD,
                "bisection_tol": BISECTION_TOL,
                "eps_snap_tol": EPS_SNAP_TOL,
            },
        },
        instance={
            "instance_file": drawn["instance_path"].name,
            "instance_index": drawn["instance_index"],
            "optimizer_seed": drawn["optimizer_seed"],
            "seed_sequence_state": drawn["seed_sequence_state"],
            "status_quo_quantities": status_quo,
            "base_het_costs": base_het_costs,
            "fruit_value": fruit_value,
        },
    )

    done = set()
    for run in load_existing(save_path):
        job_payload.add_run(run)
        done.add(run["cell_key"])
    if done:
        print(f"Resuming: {len(done)} cells already saved")

    params = OptimizerParams(
        het_costs=base_het_costs,
        backend="gurobi",
        vrp_mode=VRP_MODE,
        vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=VRP_MIP_GAP,
        threads=solver_threads,
    )
    optimizer = Optimizer(instance=instance, params=params)  # exact VRPs solved once here

    cells = sorted(GRIDS[grid], key=lambda cell: cell[2])  # group by kappa_cost
    current_kappa_cost = None
    for eps_bar, kappa_net, kappa_cost in cells:
        key = cell_key(eps_bar, kappa_net, kappa_cost)
        if key in done:
            continue

        if kappa_cost != current_kappa_cost:
            het_costs = spread_het_costs(base_het_costs, kappa_cost)
            optimizer.set_het_costs(het_costs)
            current_kappa_cost = kappa_cost
        sigmas = {i: instance.truck_fixed_cost + h for i, h in het_costs.items()}

        epsilons, eps_shift = spread_epsilons(status_quo, eps_bar, kappa_net)
        print(f"\n=== Cell {key} (a = {eps_shift:.4f}) ===")

        record = {
            "cell_key": key,
            "eps_bar": eps_bar,
            "kappa_net": kappa_net,
            "kappa_cost": kappa_cost,
            "eps_shift": eps_shift,
            "realized": realized_heterogeneity(status_quo, epsilons, sigmas),
            "efficient_margin": efficient_margin(optimizer),
        }
        describe_kwargs = dict(
            status_quo=status_quo,
            epsilons=epsilons,
            het_costs=het_costs,
            truck_fixed_cost=instance.truck_fixed_cost,
            fruit_value=fruit_value,
        )

        summary = optimizer.solve(
            solver_options(drawn["optimizer_seed"], pay_unmatched=False),
            epsilons=epsilons,
        )
        record["no_pay"] = describe(summary, **describe_kwargs)
        record["summary_no_pay"] = summary.return_dict()

        if kappa_net in PAY_CHECK_KAPPA_NET and kappa_cost == 1.0:
            summary_pay = optimizer.solve(
                solver_options(drawn["optimizer_seed"], pay_unmatched=True),
                epsilons=epsilons,
            )
            record["pay"] = describe(summary_pay, **describe_kwargs)
            record["summary_pay"] = summary_pay.return_dict()

        job_payload.add_run(record)
        job_payload.save(save_path)
        print(f"Saved cell {key} ({job_payload.n_runs}/{len(cells)}) to {save_path}")


if __name__ == "__main__":
    main()
