"""
Diagnostic: the VRP of one scaling instance at a fixed fleet size, to test capacity mode's assumption.

Capacity VRP mode (case_study_scaling.py) solves only k0 = ceil(tons / K) trucks and sets
C(k) = C(k0) + (k - k0) * F for larger fleets, i.e. it assumes an extra truck never saves more routing
than its fixed cost F. With little spare capacity at k0 (scaling job 72, T120_r02: 0.3 t over 47
trucks) the k0 routes may be forced into poor packings, so k0 + 1 could be cheaper. This solves the
VRP at --trucks (default k0 + 1) with the scaling run's settings (MIP gap, threads, 1 h limit) and
saves the objective (routing + F per truck, the VRP's objective) and its proven bound. Compare with the
k0 solve in the scaling run's file (timing.vrp_solves):
    bound(k0 + 1) >= objective(k0)  ->  k0 is cheapest, the assumption holds here
    objective(k0 + 1) < objective(k0) -> k0 + 1 is cheaper, the assumption fails here

Usage (repo root):
  python experiments/scaling/vrp_fleet_diagnostic.py 72 [--trucks 48] [--time-limit 3600]
Output: results/scaling_diagnostics/vrp_job{J}_k{k}.json (not part of any scaling results folder).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "case_study"))
import case_study_scaling as css  # noqa: E402  (instance set, mill, tree, solver settings)
import run_case_study as rcs  # noqa: E402

from stable_platform_matchings.domain.route import Route  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.solvers.lp_solvers import GurobiVRPSolver  # noqa: E402
import stable_platform_matchings.experiments.utils as utils  # noqa: E402

OUT_DIR = Path("results/scaling_diagnostics")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("job_id", type=int, help="scaling instance index (as in case_study_scaling.py)")
    parser.add_argument("--trucks", type=int, default=None, help="fleet size (default k0 + 1)")
    parser.add_argument("--time-limit", type=float, default=css.VRP_TIME_LIMIT_SECONDS)
    parser.add_argument("--instances", type=Path, default=css.INSTANCE_DIR)
    parser.add_argument("--mill", default=css.DEFAULT_MILL)
    args = parser.parse_args()

    with rcs.GRAPH_PATH.open("rb") as file:
        road_graph = RoadGraph(pickle.load(file))
    rcs.TREE_TERMINALS = css.TREE_TERMINALS
    path = rcs.instance_paths(args.instances)[args.job_id]
    instance, prov = rcs.load_instance(path, road_graph, mill=args.mill)
    assert prov["job_id"] == args.job_id, (path.name, prov["job_id"], args.job_id)
    tons = sum(f.quantity for f in instance.farmers)
    k0 = max(1, math.ceil((tons - Route.CAPACITY_TOL) / instance.truck_capacity_tons))
    k = args.trucks or k0 + 1
    print(f"job {args.job_id} ({path.name}): {len(instance.farmers)} farmers, {tons:.2f} t, k0 = {k0}, "
          f"solving k = {k} (limit {args.time_limit:.0f} s)", flush=True)

    vrp = GurobiVRPSolver(instance)
    t0 = time.perf_counter()
    matching = vrp.solve(k, k, css.SOLVER_THREADS, time_limit_seconds=args.time_limit,
                         mip_gap=css.VRP_MIP_GAP, allow_infeasible=True)
    wall = time.perf_counter() - t0
    log = dict(vrp.solve_log[-1])
    out = {"job_id": args.job_id, "instance": path.name, "mill": instance.mill.id, "tons": tons,
           "truck_capacity_tons": instance.truck_capacity_tons, "truck_fixed_cost": instance.truck_fixed_cost,
           "k0": k0, "trucks": k, "time_limit_seconds": args.time_limit, "wall_time": wall,
           "feasible": matching is not None, "vrp": log, "environment": utils.runtime_environment()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save = OUT_DIR / f"vrp_job{args.job_id}_k{k}.json"
    save.write_text(json.dumps(out, indent=1))
    print(f"status {log['status']}, objective {log.get('objective')}, bound {log.get('best_bound')}, "
          f"gap {log.get('achieved_mip_gap')}, {wall:.0f} s -> {save}")


if __name__ == "__main__":
    main()
