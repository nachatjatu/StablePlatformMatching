"""
Fractional bound for the case study: every (day, scenario) of run_case_study.py with fractional
deviations (pro rata), the companion of the main whole-farmer run.

Instance i is the i-th file of --instances in sorted order (the same index as run_case_study.py, so
the same seed). For each of the 144 scenarios it solves paper_bnb with the fractional oracle
(resolve.FractionalOptimizer, mode dp_frac): a deviating intermediary may take any share s_f in
[0, 1] of a farmer, collecting s_f q_f tons, paying s_f times the farmer's payment and using
s_f q_f of its ambiguity budget if the farmer is outside its historical set. Everything else is
the main run's: eps_t (ambiguity_levels), sigma_t(kappa_cost) (spread_costs), het_t = sigma_t - F,
the seed SeedSequence([MASTER_SEED, 1, i]), the solver options, the VRP settings and the tree.

Check solves: in the first scenario of each kappa_cost block (4 per day) the whole-farmer model
(mode stock, the library's oracle) is solved as well; it must reproduce the main run's Pi*
(check_fractional.py compares them). The optimizer rebuilds its search state on every solve, so
whole and fractional solves do not share routes.

    python experiments/fractional_pctsp/run_fractional.py INDEX \
        [--instances data/case_study_instances_v13] [--results results/case_study_v13_frac] [--scenarios N]
        [--mill MILL_ID]   (multi-mill sets: same mill as the main run it is checked against)

Output: RESULTS/<day>.json.gz with the constants, the instance (n, sigma, seed, setup, the VRP
solves with their routes) and one record per scenario; saved after each scenario, so a rerun resumes where it stopped.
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "case_study"))
import run_case_study as cs  # noqa: E402
import case_costs  # noqa: E402
from resolve import FractionalOptimizer  # noqa: E402
from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams  # noqa: E402
import stable_platform_matchings.experiments.utils as utils  # noqa: E402

EXPERIMENT = "case_study_frac"
SCHEMA_VERSION = 2  # 2: stores the max-W_T and max-W_F tie-breaks (welfare bounds as the main run)
MODE = "dp_frac"  # fractional shares, ambiguity budget charged pro rata
INSTANCE_DIR = Path("data/case_study_instances_v13")
RESULTS_DIR = Path("results/case_study_v13_frac")
# the first scenario of each kappa_cost block also gets a whole-farmer check solve
CHECK_SCENARIOS = {s for k, s in enumerate(cs.SCENARIOS)
                   if k == 0 or cs.SCENARIOS[k - 1][2] != s[2]}


def solve(opt: FractionalOptimizer, mode: str, eps: dict[str, float], seed: int) -> dict:
    opt.mode, opt.n_partial_cuts, opt.oracle_seconds = mode, 0, 0.0
    t0 = time.perf_counter()
    res = opt.solve(cs.options("paper_bnb", seed), epsilons=eps)
    dt = time.perf_counter() - t0
    psr = res.platform_solve_result
    pr = psr.primary_result
    return {
        "status": res.termination, "time": dt, "rel_gap": res.rel_gap,
        "oracle_calls": res.total_oracle_calls,
        "profit": None if pr is None else pr.platform_profit,
        "farmer_welfare": None if pr is None else pr.farmer_welfare,
        "intermediary_welfare": None if pr is None else pr.intermediary_welfare,
        "matched": None if pr is None or pr.selected_intermediaries is None
        else sorted(pr.selected_intermediaries),
        # stability cuts added from routes with some share < 1 (fractional mode only)
        "partial_cuts": opt.n_partial_cuts if mode != "stock" else 0,
        "vrp_all_proven_optimal": all(v.get("proven_optimal") for v in opt.vrp_solver.solve_log),
        # the final stabilization's two tie-breaks at the optimal set, as in run_case_study.py:
        # max intermediary welfare (its W_F is WF_min, the main run's reference solution) and
        # max farmer welfare (its W_F is WF_max)
        "max_intermediary_welfare": _welfare(psr.max_intermediary_welfare_result),
        "max_farmer_welfare": _welfare(psr.max_farmer_welfare_result),
    }


def _welfare(result) -> dict | None:
    if result is None:
        return None
    return {"profit": result.platform_profit, "farmer_welfare": result.farmer_welfare,
            "intermediary_welfare": result.intermediary_welfare,
            "matched": None if result.selected_intermediaries is None
            else sorted(result.selected_intermediaries)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("index", type=int, help="instance index in sorted order (as run_case_study.py)")
    ap.add_argument("--instances", type=Path, default=INSTANCE_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--scenarios", type=int, default=None, help="only the first N scenarios (smoke tests)")
    ap.add_argument("--kappa1", action="store_true", help="only kappa_dev = kappa_cost = 1 (sensitivity runs)")
    ap.add_argument("--mill", default=None,
                    help="id of the mill of a multi-mill set (as run_case_study.py --mill); default: the file's first mill")
    args = ap.parse_args()

    path = cs.instance_paths(args.instances)[args.index]  # checks MANIFEST.json
    name = path.stem
    with cs.GRAPH_PATH.open("rb") as fh:
        road_graph = RoadGraph(pickle.load(fh))
    instance, prov = cs.load_instance(path, road_graph, mill=args.mill)
    if not cs.is_daily(prov):  # v1.3 and its variants, and v2
        raise SystemExit(f"{path}: not a daily (v1.3 / v2) instance")
    n = {t: float(q) for t, q in status_quo_quantities_for_method(instance, cs.HIST_SET_METHOD).items()}
    sigma = case_costs.fixed_costs(instance, prov)
    F = instance.truck_fixed_cost
    seed = int(np.random.SeedSequence([case_costs.MASTER_SEED, 1, args.index])
               .generate_state(1, dtype=np.uint32)[0])

    args.results.mkdir(parents=True, exist_ok=True)
    save_path = args.results / f"{name}.json.gz"
    if save_path.is_file():
        with gzip.open(save_path, "rt", encoding="utf-8") as fh:
            job = json.load(fh)
        if job.get("schema_version") != SCHEMA_VERSION or job["instance"]["seed"] != seed:
            raise SystemExit(f"{save_path}: other schema or seed; use another --results directory")
        saved_mill = job["constants"].get("mill", {}).get("id", "mill_7")  # files without it used mill_7
        if saved_mill != instance.mill.id:
            raise SystemExit(f"{save_path} was solved with mill {saved_mill!r}, this run uses "
                             f"{instance.mill.id!r}: use another --results directory")
        saved_nodes = job["constants"].get("node_selection", "violation")  # files without it used violation
        if saved_nodes != cs.NODE_SELECTION:
            raise SystemExit(f"{save_path} was solved with node_selection {saved_nodes!r}, this run uses "
                             f"{cs.NODE_SELECTION!r}: use another --results directory")
        print(f"Resuming {name}: {len(job['runs'])} scenarios already saved", flush=True)
    else:
        job = None
    done = set() if job is None else {tuple(r["scenario"].values()) for r in job["runs"]}

    t0 = time.perf_counter()
    opt = FractionalOptimizer(instance, params=OptimizerParams(
        het_costs={t: s - F for t, s in sigma.items()}, backend="gurobi", vrp_mode=cs.VRP_MODE,
        vrp_time_limit_seconds=cs.VRP_TIME_LIMIT_SECONDS, vrp_mip_gap=cs.VRP_MIP_GAP,
        threads=utils.get_solver_threads(), verbose=False))
    setup_time = time.perf_counter() - t0
    if job is None:
        job = {
            "schema_version": SCHEMA_VERSION, "experiment": EXPERIMENT,
            "environment": utils.runtime_environment(),
            "constants": {
                "mode": MODE, "eps_bars": cs.EPS_BARS, "kappa_devs": cs.KAPPA_DEVS,
                "kappa_costs": cs.KAPPA_COSTS, "hist_set_method": cs.HIST_SET_METHOD,
                "vrp_mode": cs.VRP_MODE, "vrp_mip_gap": cs.VRP_MIP_GAP,
                "vrp_time_limit_seconds": cs.VRP_TIME_LIMIT_SECONDS,
                "tree_terminals": cs.TREE_TERMINALS, "protocol": prov.get("protocol"),
                "instance_dir": str(args.instances),
                "check_scenarios": sorted(CHECK_SCENARIOS),
                "mill": {"id": instance.mill.id, "location": list(instance.mill.location)},
                "node_selection": cs.NODE_SELECTION,
            },
            "instance": {
                "name": name, "index": args.index, "day": prov["date"], "seed": seed,
                "n_farmers": len(instance.farmers), "tons": sum(f.quantity for f in instance.farmers),
                "fruit_value": instance.fruit_price_per_ton * sum(f.quantity for f in instance.farmers),
                "truck_fixed_cost": F, "n": n, "sigma": sigma,
                "routing_cost_by_truck_count": {str(k): v for k, v in
                                                opt.routing_cost_by_truck_count.items()},
                "setup_time": setup_time,
                # this run's own VRP solves (diagnostics and routes): a time-limited VRP's
                # incumbent may differ from the main run's
                "vrp_solves": [dict(v) for v in opt.vrp_solver.solve_log],
            },
            "runs": [],
        }

    scenarios = cs.selected_scenarios(args)
    current_kappa_cost = None
    for scenario in scenarios:
        if scenario in done:
            continue
        eps_bar, kappa_dev, kappa_cost = scenario
        if kappa_cost != current_kappa_cost:
            sigma_k = cs.spread_costs(sigma, kappa_cost)
            opt.set_het_costs({t: s - F for t, s in sigma_k.items()})
            current_kappa_cost = kappa_cost
        eps, _, _ = cs.ambiguity_levels(n, eps_bar, kappa_dev)
        record = {"scenario": {"eps_bar": eps_bar, "kappa_dev": kappa_dev, "kappa_cost": kappa_cost},
                  "frac": solve(opt, MODE, eps, seed)}
        if scenario in CHECK_SCENARIOS:
            record["whole_check"] = solve(opt, "stock", eps, seed)
        job["runs"].append(record)
        utils.save_json_gz_atomic(payload=job, save_path=save_path)
        fr = record["frac"]
        extra = (f", whole check {record['whole_check']['profit']:,.0f}"
                 if "whole_check" in record else "")
        print(f"{name} eps {eps_bar:g} dev {kappa_dev:g} cost {kappa_cost:g}: {fr['status']}, "
              f"{fr['time']:.1f} s, Pi_frac {fr['profit']:,.0f}, partial cuts {fr['partial_cuts']}{extra}",
              flush=True)
    for m in opt.mips.values():
        m.close()
    print(f"{name}: setup {setup_time:.0f} s, {len(job['runs'])} scenarios saved to {save_path}")


if __name__ == "__main__":
    main()
