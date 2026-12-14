"""
Welfare range at the minimum-cost matching y_eff (payments-only re-solve), for the inefficient
instances of a stored case-study run.

For every instance (scenario) of day INDEX with Pi* - Pi_eff > TAU * V, the matching is fixed at
y_eff (forced_match = y_eff, forced_unmatch = every other truck) and the payments are re-optimized
exactly as the main run does at y*: the profit-maximizing LP, then at that profit (within the
solver's tolerance) max W_T (= min W_F, since V = Pi + W_F + W_T + C and C is fixed with the
matching) and max W_F (= min W_T). This is the final-stabilization LP of paper_bnb, run with the
set forced, so it is the same code path that produced the stored y* welfare range.

Checks (the run stops on a failure):
  - n, sigma, seed and the routing costs C(k) re-solved here equal the stored ones;
  - eps_t and sigma_t(kappa_cost) equal the stored ones in every instance solved;
  - the profit at y_eff equals the stored Pi_eff (to 1e-6 * V);
  - with --check-opt, the same forced solve at the stored y* reproduces the stored Pi* and welfare
    range (to 1e-6 * V), so both ends of the comparison come from code that agrees.

Usage (repo root), one day per call, resumable:
  python experiments/case_study/eff_welfare.py INDEX --src results/case_study_v2_mill_main \
         --instances data/case_study_instances_v2_mills --mill mill_main \
         --results results/case_study_v2_mill_main_eff_welfare --check-opt
Output: RESULTS/{day}.json.gz, saved after every instance.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_case_study as rcs  # noqa: E402  (same folder: loaders, eps_t, spreads, solver options)
import case_costs  # noqa: E402

from stable_platform_matchings import Optimizer  # noqa: E402
from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402
from stable_platform_matchings.optimization.options import OptimizerParams  # noqa: E402
import stable_platform_matchings.experiments.utils as utils  # noqa: E402

TAU = 1e-5        # inefficient: Pi* - Pi_eff > TAU * V (as in the paper's statistics)
CHECK_TOL = 1e-6  # stored vs recomputed profit / welfare, as a share of V


def forced_solve(optimizer: Optimizer, eps: dict, matched: list[str], seed: int) -> dict:
    """Payments-only solve with the matching fixed at `matched`: profit and the welfare range."""
    ids = set(optimizer.intermediary_ids)
    t0 = time.perf_counter()
    res = optimizer.solve(rcs.options("paper_bnb", seed), epsilons=eps,
                          forced_match=frozenset(matched), forced_unmatch=frozenset(ids - set(matched)))
    psr = res.platform_solve_result
    p, mi, mf = psr.primary_result, psr.max_intermediary_welfare_result, psr.max_farmer_welfare_result
    for r in (p, mi, mf):
        if r is None or r.selected_intermediaries is None or set(r.selected_intermediaries) != set(matched):
            raise SystemExit(f"forced solve did not return the forced set {sorted(matched)}")
    return {
        "matched": sorted(matched), "status": res.termination, "time": time.perf_counter() - t0,
        "profit": p.platform_profit, "cost": p.expected_intermediary_cost,
        "WF_min": mi.farmer_welfare, "WF_max": mf.farmer_welfare,
        "WT_min": mf.intermediary_welfare, "WT_max": mi.intermediary_welfare,
        "profit_max_WT": mi.platform_profit, "profit_max_WF": mf.platform_profit,
        "cost_max_WT": mi.expected_intermediary_cost, "cost_max_WF": mf.expected_intermediary_cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("index", type=int, help="day index in sorted order (as in the main run)")
    parser.add_argument("--src", type=Path, required=True, help="stored main-run results directory")
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--mill", default=None)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--check-opt", action="store_true",
                        help="also re-solve at the stored y* and compare with the stored welfare range")
    args = parser.parse_args()

    rcs.MILL, rcs.INSTANCE_DIR = args.mill, args.instances
    path = rcs.instance_paths(args.instances)[args.index]
    name = path.stem
    src = args.src / f"{name}.json.gz"
    with gzip.open(src, "rt", encoding="utf-8") as file:
        job = json.load(file)
    c = job["constants"]
    if c.get("restrict", "none") != "none" or c.get("max_broken_share") is not None:
        raise SystemExit(f"{src}: only unrestricted, uncapped runs are supported")
    if (c.get("mill") or {}).get("id", "mill_7") != (args.mill or "mill_7"):
        raise SystemExit(f"{src} was solved at mill {c.get('mill')}, not {args.mill}")
    rcs.TREE_TERMINALS = c.get("tree_terminals", "all")

    with rcs.GRAPH_PATH.open("rb") as file:
        road_graph = RoadGraph(pickle.load(file))
    instance, prov = rcs.load_instance(path, road_graph)
    n = {t: float(q) for t, q in status_quo_quantities_for_method(instance, rcs.HIST_SET_METHOD).items()}
    sigma = case_costs.fixed_costs(instance, prov)
    seed = int(np.random.SeedSequence([case_costs.MASTER_SEED, 1, args.index])
               .generate_state(1, dtype=np.uint32)[0])
    inst = job["instance"]
    if inst["seed"] != seed or inst["index"] != args.index:
        raise SystemExit(f"{name}: stored seed/index differ from the recomputed ones")
    for t in n:
        if abs(inst["n"][t] - n[t]) > 1e-9 or abs(inst["sigma"][t] - sigma[t]) > 1e-6:
            raise SystemExit(f"{name}: stored n or sigma for {t} differs from the instance")

    args.results.mkdir(parents=True, exist_ok=True)
    out = args.results / f"{name}.json.gz"
    if out.is_file():
        with gzip.open(out, "rt", encoding="utf-8") as file:
            payload = json.load(file)
    else:
        payload = {"source": str(src), "day": inst["day"], "index": args.index, "tau": TAU,
                   "environment": utils.runtime_environment(), "runs": []}
    done = {tuple(r["scenario"].values()) for r in payload["runs"]}

    V = inst["fruit_value"]
    todo = [r for r in job["runs"]
            if r["opt"]["profit"] - r["eff"]["profit"] > TAU * r["fruit_value"]
            and tuple(r["scenario"].values()) not in done]
    n_ineff = sum(r["opt"]["profit"] - r["eff"]["profit"] > TAU * r["fruit_value"] for r in job["runs"])
    print(f"{name}: {n_ineff} inefficient instances, {len(todo)} to solve", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs={t: s - instance.truck_fixed_cost for t, s in sigma.items()},  # het_t = sigma_t - F
        backend="gurobi", vrp_mode=rcs.VRP_MODE, vrp_time_limit_seconds=rcs.VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=rcs.VRP_MIP_GAP, threads=utils.get_solver_threads(), verbose=False))
    stored_rc = {int(k): v for k, v in inst["routing_cost_by_truck_count"].items()}
    new_rc = optimizer.routing_cost_by_truck_count
    rc_diff = max((abs(new_rc[k] - stored_rc[k]) for k in stored_rc if k in new_rc), default=0.0)
    if min(new_rc) != min(stored_rc) or rc_diff > 1e-6:
        raise SystemExit(f"{name}: re-solved routing costs differ from the stored ones (max |diff| {rc_diff:.3g})")
    payload.setdefault("setup", []).append({"time": time.perf_counter() - t0, "routing_cost_max_abs_diff": rc_diff})
    print(f"{name}: setup {payload['setup'][-1]['time']:.0f} s, routing costs match", flush=True)

    current_kappa_cost = None
    for r in sorted(todo, key=lambda r: r["scenario"]["kappa_cost"]):
        s = r["scenario"]
        eps, _, _ = rcs.ambiguity_levels(n, s["eps_bar"], s["kappa_dev"])
        if s["kappa_cost"] != current_kappa_cost:
            sigma_k = rcs.spread_costs(sigma, s["kappa_cost"])
            optimizer.set_het_costs({t: v - instance.truck_fixed_cost for t, v in sigma_k.items()})
            current_kappa_cost = s["kappa_cost"]
        for t, row in r["intermediaries"].items():
            if abs(row["eps"] - eps[t]) > 1e-9 or abs(row["sigma"] - sigma_k[t]) > 1e-6:
                raise SystemExit(f"{name} {s}: eps or sigma for {t} differs from the stored run")

        eff = forced_solve(optimizer, eps, r["eff"]["matched"], seed)
        if abs(eff["profit"] - r["eff"]["profit"]) > CHECK_TOL * V:
            raise SystemExit(f"{name} {s}: profit at y_eff {eff['profit']:,.2f} != stored Pi_eff "
                             f"{r['eff']['profit']:,.2f}")
        row = {"scenario": s, "fruit_value": V, "eff": eff,
               "stored_opt": {"profit": r["opt"]["profit"], "matched": r["opt"]["matched"],
                              "cost": r["max_intermediary_welfare"]["cost"], **r["welfare_bounds"]},
               "stored_eff_profit": r["eff"]["profit"]}
        if args.check_opt:
            opt = forced_solve(optimizer, eps, r["max_intermediary_welfare"]["matched"], seed)
            diffs = {k: abs(opt[k] - row["stored_opt"][k]) / V for k in ("profit", "WF_min", "WF_max", "WT_min", "WT_max")}
            if max(diffs.values()) > CHECK_TOL:
                raise SystemExit(f"{name} {s}: re-solve at y* differs from the stored run: {diffs}")
            row["opt_check"] = opt | {"max_rel_diff": max(diffs.values())}
        payload["runs"].append(row)
        utils.save_json_gz_atomic(payload=payload, save_path=out)
        print(f"{name} eps {s['eps_bar']:g} dev {s['kappa_dev']:g} cost {s['kappa_cost']:g}: "
              f"Pi_eff {eff['profit']:,.0f}, W_F [{eff['WF_min']:,.0f}, {eff['WF_max']:,.0f}] vs y* "
              f"[{row['stored_opt']['WF_min']:,.0f}, {row['stored_opt']['WF_max']:,.0f}] ({eff['time']:.1f} s)",
              flush=True)
    print(f"{name}: done, {len(payload['runs'])} of {n_ineff} saved to {out}")


if __name__ == "__main__":
    main()
