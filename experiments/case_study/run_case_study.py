"""
Case-study runs (protocol v1, Nov 30 2026, Sections 5-8): one instance under all 144 scenarios.

Instance i is the i-th file of data/case_study_instances in sorted order (c00_d01 .. c50_d14), so
batch 1 (cycles 0-10) is i = 0..153 and batch b = 2..5 is i = 154 + 140 (b - 2) .. + 139.

Scenario (eps_bar, kappa_dev, kappa_cost), Section 5:
    n_t     status-quo quantity: tons of t's own farmers in the instance
    eps_t   max(0, a + (kappa_dev - 1)(n_t - n_bar)), a such that mean(eps_t) = eps_bar
            (a = eps_bar when no eps_t is at 0, else bisection on [eps_bar - max b, eps_bar - min b]
            to 1e-10); no upper truncation
    sigma_t(kappa_cost) = sigma_bar + kappa_cost (sigma_t - sigma_bar); a run stops (raises) if a
            cost is <= 0. sigma_t = truck fixed cost + 2 * road travel cost + nu_t (case_costs)
    rho_t   n_t + min(eps_t, sum_f q_f - n_t)

Each scenario is solved three times on one Optimizer (the exact VRPs, one per fleet size, are solved once,
at setup or when first needed, and reused across the 144 scenarios):
    paper_bnb     exact B&B to proven optimality (no early stop), no time limit: Pi*, y*, the welfare reoptimizations
                  (max intermediary welfare = the reference solution; max farmer welfare), and
                  the root's minimum-cost matching y_eff with Pi_eff (Section 7 a-d)
    npm_uncapped  network-prioritized matching: Pi_NPM, its k, its time (Section 7 e); priority
                  sigma_t / (n_t + eps_t)
    npm_capped    the same with priority sigma_t / min(K, n_t + eps_t), K = truck capacity: one truck
                  carries at most K, so deviation potential above K does not raise the priority
                  (added Dec 3 2026, schema 2; saved as "npm_capped")
Relationships kept (Section 7 f): shares of farmers and tons whose status-quo intermediary is in
y*, and the best assignment of y*'s VRP routes to y*'s intermediaries (max farmers kept, and
separately max tons kept). The reference solution's tons per intermediary and each farmer's
assigned intermediary come from the farmer-maximizing assignment.

Instance sets. The permuted family (data/case_study_instances*, c{cc}_d{dd}.yaml, 714 files,
permuted/build_instances.py) or the v1.3 daily instances (data/case_study_instances_v13, YYYY-MM-DD.yaml,
InstancePipeline protocol v1.3: one observed day per file, one farmer per pickup, no noise). A v1.3
directory holds MANIFEST.json with the file count and checksums, which the runner checks.

Usage (repo root):  python experiments/case_study/run_case_study.py INSTANCE_INDEX
                    python experiments/case_study/run_case_study.py --describe c00_d01 [...]
                    python experiments/case_study/run_case_study.py INSTANCE_INDEX \
                        --add-npm-capped results/archive/case_study_schema1 --results results/case_study --tree all
--tree {farmers,all}: entities the routing tree spans (TREE_TERMINALS below); default farmers.
Add-on mode (--add-npm-capped SRC): read a schema-1 result file from SRC, solve only capped NPM
for each of its scenarios (same eps_t, sigma_t, seed; checked against the stored values), and
write the file with "npm_capped" added and schema 2 to the results directory. Everything else
in the file is copied unchanged. Rerunning resumes.
Results: results/case_study/{instance}.json.gz, saved after every scenario; rerunning resumes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from stable_platform_matchings import Optimizer
from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph
from stable_platform_matchings.optimization.options import OptimizerParams, SolverOptions
import stable_platform_matchings.experiments.utils as utils

import case_costs  # same folder: fixed_costs, MASTER_SEED

DAILY_PROTOCOLS = ("v1.3", "v2")   # InstancePipeline protocols with one observed day per file (v1.3-f2 etc. included)


def is_daily(prov) -> bool:
    return str(prov.get("protocol", "")).startswith(DAILY_PROTOCOLS)

EXPERIMENT = "case_study"
SCHEMA_VERSION = 2  # 2: adds npm_capped
INSTANCE_DIR = Path("data/case_study_instances")
GRAPH_PATH = Path("data/graph_0-14960_00_new.pickle")
RESULTS_DIR = Path("results") / EXPERIMENT
# Entities the routing tree spans (Instance.set_graph). "farmers" = mill + farmers: routes visit only
# farmers and sigma_t is measured on the full road graph, so intermediary bases play no role in the
# tree. Results up to case_study_12_cap used "all" (bases included), which reshapes the tree; pass
# --tree all to reproduce them. Recorded in every result file (constants.tree_terminals).
TREE_TERMINALS = "farmers"
# --mill: id of the mill of a multi-mill instance set (make_mill_sets.py) to solve with; None = the file's
# first mill (mill_7, the v2 mill). Recorded in every result file (constants.mill: id and location).
MILL = None

EPS_BARS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
KAPPA_DEVS = [0.5, 1.0, 1.5, 2.0]
KAPPA_COSTS = [0.5, 1.0, 1.5, 2.0]
# grouped by kappa_cost so the fixed costs are reset only four times
SCENARIOS = [(e, d, c) for c in KAPPA_COSTS for d in KAPPA_DEVS for e in EPS_BARS]
# --kappa1 (sensitivity runs): only the slice kappa_dev = kappa_cost = 1, eps_bar = 1..9 (same seeds and files)
KAPPA1_SCENARIOS = [s for s in SCENARIOS if s[1] == 1.0 and s[2] == 1.0]


def selected_scenarios(args) -> list:
    chosen = KAPPA1_SCENARIOS if getattr(args, "kappa1", False) else SCENARIOS
    return chosen[: args.scenarios] if args.scenarios else chosen

HIST_SET_METHOD = "instance_farmers"  # n_t = tons of t's own farmers in the instance
VRP_MODE = "exact"
VRP_MIP_GAP = 1e-4
VRP_TIME_LIMIT_SECONDS = 1800  # never binding in exp_17 (59,760 solves, all proven optimal)
BISECTION_TOL = 1e-10
EPS_SNAP_TOL = 1e-9  # bisection residue on eps_t that belong at 0 (else eta is nearly free)


# ---------------------------------------------------------------------------------- scenarios

def ambiguity_levels(n: dict[str, float], eps_bar: float, kappa_dev: float
                     ) -> tuple[dict[str, float], float, int]:
    """eps_t of (1), the shift a, and the number of eps_t at zero."""
    ids = list(n)
    b = (kappa_dev - 1.0) * (np.array([n[t] for t in ids]) - np.mean([n[t] for t in ids]))
    if eps_bar + b.min() >= 0.0:
        a = eps_bar
    else:
        low, high = eps_bar - b.max(), eps_bar - b.min()
        while high - low > BISECTION_TOL:
            mid = 0.5 * (low + high)
            if np.maximum(mid + b, 0.0).mean() < eps_bar:
                low = mid
            else:
                high = mid
        a = 0.5 * (low + high)
    eps = np.maximum(a + b, 0.0)
    eps[eps < EPS_SNAP_TOL] = 0.0
    return {t: float(e) for t, e in zip(ids, eps)}, float(a), int((eps == 0.0).sum())


def spread_costs(sigma: dict[str, float], kappa_cost: float) -> dict[str, float]:
    """sigma_t(kappa_cost) of (2); raises on a nonpositive cost (the protocol says stop)."""
    bar = float(np.mean(list(sigma.values())))
    out = {t: bar + kappa_cost * (s - bar) for t, s in sigma.items()}
    bad = {t: s for t, s in out.items() if s <= 0.0}
    if bad:
        raise ValueError(f"nonpositive fixed cost at kappa_cost={kappa_cost}: {bad}")
    return out


def instance_paths(directory: Path) -> list[Path]:
    """The instance files in sorted order: 714 permuted-family files, or a v1.3 set checked
    against its MANIFEST.json (count and SHA-256 of every file)."""
    manifest = directory / "MANIFEST.json"
    if manifest.is_file():
        import hashlib
        spec = json.loads(manifest.read_text())
        paths = sorted(directory.glob("*.yaml"))
        names = [p.name for p in paths]
        if names != sorted(spec["files"]):
            raise SystemExit(f"{directory}: files differ from MANIFEST.json "
                             f"({len(names)} found, {len(spec['files'])} listed)")
        for p in paths:
            if hashlib.sha256(p.read_bytes()).hexdigest() != spec["files"][p.name]:
                raise SystemExit(f"{p} does not match its checksum in MANIFEST.json")
        return paths
    paths = sorted(directory.glob("c*_d*.yaml"))
    if len(paths) != 714:
        raise SystemExit(f"expected 714 instances in {directory}, found {len(paths)}")
    return paths


def load_instance(path: Path, road_graph: RoadGraph | None, mill: str | None = None) -> tuple[Instance, dict]:
    """
    mill (default: the global MILL, set by --mill): the id of the file's mill to use (multi-mill sets
    from make_mill_sets.py: mill_7, mill_main, mill_alt). None = the file's first mill (the only one in
    single-mill files; the v2 mill, mill_7, in the multi-mill sets).
    """
    mill = MILL if mill is None else mill
    with path.open() as file:
        data = yaml.safe_load(file)
    provenance, mills = data["provenance"], data["mills"]
    if mill is None:
        chosen = mills[0]
    else:
        chosen = next((m for m in mills if m["mill_id"] == mill), None)
        if chosen is None:
            raise SystemExit(f"{path.name}: no mill {mill!r} (mills {[m['mill_id'] for m in mills]})")
    Instance.MILL_LOC = list(chosen["location"])  # Instance.from_yaml picks the mill by location
    instance = Instance.from_yaml(path)
    assert instance.mill.id == chosen["mill_id"], (instance.mill.id, chosen["mill_id"])
    if road_graph is not None:
        instance.set_graph(road_graph, tree_terminals=TREE_TERMINALS)
    return instance, provenance


def describe(names: list[str]) -> None:
    """Step 2: eps_t and sigma_t(kappa_cost) for some instances under four scenarios."""
    shown = [(3.0, 1.0, 1.0), (3.0, 2.0, 1.0), (3.0, 0.5, 2.0), (7.0, 2.0, 0.5)]
    for name in names:
        instance, prov = load_instance(INSTANCE_DIR / f"{name}.yaml", None)
        n = {t: float(q) for t, q in status_quo_quantities_for_method(instance, HIST_SET_METHOD).items()}
        sigma = case_costs.fixed_costs(instance, prov)
        print(f"\n{name}: {len(instance.farmers)} farmers, {sum(n.values()):.1f} t; "
              f"sigma_bar {np.mean(list(sigma.values())):,.0f} Rp")
        header = "".join(f" | eps {e:g} dev {d:g} cost {c:g}".ljust(36) for e, d, c in shown)
        print(f"{'intermediary':<20}{'n_t':>6}" + header)
        cols = []
        for e, d, c in shown:
            eps, a, _ = ambiguity_levels(n, e, d)
            cols.append((eps, spread_costs(sigma, c)))
        for t in n:
            row = "".join(f" | eps {eps[t]:5.2f}  sigma {s[t]:>11,.0f}".ljust(36) for eps, s in cols)
            print(f"{t:<20}{n[t]:>6.1f}" + row)


# ------------------------------------------------------------------------------------ records

def options(strategy: str, seed: int) -> SolverOptions:
    return SolverOptions(
        strategy=strategy,
        structured_farmer_payments=False,
        dominance_constraints=False,
        hist_set_method=HIST_SET_METHOD,
        pay_unmatched=False,
        seed=seed,
        stabilize_final_solution=strategy == "paper_bnb",
    )


def welfare(result: Any, sigma: dict[str, float], routing: dict[int, float],
            truck_fixed_cost: float) -> dict[str, Any] | None:
    """Profit, welfare and transport cost of one solution, with the fixed/routing split.

    routing[k] (the VRP cost for k trucks) includes k * F, and each sigma_t also includes F. The
    split moves F out of the routing cost and into the fixed cost, so nothing is counted twice:
    fixed_cost = sum of sigma_t over y, routing_cost = routing[k] - k * F (travel only), and
    fixed_cost + routing_cost = cost, the solver's sum of het_t + routing[k].
    """
    if result is None:
        return None
    y = result.selected_intermediaries
    out = {
        "profit": result.platform_profit,
        "farmer_welfare": result.farmer_welfare,
        "intermediary_welfare": result.intermediary_welfare,
        "cost": result.expected_intermediary_cost,
        "integral": y is not None,
        "matched": None if y is None else sorted(y),
    }
    if y is not None:
        fixed = sum(sigma[t] for t in y)
        out.update(n_trucks=len(y), fixed_cost=fixed,
                   routing_cost=routing[len(y)] - len(y) * truck_fixed_cost)
    return out


def relationships(instance: Instance, matched: list[str] | None, routes) -> dict[str, Any]:
    """Section 7 (f): status-quo relationships kept by y* and by the best route assignment."""
    q = {f.id: f.quantity for f in instance.farmers}
    home = {f.id: f.intermediary_id for f in instance.farmers}
    total_f, total_q = len(q), sum(q.values())
    if matched is None:
        return {"available": False}
    m = set(matched)
    out = {
        "available": True,
        "share_farmers_home_matched": sum(home[f] in m for f in q) / total_f,
        "share_tons_home_matched": sum(q[f] for f in q if home[f] in m) / total_q,
    }
    if routes is None or len(routes) != len(matched):
        out["assignment"] = None
        return out
    ids = sorted(matched)
    kept_f = np.array([[sum(home[f.id] == t for f in r.farmers) for t in ids] for r in routes], float)
    kept_q = np.array([[sum(f.quantity for f in r.farmers if home[f.id] == t) for t in ids]
                       for r in routes], float)
    # maximize farmers kept, ties broken by tons kept
    rows, cols = linear_sum_assignment(-(kept_f + kept_q / (total_q + 1.0)))
    rows_q, cols_q = linear_sum_assignment(-kept_q)
    assigned = {f.id: ids[c] for r_idx, c in zip(rows, cols) for f in routes[r_idx].farmers}
    out["assignment"] = {
        "share_farmers_kept": kept_f[rows, cols].sum() / total_f,
        "share_tons_kept_same_assignment": kept_q[rows, cols].sum() / total_q,
        "share_tons_kept_max": kept_q[rows_q, cols_q].sum() / total_q,
        "farmer_to_intermediary": assigned,
        "tons_by_intermediary": {ids[c]: routes[r_idx].total_quantity for r_idx, c in zip(rows, cols)},
    }
    return out


def run_scenario(optimizer: Optimizer, instance: Instance, n: dict[str, float],
                 sigma: dict[str, float], scenario: tuple[float, float, float], seed: int,
                 fruit_value: float) -> dict[str, Any]:
    eps_bar, kappa_dev, kappa_cost = scenario
    eps, a, n_zero = ambiguity_levels(n, eps_bar, kappa_dev)
    total_q = sum(f.quantity for f in instance.farmers)
    routing = optimizer.routing_cost_by_truck_count
    tfc = instance.truck_fixed_cost

    t0 = time.perf_counter()
    bnb = optimizer.solve(options("paper_bnb", seed), epsilons=eps)
    bnb_time = time.perf_counter() - t0
    psr = bnb.platform_solve_result
    primary = welfare(psr.primary_result, sigma, routing, tfc)
    max_int = welfare(psr.max_intermediary_welfare_result, sigma, routing, tfc)
    max_farm = welfare(psr.max_farmer_welfare_result, sigma, routing, tfc)
    reference = psr.max_intermediary_welfare_result

    efficient = sorted(bnb.efficient_set or [])
    eff = {"profit": bnb.forced_lower_bound, "matched": efficient, "n_trucks": len(efficient),
           "cost": bnb.efficient_cost}
    if efficient:
        eff["fixed_cost"] = sum(sigma[t] for t in efficient)
        eff["routing_cost"] = routing[len(efficient)] - len(efficient) * tfc

    t0 = time.perf_counter()
    npm = optimizer.solve(options("npm_uncapped", seed), epsilons=eps)
    npm_time = time.perf_counter() - t0
    npm_result = npm.platform_solve_result

    t0 = time.perf_counter()
    npm_c = optimizer.solve(options("npm_capped", seed), epsilons=eps)
    npm_c_time = time.perf_counter() - t0
    npm_c_result = npm_c.platform_solve_result

    y_star = None if reference is None else reference.selected_intermediaries
    routes = None
    if y_star is not None:
        matching = getattr(optimizer, "routing_matching_by_truck_count", {}).get(len(y_star))
        routes = None if matching is None else matching.routes
    rel = relationships(instance, None if y_star is None else sorted(y_star), routes)
    vrp_ok = all(v.get("proven_optimal") for v in bnb.vrp_solves)

    intermediaries = {
        t: {
            "n": n[t], "eps": eps[t], "rho": n[t] + min(eps[t], total_q - n[t]), "sigma": sigma[t],
            "in_opt": None if primary["matched"] is None else t in primary["matched"],
            "in_eff": t in efficient,
            "profit_reference": None if reference is None else reference.intermediary_profits[t],
        }
        for t in n
    }
    return {
        "scenario": {"eps_bar": eps_bar, "kappa_dev": kappa_dev, "kappa_cost": kappa_cost},
        "shift_a": a, "n_eps_zero": n_zero,
        # "nodes" is a misnomer kept for the saved files: it is Optimizer.total_oracle_calls, the
        # min-cost oracle calls (branch initialization and column-generation pricing on the root
        # and left branches, plus the final stabilization), not the number of B&B nodes
        "status": bnb.termination, "nodes": bnb.total_oracle_calls, "time": bnb_time,
        "rel_gap": bnb.rel_gap, "vrp_mode": VRP_MODE, "vrp_all_proven_optimal": vrp_ok,
        "lp_fallbacks": [dict(r) for r in bnb.lp_fallbacks],
        "opt": primary, "max_intermediary_welfare": max_int, "max_farmer_welfare": max_farm,
        # over optimal solutions (Pi = Pi*): W_T max at the max-intermediary-welfare solution,
        # W_F max at the max-farmer-welfare one; the mins are the other solution's values
        "welfare_bounds": None if max_int is None or max_farm is None else {
            "WF_min": max_int["farmer_welfare"], "WF_max": max_farm["farmer_welfare"],
            "WT_min": max_farm["intermediary_welfare"], "WT_max": max_int["intermediary_welfare"],
        },
        "eff": eff,
        "npm": {"profit": None if npm_result is None else npm_result.platform_profit,
                "k": npm.npm_k, "time": npm_time, "status": npm.termination,
                "matched": None if npm_result is None or npm_result.selected_intermediaries is None
                else sorted(npm_result.selected_intermediaries)},
        "npm_capped": {"profit": None if npm_c_result is None else npm_c_result.platform_profit,
                       "k": npm_c.npm_k, "time": npm_c_time, "status": npm_c.termination,
                       "matched": None if npm_c_result is None or npm_c_result.selected_intermediaries is None
                       else sorted(npm_c_result.selected_intermediaries)},
        "relationships": {k: v for k, v in rel.items() if k != "assignment"} | {
            "assignment": None if rel.get("assignment") is None else
            {k: v for k, v in rel["assignment"].items() if k != "farmer_to_intermediary"}},
        "intermediaries": intermediaries,
        "farmers": None if reference is None else {
            f.id: {"payment_reference": reference.farmer_payments[f.id],
                   "assigned": None if rel.get("assignment") is None
                   else rel["assignment"]["farmer_to_intermediary"].get(f.id)}
            for f in instance.farmers},
        "fruit_value": fruit_value,
    }


def add_npm_capped(src_dir: Path, name: str, instance: Instance, n: dict[str, float],
                   sigma: dict[str, float], seed: int) -> None:
    """Add capped NPM to an existing schema-1 result file (see the module docstring)."""
    src = src_dir / f"{name}.json.gz"
    out = RESULTS_DIR / f"{name}.json.gz"
    if src.resolve() == out.resolve():
        raise SystemExit("--add-npm-capped: the source and results directories must differ")
    if out.is_file():  # resume
        with gzip.open(out, "rt", encoding="utf-8") as file:
            job = json.load(file)
        if job.get("schema_version") != SCHEMA_VERSION:
            raise SystemExit(f"{out} is schema {job.get('schema_version')}, expected {SCHEMA_VERSION}")
    else:
        with gzip.open(src, "rt", encoding="utf-8") as file:
            job = json.load(file)
        if job.get("schema_version") != 1:
            raise SystemExit(f"{src} is schema {job.get('schema_version')}, expected 1")
    inst = job["instance"]
    job_tree = job["constants"].get("tree_terminals", "all")
    if job_tree != TREE_TERMINALS:
        raise SystemExit(f"{src} was solved with tree_terminals={job_tree!r}: pass --tree {job_tree}")
    if job["n_runs"] != 144 or len(job["runs"]) != 144:
        raise SystemExit(f"{src}: {job['n_runs']} of 144 scenarios")
    if inst["seed"] != seed:
        raise SystemExit(f"{name}: stored seed {inst['seed']} != recomputed {seed}")
    for t in n:
        if abs(inst["n"][t] - n[t]) > 1e-9 or abs(inst["sigma"][t] - sigma[t]) > 1e-6:
            raise SystemExit(f"{name}: stored n or sigma for {t} differs from the instance")
    if all("npm_capped" in r for r in job["runs"]):
        print(f"{name}: npm_capped already in all 144 scenarios ({out})")
        return

    t0 = time.perf_counter()
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs={t: s - instance.truck_fixed_cost for t, s in sigma.items()},  # het_t = sigma_t - F
        backend="gurobi", vrp_mode=VRP_MODE, vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=VRP_MIP_GAP, threads=utils.get_solver_threads(), verbose=False))
    setup_time = time.perf_counter() - t0
    # the VRPs are re-solved here; capped NPM must see the routing costs the stored run used
    stored_rc = {int(k): v for k, v in inst["routing_cost_by_truck_count"].items()}
    new_rc = optimizer.routing_cost_by_truck_count
    # counts above the cheapest fleet are solved on demand, so compare the counts both have
    rc_diff = max((abs(new_rc[k] - stored_rc[k]) for k in stored_rc if k in new_rc), default=0.0)
    if min(new_rc) != min(stored_rc) or rc_diff > 1e-6:
        raise SystemExit(f"{name}: re-solved routing costs differ from the stored ones "
                         f"(max |diff| {rc_diff:.3g}, truck counts {sorted(new_rc)} vs {sorted(stored_rc)})")

    job["schema_version"] = SCHEMA_VERSION
    job["constants"]["npm_capped_added"] = {
        "source": str(src), "environment": utils.runtime_environment(), "setup_time": setup_time,
        "routing_cost_max_abs_diff": rc_diff}
    current_kappa_cost, todo = None, [r for r in job["runs"] if "npm_capped" not in r]
    print(f"{name}: setup {setup_time:.0f} s, routing costs match the stored run; "
          f"{len(todo)} of 144 scenarios to add", flush=True)
    for r in todo:
        s = r["scenario"]
        eps, _, _ = ambiguity_levels(n, s["eps_bar"], s["kappa_dev"])
        if s["kappa_cost"] != current_kappa_cost:
            sigma_k = spread_costs(sigma, s["kappa_cost"])
            optimizer.set_het_costs({t: v - instance.truck_fixed_cost for t, v in sigma_k.items()})
            current_kappa_cost = s["kappa_cost"]
        for t, row in r["intermediaries"].items():
            if abs(row["eps"] - eps[t]) > 1e-9 or abs(row["sigma"] - sigma_k[t]) > 1e-6:
                raise SystemExit(f"{name} {s}: eps or sigma for {t} differs from the stored run")
        t0 = time.perf_counter()
        npm_c = optimizer.solve(options("npm_capped", seed), epsilons=eps)
        res = npm_c.platform_solve_result
        r["npm_capped"] = {
            "profit": None if res is None else res.platform_profit, "k": npm_c.npm_k,
            "time": time.perf_counter() - t0, "status": npm_c.termination,
            "matched": None if res is None or res.selected_intermediaries is None
            else sorted(res.selected_intermediaries)}
        utils.save_json_gz_atomic(payload=job, save_path=out)
        print(f"{name} eps {s['eps_bar']:g} dev {s['kappa_dev']:g} cost {s['kappa_cost']:g}: "
              f"Pi* {r['opt']['profit']:,.0f}, Pi_NPM {r['npm']['profit']:,.0f}, "
              f"Pi_NPMc {r['npm_capped']['profit']:,.0f}, Pi_eff {r['eff']['profit']:,.0f}", flush=True)
    print(f"{name}: npm_capped added to all 144 scenarios, saved to {out}")


# ---------------------------------------------------------------------------------------- main

def main() -> None:
    global INSTANCE_DIR, RESULTS_DIR, TREE_TERMINALS, MILL
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("index", nargs="?", type=int, help="instance index in sorted order")
    parser.add_argument("--describe", nargs="+", metavar="INSTANCE",
                        help="print eps_t and sigma_t(kappa_cost) under four scenarios")
    parser.add_argument("--scenarios", type=int, default=None,
                        help="solve only the first N scenarios (smoke tests)")
    parser.add_argument("--kappa1", action="store_true",
                        help="solve only kappa_dev = kappa_cost = 1 (eps_bar = 1..9; sensitivity runs)")
    parser.add_argument("--instances", type=Path, default=None,
                        help=f"instance directory (default {INSTANCE_DIR}); e.g. data/case_study_instances_12")
    parser.add_argument("--results", type=Path, default=None,
                        help=f"results directory (default {RESULTS_DIR}); e.g. results/case_study_12")
    parser.add_argument("--add-npm-capped", type=Path, default=None, metavar="SRC_DIR",
                        help="add capped NPM to the schema-1 result files in SRC_DIR (see docstring)")
    parser.add_argument("--tree", choices=Instance.TREE_TERMINALS, default=TREE_TERMINALS,
                        help=f"entities the routing tree spans (default {TREE_TERMINALS}; "
                             "'all' reproduces results up to case_study_12_cap)")
    parser.add_argument("--mill", default=None,
                        help="id of the mill of a multi-mill set to solve with (mill_main, mill_alt); "
                             "default: the file's first mill (mill_7, the v2 mill)")
    args = parser.parse_args()
    TREE_TERMINALS = args.tree
    MILL = args.mill
    INSTANCE_DIR = args.instances or INSTANCE_DIR
    RESULTS_DIR = args.results or RESULTS_DIR
    if args.describe:
        describe(args.describe)
        return

    path = instance_paths(INSTANCE_DIR)[args.index]
    name = path.stem
    with GRAPH_PATH.open("rb") as file:
        road_graph = RoadGraph(pickle.load(file))
    instance, prov = load_instance(path, road_graph)
    v13 = is_daily(prov)  # one observed day per file: v1.3 and its variants, and v2
    generator_version = None
    if not v13:  # permuted family: the instances must match the generator's version
        sys.path.insert(0, str(Path(__file__).resolve().parent / "permuted"))
        from build_instances import GENERATOR_VERSION as generator_version  # noqa: PLC0415
        if prov["generator_version"] != generator_version:
            raise SystemExit(f"{name} is generator version {prov['generator_version']}, "
                             f"code is {generator_version}")

    n = {t: float(q) for t, q in status_quo_quantities_for_method(instance, HIST_SET_METHOD).items()}
    sigma = case_costs.fixed_costs(instance, prov)
    fruit_value = instance.fruit_price_per_ton * sum(f.quantity for f in instance.farmers)
    seed = int(np.random.SeedSequence([case_costs.MASTER_SEED, 1, args.index])
               .generate_state(1, dtype=np.uint32)[0])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.add_npm_capped:
        add_npm_capped(args.add_npm_capped, name, instance, n, sigma, seed)
        return
    save_path = RESULTS_DIR / f"{name}.json.gz"
    done = []
    if save_path.is_file():
        with gzip.open(save_path, "rt", encoding="utf-8") as file:
            saved = json.load(file)
        if saved.get("schema_version") != SCHEMA_VERSION:
            raise SystemExit(f"{save_path} is schema {saved.get('schema_version')}, code is "
                             f"{SCHEMA_VERSION}: move the old results away before rerunning")
        saved_tree = saved["constants"].get("tree_terminals", "all")  # files without it used "all"
        if saved_tree != TREE_TERMINALS:
            raise SystemExit(f"{save_path} was solved with tree_terminals={saved_tree!r}, this run "
                             f"uses {TREE_TERMINALS!r}: use another --results directory")
        saved_mill = saved["constants"].get("mill", {}).get("id", "mill_7")  # files without it used mill_7
        if saved_mill != instance.mill.id:
            raise SystemExit(f"{save_path} was solved with mill {saved_mill!r}, this run uses "
                             f"{instance.mill.id!r}: use another --results directory")
        done = saved["runs"]
        print(f"Resuming {name}: {len(done)} scenarios already saved")
    done_keys = {tuple(r["scenario"].values()) for r in done}

    # Fixed-cost accounting. sigma_t is t's TOTAL fixed cost and already includes the truck fixed
    # cost F = instance.truck_fixed_cost (case_costs.fixed_costs). The library splits it in
    # two: every route's cost starts at F (Route.calculate_route_tree_cost, and the VRP objective
    # adds F per truck used), and het_costs holds only the part on top of F. So we pass
    # het_t = sigma_t - F; passing sigma_t would charge F twice. Every cost the library forms is
    # then sum of sigma_t + travel: the matching's cost (routing_cost_by_truck_count[k] + sum het),
    # a deviating intermediary's route (route cost - het), and NPM's priority (F + het). het_t can
    # be negative (sigma_t < F, e.g. near the mill or at kappa_cost > 1); only the total sigma_t
    # must be positive (OptimizerParams.validate, spread_costs). The het_costs set here are for
    # kappa_cost = 1 and only matter for setup (the VRPs do not depend on them); each kappa_cost
    # block resets them below.
    t0 = time.perf_counter()
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs={t: s - instance.truck_fixed_cost for t, s in sigma.items()},  # het_t = sigma_t - F
        backend="gurobi", vrp_mode=VRP_MODE, vrp_time_limit_seconds=VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=VRP_MIP_GAP, threads=utils.get_solver_threads(), verbose=False))
    setup_time = time.perf_counter() - t0
    vrp_log = [dict(v) for v in optimizer.vrp_solver.solve_log]

    payload = utils.JobPayload(
        schema_version=SCHEMA_VERSION,
        experiment=EXPERIMENT,
        environment=utils.runtime_environment(),
        constants={
            "eps_bars": EPS_BARS, "kappa_devs": KAPPA_DEVS, "kappa_costs": KAPPA_COSTS,
            "hist_set_method": HIST_SET_METHOD, "vrp_mode": VRP_MODE, "vrp_mip_gap": VRP_MIP_GAP,
            "vrp_time_limit_seconds": VRP_TIME_LIMIT_SECONDS,
            "bisection_tol": BISECTION_TOL, "eps_snap_tol": EPS_SNAP_TOL,
            "generator_version": generator_version,
            "protocol": prov.get("protocol"),
            "fixed_cost_rule": prov["rules"]["fixed_cost"],
            "instance_dir": str(INSTANCE_DIR),
            "tree_terminals": TREE_TERMINALS,
            "variant": prov.get("variant"),
            "mill": {"id": instance.mill.id, "location": list(instance.mill.location)},
        },
        instance={
            # v1.3: an observed day, no cycle; its date stands for the day and every source day
            "name": name, "index": args.index, "cycle": None if v13 else prov["cycle"],
            "day": prov["date"] if v13 else prov["day"],
            "source_day": {t.id: prov["date"] for t in instance.intermediaries} if v13 else prov["source_day"],
            "seed": seed,
            # collections capped at one truck (permuted/cap_collections.py); None if nothing was capped
            "collection_cap": (prov.get("collection_cap") or {}).get("capped"),
            "price_per_ton": instance.fruit_price_per_ton, "fruit_value": fruit_value,
            "n_farmers": len(instance.farmers), "tons": sum(f.quantity for f in instance.farmers),
            "truck_fixed_cost": instance.truck_fixed_cost,
            "n": n, "sigma": sigma,
            "farmers": {f.id: {"q": f.quantity, "home": f.intermediary_id,
                               "paved_to_mill": instance.paved_to_mill.get(f.id),
                               "dirt_to_mill": instance.dirt_to_mill.get(f.id)}
                        for f in instance.farmers},
            "routing_cost_by_truck_count": {str(k): v for k, v in
                                            optimizer.routing_cost_by_truck_count.items()},
            "setup_time": setup_time, "vrp_solves": vrp_log,
        },
    )
    for run in done:
        payload.add_run(run)

    scenarios = selected_scenarios(args)
    current_kappa_cost = None
    for scenario in scenarios:
        if scenario in done_keys:
            continue
        kappa_cost = scenario[2]
        if kappa_cost != current_kappa_cost:
            sigma_k = spread_costs(sigma, kappa_cost)
            # het_t = sigma_t(kappa_cost) - F, as above; the cached VRP routing costs are kept
            optimizer.set_het_costs({t: s - instance.truck_fixed_cost for t, s in sigma_k.items()})
            current_kappa_cost = kappa_cost
        record = run_scenario(optimizer, instance, n, sigma_k, scenario, seed, fruit_value)
        payload.add_run(record)
        payload.save(save_path)
        print(f"{name} eps {scenario[0]:g} dev {scenario[1]:g} cost {scenario[2]:g}: "
              f"{record['status']}, {record['time']:.1f} s, Pi* {record['opt']['profit']:,.0f}, "
              f"Pi_NPM {record['npm']['profit']:,.0f}, Pi_NPMc {record['npm_capped']['profit']:,.0f}, Pi_eff {record['eff']['profit']:,.0f}",
              flush=True)
    print(f"{name}: setup {setup_time:.0f} s, {payload.n_runs} scenarios saved to {save_path}")


if __name__ == "__main__":
    main()
