"""
Checks C1-C6 of the case-study protocol (Section 8) on results/case_study/*.json.gz, plus failed
runs, integrality, LP fallbacks, times and the inefficiency counts of Section 7.

    C1  Pi* >= Pi_NPM >= Pi_eff, and the same for capped NPM (schema 2)
    C2  V = Pi + W_F + W_T + C for the reference solution and the two welfare-range solutions
        (and each of them attains Pi*)
    C3  W_F min <= max, W_T min <= max; unmatched intermediaries have pi_t = 0
    C4  mean eps_t = eps_bar; with kappa_dev = 1 every eps_t = eps_bar
    C5  Pi* nonincreasing in eps_bar, for every instance and (kappa_dev, kappa_cost)
    C6  exact oracle, every VRP proven optimal, every B&B proven optimal (no early stop or time
        limit), every NPM run (uncapped and capped) complete

Tolerances: profits compare up to the B&B's pruning tolerance (1 Rp) plus 1e-9 V (plus 1 Rp for
the welfare reoptimizations, which keep profit >= Pi* - 1 Rp); identities
and equalities to 1e-8 V; epsilons to 1e-8.

Run from the repo root:  python experiments/case_study/check_runs.py [results dir] [--expect N]
(--expect 9 for the --kappa1 sensitivity slices; default 144)
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TAU = 1e-5


def solver_tol(V: float) -> float:
    """The optimizer's money tolerances (prune, welfare re-optimization slack): 1 Rp in runs
    made before they became relative, Tolerances.REL_TOL * V = 1e-8 V since. The larger of
    the two covers both."""
    return max(1.0, 1e-8 * V)


def main() -> None:
    args = sys.argv[1:]
    expect = 144  # --expect N: scenarios per file (9 for the --kappa1 sensitivity slices)
    if "--expect" in args:
        i = args.index("--expect"); expect = int(args[i + 1]); del args[i:i + 2]
    root = Path(args[0]) if args else Path("results/case_study")
    files = sorted(root.glob("*.json.gz"))  # c{cc}_d{dd} (permuted family) or YYYY-MM-DD (v1.3)
    if not files:
        raise SystemExit(f"{root}: no result files")
    violations: dict[str, list[str]] = defaultdict(list)
    times, npm_times, setup, n_runs = [], [], [], 0
    counts = Counter()
    by_curve = defaultdict(list)

    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            job = json.load(file)
        inst = job["instance"]
        name = inst["name"]
        setup.append(inst["setup_time"])
        if job["n_runs"] != expect:
            violations["incomplete"].append(f"{name}: {job['n_runs']} of {expect} scenarios")
        unproven = [v for v in inst["vrp_solves"] if not v.get("proven_optimal")]
        if unproven:
            # runs since Dec 2026 keep each VRP's routes (the incumbent if time-limited)
            saved = "routes saved" if all("routes" in v for v in unproven) else "routes not saved (older run)"
            gaps = ", ".join(f"{v['achieved_mip_gap']:.2%}" for v in unproven if v.get("achieved_mip_gap") is not None)
            violations["C6"].append(f"{name}: {len(unproven)} VRP solve(s) not proven optimal (gap {gaps}; {saved})")
        for r in job["runs"]:
            n_runs += 1
            s = r["scenario"]
            key = f"{name} eps {s['eps_bar']:g} dev {s['kappa_dev']:g} cost {s['kappa_cost']:g}"
            V = r["fruit_value"]
            opt, eff, npm = r["opt"]["profit"], r["eff"]["profit"], r["npm"]["profit"]
            tol = solver_tol(V) + 1e-9 * V
            times.append(r["time"])
            npm_times.append(r["npm"]["time"])

            # C1
            if npm is None or eff is None:
                violations["C1"].append(f"{key}: missing Pi_NPM or Pi_eff")
            elif not (opt >= npm - tol and npm >= eff - tol):
                violations["C1"].append(f"{key}: Pi* {opt:.0f}, NPM {npm:.0f}, eff {eff:.0f}")
            if "npm_capped" in r:  # schema 2
                npm_c = r["npm_capped"]["profit"]
                if npm_c is None or eff is None:
                    violations["C1"].append(f"{key}: missing Pi_NPM (capped)")
                elif not (opt >= npm_c - tol and npm_c >= eff - tol):
                    violations["C1"].append(f"{key}: Pi* {opt:.0f}, NPM capped {npm_c:.0f}, eff {eff:.0f}")
            else:
                counts["runs without npm_capped (schema 1)"] += 1

            # C2
            for label in ("opt", "max_intermediary_welfare", "max_farmer_welfare"):
                sol = r[label]
                if sol is None:
                    violations["C2"].append(f"{key}: no {label} solution")
                    continue
                resid = V - sol["profit"] - sol["farmer_welfare"] - sol["intermediary_welfare"] - sol["cost"]
                if abs(resid) > 1e-8 * V:
                    violations["C2"].append(f"{key}: {label} identity off by {resid / V:.1e} V")
                # the welfare reoptimizations keep profit >= Pi* - the re-optimization slack
                if label != "opt" and abs(sol["profit"] - opt) > tol + solver_tol(V):
                    violations["C2"].append(f"{key}: {label} profit {sol['profit']:.0f} != Pi* {opt:.0f}")
                if not sol["integral"]:
                    counts[f"fractional {label}"] += 1

            # C3
            b = r["welfare_bounds"]
            if b is None or b["WF_min"] > b["WF_max"] + 1e-8 * V or b["WT_min"] > b["WT_max"] + 1e-8 * V:
                violations["C3"].append(f"{key}: welfare bounds {b}")
            for t, row in r["intermediaries"].items():
                if row["in_opt"] is False and abs(row["profit_reference"] or 0.0) > 1e-8 * V:
                    violations["C3"].append(f"{key}: unmatched {t} has pi {row['profit_reference']:.0f}")

            # C4
            eps = np.array([row["eps"] for row in r["intermediaries"].values()])
            if abs(eps.mean() - s["eps_bar"]) > 1e-8:
                violations["C4"].append(f"{key}: mean eps {eps.mean():.12f}")
            if s["kappa_dev"] == 1.0 and np.abs(eps - s["eps_bar"]).max() > 1e-8:
                violations["C4"].append(f"{key}: kappa_dev = 1 but eps not all eps_bar")

            # C6
            if r["vrp_mode"] != "exact" or not r["vrp_all_proven_optimal"]:
                violations["C6"].append(f"{key}: oracle not exact")
            # runs made before the B&B gap test was removed label a search that ended with the
            # bounds equal (gap exactly 0) "early_stop"; that is proven optimality too
            if not (r["status"] == "optimal" or (r["status"] == "early_stop" and r["rel_gap"] == 0.0)):
                violations["C6"].append(f"{key}: B&B status {r['status']}")
            if r["npm"]["status"] != "complete":
                violations["C6"].append(f"{key}: NPM status {r['npm']['status']}")
            if "npm_capped" in r and r["npm_capped"]["status"] != "complete":
                violations["C6"].append(f"{key}: NPM capped status {r['npm_capped']['status']}")

            counts["lp fallbacks"] += len(r["lp_fallbacks"])
            counts["B&B " + r["status"]] += 1
            gain = (opt - eff) / V
            counts["inefficient (gain > 1e-5 V)"] += gain > TAU
            counts["gain in (1e-7 V, 1e-4 V]"] += 1e-7 < gain <= 1e-4
            by_curve[(name, s["kappa_dev"], s["kappa_cost"])].append((s["eps_bar"], opt, V))

    # C5
    for (name, dev, cost), pts in by_curve.items():
        pts.sort()
        for (e0, p0, V), (e1, p1, _) in zip(pts, pts[1:]):
            if p1 > p0 + solver_tol(V):
                violations["C5"].append(f"{name} dev {dev:g} cost {cost:g}: Pi* rises "
                                        f"{p0:.0f} -> {p1:.0f} from eps {e0:g} to {e1:g}")

    q = lambda a: " / ".join(f"{x:.1f}" for x in np.percentile(a, [50, 90, 99, 100]))
    print(f"{len(files)} instances, {n_runs} runs")
    print(f"setup (VRPs) per instance, s (p50 / p90 / p99 / max): {q(setup)}")
    print(f"B&B time per run, s   (p50 / p90 / p99 / max): {q(times)}")
    print(f"NPM time per run, s   (p50 / p90 / p99 / max): {q(npm_times)}")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    print()
    for check in ("incomplete", "C1", "C2", "C3", "C4", "C5", "C6"):
        items = violations.get(check, [])
        print(f"  {'PASS' if not items else 'FAIL'}  {check}: {len(items)} violations")
        for item in items[:5]:
            print(f"        {item}")


if __name__ == "__main__":
    main()
