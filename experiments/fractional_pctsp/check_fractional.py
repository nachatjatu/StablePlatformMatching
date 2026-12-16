"""
Checks of the fractional run (run_fractional.py) against the main whole-farmer run, and the
whole-vs-fractional gap over every (day, scenario).

    F1  complete: 144 scenarios per day, every fractional B&B proven optimal, every VRP proven
        optimal, and every day of the main run has a fractional file (and vice versa)
    F2  same set-up as the main run: seed, mill, n_t, sigma_t, routing cost by truck count
    F3  the whole-farmer check solves reproduce the main run's Pi*
    F4  bracket: Pi_frac <= Pi* (fractional deviations are a superset of whole ones)

Gap = Pi* - Pi_frac >= 0, reported in Rp and as a share of the day's fruit value V. Tolerances:
profits to check_runs.solver_tol(V) + 1e-9 V (as check_runs.py), set-up values to 1e-6.

Run from the repo root:
    python experiments/fractional_pctsp/check_fractional.py [frac dir] [main dir] [--csv OUT]
defaults results/case_study_v13_frac and results/case_study_v13; --csv writes one row per
(day, scenario) with Pi*, Pi_frac and the gap.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "case_study"))
from check_runs import solver_tol  # noqa: E402


def load(directory: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            job = json.load(fh)
        out[job["instance"]["name"]] = job
    if not out:
        raise SystemExit(f"{directory}: no result files")
    return out


def key(run: dict) -> tuple:
    s = run["scenario"]
    return s["eps_bar"], s["kappa_dev"], s["kappa_cost"]


def close(a: dict, b: dict, tol: float = 1e-6) -> bool:
    return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= tol * max(1.0, abs(b[k])) for k in a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frac", nargs="?", type=Path, default=Path("results/case_study_v13_frac"))
    ap.add_argument("main", nargs="?", type=Path, default=Path("results/case_study_v13"))
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    frac, main_run = load(args.frac), load(args.main)
    v = defaultdict(list)
    rows = []

    for name in sorted(set(main_run) - set(frac)):
        v["F1"].append(f"{name}: in the main run, no fractional file")
    for name in sorted(set(frac) - set(main_run)):
        v["F1"].append(f"{name}: fractional file, not in the main run")

    n_checks = 0
    for name in sorted(set(frac) & set(main_run)):
        fj, mj = frac[name], main_run[name]
        fi, mi = fj["instance"], mj["instance"]
        # F1
        if len(fj["runs"]) != 144:
            v["F1"].append(f"{name}: {len(fj['runs'])} of 144 scenarios")
        # F2
        if fi["seed"] != mi["seed"]:
            v["F2"].append(f"{name}: seed {fi['seed']} vs main {mi['seed']}")
        # files without constants.mill were solved with the single v2 mill, mill_7
        mill_f = fj["constants"].get("mill", {}).get("id", "mill_7")
        mill_m = mj["constants"].get("mill", {}).get("id", "mill_7")
        if mill_f != mill_m:
            v["F2"].append(f"{name}: mill {mill_f} vs main {mill_m}")
        if not close(fi["n"], mi["n"]) or not close(fi["sigma"], mi["sigma"]):
            v["F2"].append(f"{name}: n_t or sigma_t differ from the main run")
        rc_f, rc_m = fi["routing_cost_by_truck_count"], mi["routing_cost_by_truck_count"]
        common = set(rc_f) & set(rc_m)  # counts above the cheapest fleet are solved on demand
        if min(rc_f, key=int) != min(rc_m, key=int) or not close({k: rc_f[k] for k in common},
                                                                {k: rc_m[k] for k in common}):
            v["F2"].append(f"{name}: routing costs differ from the main run")
        main_by = {key(r): r for r in mj["runs"]}
        V = mi["fruit_value"]
        tol = solver_tol(V) + 1e-9 * V
        for r in fj["runs"]:
            k = key(r)
            label = f"{name} eps {k[0]:g} dev {k[1]:g} cost {k[2]:g}"
            fr = r["frac"]
            if fr["status"] != "optimal" or not fr["vrp_all_proven_optimal"]:
                v["F1"].append(f"{label}: fractional status {fr['status']}")
                continue
            if k not in main_by:
                v["F1"].append(f"{label}: not in the main run")
                continue
            whole = main_by[k]["opt"]["profit"]
            if "whole_check" in r:  # F3
                n_checks += 1
                wc = r["whole_check"]["profit"]
                if wc is None or abs(wc - whole) > tol:
                    v["F3"].append(f"{label}: whole check {wc} vs main Pi* {whole:.2f}")
            if fr["profit"] > whole + tol:  # F4
                v["F4"].append(f"{label}: Pi_frac {fr['profit']:.2f} > Pi* {whole:.2f}")
            gap = whole - fr["profit"]
            rows.append({"day": name, "eps_bar": k[0], "kappa_dev": k[1], "kappa_cost": k[2],
                         "fruit_value": V, "profit_whole": whole, "profit_frac": fr["profit"],
                         "gap": gap, "gap_share_V": gap / V, "partial_cuts": fr["partial_cuts"],
                         "time_frac": fr["time"], "time_whole": main_by[k]["time"],
                         "same_matching": fr["matched"] == main_by[k]["opt"]["matched"]})

    print(f"days: {len(frac)} fractional, {len(main_run)} main; scenarios compared: {len(rows)}; "
          f"whole-farmer check solves: {n_checks}")
    for c in ["F1", "F2", "F3", "F4"]:
        msgs = v.get(c, [])
        print(f"{c}: {'PASS' if not msgs else f'FAIL ({len(msgs)})'}")
        for m in msgs[:10]:
            print(f"    {m}")
    if rows:
        g = np.array([r["gap"] for r in rows])
        s = 100 * np.array([r["gap_share_V"] for r in rows])
        tf, tw = np.array([r["time_frac"] for r in rows]), np.array([r["time_whole"] for r in rows])
        print(f"gap Pi* - Pi_frac: median {np.median(g):,.0f} Rp, p90 {np.percentile(g, 90):,.0f}, "
              f"max {g.max():,.0f}; zero (<= 1 Rp) in {(g <= 1).mean():.1%} of scenarios")
        print(f"gap as % of fruit value V: median {np.median(s):.3f}%, p90 {np.percentile(s, 90):.3f}%, "
              f"max {s.max():.3f}%")
        print(f"same matching y in {np.mean([r['same_matching'] for r in rows]):.1%}; B&B time "
              f"frac/whole: median {np.median(tf / np.maximum(tw, 1e-9)):.2f}x, "
              f"total {tf.sum() / 3600:.1f} h vs {tw.sum() / 3600:.1f} h")
    if args.csv:
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["day"])
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
