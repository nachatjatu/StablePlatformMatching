"""
The four output tables of the case-study protocol (Section 9), from results/case_study/*.json.gz.

    instances.csv.gz       one row per (instance, intermediary): cycle, day, source day, n_t, sigma_t,
                           travel cost, fixed-cost noise, seed
    runs.csv.gz            one row per run (instance x scenario): scenario, p, V, farmers, tons; the
                           shift a and the number of eps_t at zero; status, oracle calls, time
                           (one paper_bnb solve: search, final stabilization and both welfare
                           re-solves); Pi*, trucks,
                           fixed and routing cost; the four welfare bounds and the reference solution's
                           welfare; Pi_eff with its trucks and costs; Pi_NPM, k, time; relationships
                           kept; and two derived columns, gain = (Pi* - Pi_eff) / V and
                           efficiency_loss = (C(y*) - C(y_eff)) / V
    intermediaries.csv.gz  one row per (run, intermediary): n_t, eps_t, rho_t, sigma_t(kappa_cost);
                           matched in y* and in y_eff; pi_t in the reference solution; tons assigned
    farmers.csv.gz         one row per (run, farmer): q_f, status-quo intermediary, assigned
                           intermediary, r_f in the reference solution, paved and dirt distance

A run is identified by (instance, eps_bar, kappa_dev, kappa_cost). Money in Rp, quantities in tons.
The reference solution is the optimal solution with the largest intermediary welfare. The code
version (git commit of the runs) is written to tables/README.txt.

Run from the repo root:  python experiments/case_study/build_tables.py [--results DIR] [--out DIR]
Output:                  results/case_study_tables/ (default)
12-intermediary variant: python experiments/case_study/build_tables.py \
                             --results results/case_study_12 --out results/case_study_12_tables
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

RESULTS = Path("results/case_study")
OUT = Path("results/case_study_tables")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help=f"result files (default {RESULTS})")
    parser.add_argument("--out", type=Path, default=OUT, help=f"output directory (default {OUT})")
    args = parser.parse_args()
    results, out = args.results, args.out
    files = sorted(results.glob("*.json.gz"))  # c{cc}_d{dd} (permuted family) or YYYY-MM-DD (v1.3)
    if not files:
        raise SystemExit(f"{results}: no result files")
    if files and files[0].name.startswith("c") and len(files) != 714:
        print(f"warning: {len(files)} result files, expected 714")
    inst_rows, run_rows, int_rows, farm_rows = [], [], [], []
    commits, addon_commits, rules = set(), set(), set()

    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            job = json.load(file)
        inst = job["instance"]
        name, cycle, day = inst["name"], inst["cycle"], inst["day"]
        commits.add(job["environment"]["git"]["commit"])
        added = job["constants"].get("npm_capped_added")
        if added:
            addon_commits.add(added["environment"]["git"]["commit"])
        rules.add(job["constants"]["fixed_cost_rule"])
        for t, n in inst["n"].items():
            inst_rows.append({
                "instance": name, "cycle": cycle, "day": day, "intermediary": t,
                "source_day": inst["source_day"][t], "n_t": n, "sigma_t": inst["sigma"][t],
                "seed": inst["seed"],
            })
        farmers = inst["farmers"]

        for r in job["runs"]:
            s = r["scenario"]
            key = {"instance": name, "eps_bar": s["eps_bar"], "kappa_dev": s["kappa_dev"],
                   "kappa_cost": s["kappa_cost"]}
            V = r["fruit_value"]
            opt, eff, npm = r["opt"], r["eff"], r["npm"]
            ref = r["max_intermediary_welfare"]
            wb = r["welfare_bounds"] or {}
            rel = r["relationships"]
            asg = rel.get("assignment") or {}
            run_rows.append({
                **key, "cycle": cycle, "day": day,
                "price_per_ton": inst["price_per_ton"], "V": V,
                "n_farmers": inst["n_farmers"], "tons": inst["tons"],
                "shift_a": r["shift_a"], "n_eps_zero": r["n_eps_zero"],
                # the run files' "nodes" holds Optimizer.total_oracle_calls (see run_case_study.py)
                "status": r["status"], "oracle_calls": r["nodes"], "time": r["time"],
                "rel_gap": r["rel_gap"], "integral": opt["integral"],
                "profit_opt": opt["profit"], "trucks_opt": opt.get("n_trucks"),
                "fixed_cost_opt": opt.get("fixed_cost"), "routing_cost_opt": opt.get("routing_cost"),
                "cost_opt": opt["cost"],
                "WF_min": wb.get("WF_min"), "WF_max": wb.get("WF_max"),
                "WT_min": wb.get("WT_min"), "WT_max": wb.get("WT_max"),
                "WF_ref": ref["farmer_welfare"], "WT_ref": ref["intermediary_welfare"],
                "cost_ref": ref["cost"],
                "profit_eff": eff["profit"], "trucks_eff": eff["n_trucks"],
                "fixed_cost_eff": eff.get("fixed_cost"), "routing_cost_eff": eff.get("routing_cost"),
                "cost_eff": eff["cost"],
                "profit_npm": npm["profit"], "npm_k": npm["k"], "npm_time": npm["time"],
                # schema 2 (npm_capped); NaN for schema-1 files
                "profit_npm_capped": (r.get("npm_capped") or {}).get("profit"),
                "npm_capped_k": (r.get("npm_capped") or {}).get("k"),
                "npm_capped_time": (r.get("npm_capped") or {}).get("time"),
                "share_farmers_home_matched": rel.get("share_farmers_home_matched"),
                "share_tons_home_matched": rel.get("share_tons_home_matched"),
                "share_farmers_kept": asg.get("share_farmers_kept"),
                "share_tons_kept_same_assignment": asg.get("share_tons_kept_same_assignment"),
                "share_tons_kept_max": asg.get("share_tons_kept_max"),
                "gain": (opt["profit"] - eff["profit"]) / V,
                "efficiency_loss": (opt["cost"] - eff["cost"]) / V,
            })
            tons_by = asg.get("tons_by_intermediary") or {}
            for t, row in r["intermediaries"].items():
                int_rows.append({
                    **key, "intermediary": t, "n_t": row["n"], "eps_t": row["eps"],
                    "rho_t": row["rho"], "sigma_t": row["sigma"], "in_opt": row["in_opt"],
                    "in_eff": row["in_eff"], "profit_ref": row["profit_reference"],
                    "tons_assigned": tons_by.get(t, 0.0 if row["in_opt"] else None),
                })
            for f, row in (r["farmers"] or {}).items():
                info = farmers[f]
                farm_rows.append({
                    **key, "farmer": f, "q_f": info["q"], "home": info["home"],
                    "assigned": row["assigned"], "payment_ref": row["payment_reference"],
                    "paved_to_mill": info["paved_to_mill"], "dirt_to_mill": info["dirt_to_mill"],
                })

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("instances", inst_rows), ("runs", run_rows),
                       ("intermediaries", int_rows), ("farmers", farm_rows)]:
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{name}.csv.gz", index=False, compression="gzip")
        print(f"{name}: {len(df):,} rows")
    addon = (f"Capped NPM added afterwards (--add-npm-capped) by commit(s): {', '.join(sorted(addon_commits))}\n"
             if addon_commits else "")
    (out / "README.txt").write_text(
        "Case-study tables (protocol v1, Section 9), built by experiments/case_study/build_tables.py\n"
        f"from {len(files)} files in {results}.\n"
        f"Runs produced by commit(s): {', '.join(sorted(commits))}\n"
        f"{addon}"
        f"Fixed-cost rule: {' | '.join(sorted(rules))}\n")


if __name__ == "__main__":
    main()
