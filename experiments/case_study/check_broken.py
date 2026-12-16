"""Checks B1-B7 of the broken-relationships cap protocol (InstancePipeline/PROTOCOL_Broken_Relationships.tex).

Reads the capped runs results/cap/case_study_v2_mill_main_kappa1_phiPPP_<weight> and the uncapped reference
(the best-first main run's kappa = 1 scenarios, results/bestfirst/case_study_v2_mill_main):

  B1  cap met: the broken share of y*'s reported routes (1 - share_tons_kept_max, or farmers) <= phi + 1e-4
  B2  same inputs as the reference: n_t, sigma_t, eps_t, seed, plain routing costs C(k)
  B3  monotone in phi: Pi*_phi nondecreasing and C(y_eff_phi) nonincreasing in phi
      (Pi_eff_phi is reported, not checked: a tighter cap can move y_eff to a set with lower payments,
      so the profit at y_eff need not be monotone even though its cost is)
  B4  slack cap: where the reference's broken share phi_hat <= phi, Pi*_phi = Pi*_ref (a different y* of
      equal profit is counted, not failed)
  B5  phi = 0: y*_0 contains every collecting truck and keeps every farmer on its own truck (broken share 0).
      (The third part of the protocol's B5, R_0(y*_0) = the trucks' own cheapest routes, needs routing
      solves and is not checked here.)
  B6  routing proofs: every routing MIP proven optimal or proven infeasible; largest achieved gap; MIPs per phi
  B7  phi = 1 reproduces the reference (on the days present in the phi = 1 folder)

Money tolerance 1e-8 V (>= 1 IDR), broken shares 1e-4.

    python experiments/case_study/check_broken.py [--root results/cap] [--weight tons]
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

REF = Path("results/bestfirst/case_study_v2_mill_main")
MONEY_TOL = 1e-8   # share of V
SHARE_TOL = 1e-4


def load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def key(run: dict) -> tuple:
    return tuple(run["scenario"].values())


def broken(run: dict, weight: str) -> float:
    a = run["relationships"]["assignment"]
    return 1.0 - (a["share_tons_kept_max"] if weight == "tons" else a["share_farmers_kept"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, default=Path("results/cap"))
    p.add_argument("--weight", choices=("tons", "farmers"), default="tons")
    args = p.parse_args()

    folders = {}
    for d in sorted(args.root.glob(f"case_study_v2_mill_main_kappa1_phi*_{args.weight}")):
        folders[int(d.name.split("_phi")[1][:3]) / 100] = d
    phis = sorted(folders)
    print("caps:", phis)

    # results[phi][(day, scenario)] = run; inst[phi][day] = instance block
    res, inst = defaultdict(dict), defaultdict(dict)
    for phi, d in folders.items():
        for f in sorted(d.glob("*.json.gz")):
            data = load(f)
            assert data["constants"]["max_broken_share"] == phi, f
            inst[phi][f.name] = data["instance"]
            for r in data["runs"]:
                res[phi][(f.name, key(r))] = r
    ref, ref_inst = {}, {}
    for f in sorted(REF.glob("*.json.gz")):
        data = load(f)
        ref_inst[f.name] = data["instance"]
        for r in data["runs"]:
            if r["scenario"]["kappa_dev"] == 1.0 and r["scenario"]["kappa_cost"] == 1.0:
                ref[(f.name, key(r))] = r

    fails = defaultdict(list)
    tol = lambda r: MONEY_TOL * r["fruit_value"]  # noqa: E731

    for phi in phis:
        R = res[phi]
        n_status = sum(r["status"] != "optimal" for r in R.values())
        if n_status:
            fails["status"].append((phi, n_status))
        # B1
        excess = max(broken(r, args.weight) - phi for r in R.values())
        for k, r in R.items():
            if broken(r, args.weight) > phi + SHARE_TOL:
                fails["B1"].append((phi, k))
        # B2
        for day, I in inst[phi].items():
            J = ref_inst[day]
            for fld in ("n", "sigma", "seed"):
                if I[fld] != J[fld]:
                    fails["B2"].append((phi, day, fld))
            ck = {k: v for k, v in I["routing_cost_by_truck_count"].items() if k in J["routing_cost_by_truck_count"]}
            if any(abs(v - J["routing_cost_by_truck_count"][k]) > 1e-6 for k, v in ck.items()):
                fails["B2"].append((phi, day, "C(k)"))
        for k, r in R.items():
            e_cap = {t: v["eps"] for t, v in r["intermediaries"].items()}
            e_ref = {t: v["eps"] for t, v in ref[k]["intermediaries"].items()}
            if e_cap != e_ref:
                fails["B2"].append((phi, k, "eps"))
        # B4
        slack = same_y = 0
        for k, r in R.items():
            if broken(ref[k], args.weight) <= phi + 1e-12:
                slack += 1
                if abs(r["opt"]["profit"] - ref[k]["opt"]["profit"]) > tol(r):
                    fails["B4"].append((phi, k))
                same_y += r["opt"]["matched"] == ref[k]["opt"]["matched"]
        # B6
        unproven = sum(r["vrp_gaps"]["n_unproven"] for r in R.values())
        named = sum(r["vrp_gaps"]["n_named"] for r in R.values())
        infeas = sum(r["vrp_gaps"]["n_infeasible"] for r in R.values())
        gaps = [r["vrp_gaps"]["max_achieved_gap"] for r in R.values() if r["vrp_gaps"]["max_achieved_gap"] is not None]
        if unproven:
            fails["B6"].append((phi, unproven))
        print(f"phi {phi:.1f}: {len(R)} scenarios, not optimal {n_status}; B1 max excess {excess:+.2e}; "
              f"B4 slack {slack} (same y* {same_y}); B6 named MIPs {named}, infeasible {infeas}, unproven {unproven}, "
              f"max gap {max(gaps, default=0):.1e}")

    # B3 (adjacent caps; the tightest first)
    info = defaultdict(list)
    for a, b in zip(phis, phis[1:]):
        for k in res[a].keys() & res[b].keys():
            ra, rb = res[a][k], res[b][k]
            t = tol(ra)
            if ra["opt"]["profit"] > rb["opt"]["profit"] + t:
                fails["B3 Pi*"].append((a, b, k))
            if ra["eff"]["profit"] > rb["eff"]["profit"] + t:
                info["Pi_eff rises as the cap tightens"].append((ra["eff"]["profit"] - rb["eff"]["profit"]) / ra["fruit_value"])
            if ra["eff"]["cost"] < rb["eff"]["cost"] - t:
                fails["B3 C(y_eff)"].append((a, b, k))
    # ... and every cap against the uncapped reference
    for phi in phis:
        for k, r in res[phi].items():
            if r["opt"]["profit"] > ref[k]["opt"]["profit"] + tol(r):
                fails["B3 vs ref"].append((phi, k))

    # B5
    if 0.0 in res:
        for k, r in res[0.0].items():
            collecting = {t for t, v in r["intermediaries"].items() if v["n"] > 0}  # trucks with status-quo tons
            if not collecting <= set(r["opt"]["matched"]):
                fails["B5 collecting"].append(k)
            if broken(r, args.weight) > SHARE_TOL:
                fails["B5 broken"].append(k)

    # B7
    if 1.0 in res:
        n7 = 0
        for k, r in res[1.0].items():
            n7 += 1
            if (abs(r["opt"]["profit"] - ref[k]["opt"]["profit"]) > tol(r) or r["opt"]["matched"] != ref[k]["opt"]["matched"]
                    or abs(r["eff"]["profit"] - ref[k]["eff"]["profit"]) > tol(r)):
                fails["B7"].append(k)
        print(f"B7: {n7} scenarios at phi = 1 compared with the reference")

    print()
    for name, v in info.items():
        print(f"  INFO  {name}: {len(v)} adjacent pairs, largest {100 * max(v):.2f}% of V")
    for check in ["status", "B1", "B2", "B3 Pi*", "B3 C(y_eff)", "B3 vs ref", "B4", "B5 collecting",
                  "B5 broken", "B6", "B7"]:
        v = fails.get(check, [])
        print(f"  {'PASS' if not v else 'FAIL'}  {check}: {len(v)} violations" + (f"  e.g. {v[:3]}" if v else ""))


if __name__ == "__main__":
    main()
