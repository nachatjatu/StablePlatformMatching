"""
Daily instances (Part I of the note): one instance per eligible day with a matching decision.

Day i, with T_i = the trucks with complete coverage that day (common.complete_coverage):
  - eligible at level m if |T_i| >= m; an instance if eligible at m = M_RUNS (8) and at least two
    trucks of T_i make a collection;
  - intermediaries: T_i, whether or not they collect (a truck without complete coverage is left
    out, not treated as idle);
  - farmers F_i: one node per kept pickup (step2_farmers.py) by a truck of T_i that day, id
    "<farmer>_<j>" (j-th pickup of that farmer in the year). A farmer collected twice in a day has
    two nodes, as in the existing instances;
  - quantities: the farmer's mean pickup (existing proxy); each truck's daily total is scaled into
    [2, 9] t, then apportioned in tenths of a ton (largest remainder, every node at least 0.1 t),
    so the rounded total stays within both bounds;
  - status quo of t: the nodes of farmers in H_t (t's network, Section 7), whichever truck
    collected them that day, written as t's single historical route. Load with
    hist_set_method="original": then n_t = sum of q_f over H_t and F_i, and a farmer in two
    networks counts for both;
  - each farmer node keeps `intermediary_id` (the truck that collected it that day), and `farmer`
    and `networks` for reference;
  - mill: the instance mill; fixed costs as in the case study (provenance travel_cost_to_mill,
    fixed_cost_noise = 0: no noise on observed days), read by case_study/case_costs.fixed_costs.

A block is a maximal run of consecutive eligible days (m = 8).

Writes data/daily_instances/instances_<farmers folder>/<date>.yaml and instances.csv (one row per
instance, all eligible days with the reason a day is not an instance).

Run from the repository root:
    python3 experiments/archive/daily_instances/build_instances.py [--r R] [--g G] [--undetermined-as-one]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "case_study"))
import common as C  # noqa: E402

GENERATOR_VERSION = 1


def apportion_tenths(raw: np.ndarray) -> np.ndarray:
    """Tenths of a ton per node: the scaled raw quantities, total in [20, 90] tenths, each >= 1."""
    total = raw.sum()
    scale = (C.MAX_TOTAL / total) if total > C.MAX_TOTAL else (C.MIN_TOTAL / total if total < C.MIN_TOTAL else 1.0)
    tenths = raw * scale * 10
    target = int(min(max(round(tenths.sum()), round(C.MIN_TOTAL * 10)), round(C.MAX_TOTAL * 10)))
    target = max(target, len(raw))  # every node at least 0.1 t
    base = np.maximum(np.floor(tenths).astype(int), 1)
    rem = tenths - np.floor(tenths)
    order = np.argsort(-rem, kind="stable")
    k = 0
    while base.sum() < target:
        base[order[k % len(base)]] += 1
        k += 1
    order_down = np.argsort(rem, kind="stable")
    k = 0
    while base.sum() > target:
        j = order_down[k % len(base)]
        if base[j] > 1:
            base[j] -= 1
        k += 1
    return base


def blocks(eligible_days: list[pd.Timestamp]) -> dict[pd.Timestamp, int]:
    out, b, prev = {}, 0, None
    for d in sorted(eligible_days):
        if prev is None or (d - prev).days > 1:
            b += 1
        out[d] = b
        prev = d
    return out


def travel_costs() -> dict[str, float]:
    import case_costs as case_study  # experiments/case_study

    any_day = sorted(C.ANON_ALL.glob("*.yaml"))[0]  # every file lists all 14 trucks at their bases
    return case_study.road_travel_costs(any_day), case_study.travel_cost_constants()


def main() -> None:
    th = C.load_thresholds()
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=float, default=th["r_metres"])
    ap.add_argument("--g", type=int, default=th["g_days"])
    ap.add_argument("--undetermined-as-one", action="store_true")
    ap.add_argument("--m", type=int, default=C.M_RUNS)
    args = ap.parse_args()

    fdir = C.farmers_dir(args.r, args.g, args.undetermined_as_one)
    out_dir = C.DATA / f"instances_{fdir.name}_m{args.m}"
    out_dir.mkdir(parents=True, exist_ok=True)
    static = C.load_static()
    base = {t["id"]: t["location"] for t in static["trucks"]}
    travel, travel_constants = travel_costs()

    pk = C.load_pickups().merge(pd.read_csv(fdir / "pickups.csv.gz")[["pickup", "farmer", "kept"]], on="pickup")
    pk = pk[pk.kept].sort_values(["time", "pickup"])
    pk["j"] = pk.groupby("farmer").cumcount()
    farmers = pd.read_csv(fdir / "farmers.csv", keep_default_na=False).set_index("farmer")
    networks = {f: (n.split(";") if n else []) for f, n in farmers.networks.items()}

    cov = C.complete_coverage()
    covered_by_day = cov[cov.complete].groupby("date").truck.apply(lambda s: sorted(s))
    eligible = [d for d, ts in covered_by_day.items() if len(ts) >= args.m]
    block_of = blocks(eligible)

    rows = []
    for day in sorted(eligible):
        trucks = covered_by_day[day]
        p = pk[(pk.date == day) & pk.truck.isin(trucks)]
        collecting = sorted(p.truck.unique())
        row = {"date": day.date().isoformat(), "block": block_of[day], "trucks_covered": len(trucks),
               "trucks_collecting": len(collecting), "farmers": p.farmer.nunique(),
               "pickups": len(p), "instance": len(collecting) >= 2}
        if not row["instance"]:
            row["tons"] = 0.0
            rows.append(row)
            continue
        q = {}
        for _t, g in p.groupby("truck"):
            tenths = apportion_tenths(farmers.loc[g.farmer, "q_mean"].to_numpy(float))
            q.update(dict(zip(g.pickup, tenths / 10, strict=True)))
        farmer_nodes = []
        for x in p.itertuples():
            farmer_nodes.append({
                "farmer_id": f"{x.farmer}_{x.j}", "intermediary_id": x.truck,
                "location": [float(farmers.at[x.farmer, "lat"]), float(farmers.at[x.farmer, "lon"])],
                "quantity": float(q[x.pickup]), "farmer": x.farmer, "networks": networks[x.farmer],
            })
        intermediaries = [{
            "intermediary_id": t, "location": base[t], "capacity": C.CAPACITY,
            "routes": [r] if (r := [n["farmer_id"] for n in farmer_nodes if t in n["networks"]]) else [],
        } for t in trucks]
        row["tons"] = round(sum(n["quantity"] for n in farmer_nodes), 1)
        row["sum_n_t"] = round(sum(n["quantity"] * len(set(n["networks"]) & set(trucks)) for n in farmer_nodes), 1)
        inst = {
            "instance_id": row["date"],
            "farmers": farmer_nodes,
            "intermediaries": intermediaries,
            "mills": [static["mill"]],
            "provenance": {
                "generator": "experiments/archive/daily_instances/build_instances.py",
                "generator_version": GENERATOR_VERSION,
                "date": row["date"], "block": row["block"], "m": args.m,
                "farmers": fdir.name, "r_metres": args.r, "g_days": args.g,
                "undetermined_as_one": args.undetermined_as_one,
                "trucks_collecting": collecting,
                "hist_set_method": "original",
                "travel_cost_to_mill": {t: travel[t] for t in trucks},
                "travel_cost_constants": travel_constants,
                "fixed_cost_noise": {t: 0.0 for t in trucks},
                "rules": {
                    "intermediaries": "trucks with complete coverage (>= 90% of 10-minute slots)",
                    "farmers": "kept pickups by those trucks that day, one node per pickup",
                    "quantity": "farmer mean pickup; truck daily total scaled into [2, 9] t; "
                                "apportioned in 0.1 t (largest remainder, >= 0.1 t each)",
                    "status_quo": "routes = [nodes of farmers in the truck's network]",
                    "fixed_cost": "truck fixed cost + 2 * travel_cost_to_mill (no noise)",
                },
            },
        }
        with open(out_dir / f"{row['date']}.yaml", "w") as fh:
            yaml.safe_dump(inst, fh, sort_keys=False)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "instances.csv", index=False)
    n_inst = int(table.instance.sum())
    print(f"{len(eligible)} eligible days at m = {args.m}; {n_inst} instances "
          f"({len(eligible) - n_inst} without two collecting trucks) -> {out_dir.relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
