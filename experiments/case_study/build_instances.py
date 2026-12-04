"""
Case-study instance family (protocol v1, Nov 30 2026, Sections 4.1-4.5): the 14 observed days
(cycle 0) plus 50 permuted cycles of the two weeks, 14 + 50 x 14 = 714 instances.

  - Day d = 1..14 is the d-th observed day in calendar order (2020-08-27 .. 2020-09-09). The
    collection C_{t,d} of intermediary t on day d is the set of farmers (with quantities) whose
    intermediary is t in that day's file, plus t's recorded routes on that day.
  - Cycle 0: the observed days exactly, no permutation and no noise.
  - Cycles 1..50: for every (cycle, intermediary) one permutation pi of the 14 days made of
    non-overlapping swaps of days adjacent on the 14-day CYCLE (day 14 and day 1 are adjacent).
    It is the protocol's walk (with prob. 1/2 swap the current day with the next and skip two,
    else move one) run once around the cycle from a uniformly random start day s, over the 13
    pairs (s, s+1), ..., (s+12, s+13) mod 14. The start makes every day equally likely to move
    (8.89 of 14 in expectation, as on the line), where the line walk moves day 14 only a third
    of the time. Day d of cycle c gives intermediary t the collection C_{t, pi_{c,t}(d)}.
    Relationships are unchanged (a farmer keeps his intermediary).
  - Noise, one independent draw per permuted instance (cycle 0 has none):
      quantities  q_f <- clip(round(10 (q_f + u_f)) / 10, 0.1, 9),  u_f ~ U[-0.5, 0.5]
                  (nearest 0.1 t: unbiased, and on the 0.1 t grid the routing DP requires). A
                  collection may exceed one truck (K = 9 t) after noise; that is not capped, since
                  the platform routes farmers to trucks freely and every instance's total stays
                  well within the fleet (checked by check_instances.py).
      fixed costs sigma_t = truck fixed cost + 2 * travel_t + nu_t,  nu_t ~ Normal(mean 0, SD 50,000 Rp)
                  travel_t is the one-way cost from t's location to the mill along the shortest
                  path on the full road graph (paved Instance.TRUCK_COST_PER_KM, dirt that times
                  RoadGraph.DIRT_FACTOR), so 2 * travel_t is a round trip. It is a property of
                  the intermediary, the same in every instance (not the day's routing tree, whose
                  path to the mill depends on which farmers harvested). travel_t and nu_t are
                  stored; sigma_t is computed at load time with the instance's own truck fixed
                  cost (see fixed_costs below).
    The rules are recorded in every file.

Seeds: SeedSequence([MASTER_SEED, c]) is split into one stream per intermediary (sorted IDs)
for the permutations of cycle c; SeedSequence([MASTER_SEED, c, d]) gives the noise of day d,
drawn in instance order (farmers, then intermediaries, as laid out in the file).

Output (never regenerated once used; rerunning refuses to overwrite unless --force):
    data/case_study_instances/c{cc}_d{dd}.yaml   one instance per file, the base-day format plus
                                                 a `provenance` block (source days, noise draws,
                                                 seeds, rules)
    data/case_study_instances/instances.csv      one row per (instance, intermediary)
    data/case_study_instances/permutations.csv   one row per (cycle, intermediary): pi as a list

Run from the repo root:  python experiments/case_study/build_instances.py [--force]
Then:                    python experiments/case_study/check_instances.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from stable_platform_matchings.domain.instance import Instance

GENERATOR_VERSION = 5  # 2: wraparound, nearest rounding; 3: no capacity cap; 4: observed entity order;
                       # 5: sigma = truck + 2 * road-graph travel cost + N(0, 50k^2)
MASTER_SEED = 20261130
N_CYCLES = 50
N_DAYS = 14

BASE_DIR = Path("data/anon_14_day_instances")
OUT_DIR = Path("data/case_study_instances")
GRAPH_PATH = Path("data/graph_0-14960_00_new.pickle")

# current noise rules (protocol Q1, Q2)
MAX_PERTURB = 0.5
MIN_QUANTITY = 0.1
MAX_QUANTITY = 9.0
FIXED_COST_NOISE_SD = 50_000.0
FIXED_COST_TRAVEL_FACTOR = 2.0  # round trip


def load_base_days() -> tuple[list[str], list[dict]]:
    paths = sorted(p for p in BASE_DIR.glob("2020-*.yaml"))
    if len(paths) != N_DAYS:
        raise FileNotFoundError(f"expected {N_DAYS} observed days in {BASE_DIR}, found {len(paths)}")
    days = []
    for path in paths:
        with path.open() as file:
            days.append(yaml.safe_load(file))
    return [p.stem for p in paths], days


def collections_by_day(days: list[dict]) -> tuple[list[str], dict, list[dict]]:
    """
    Intermediary IDs in the observed files' order (the same on every day), their static data, and
    per day: t -> (farmers in file order, routes). Instances keep this layout -- intermediaries in
    file order, each collection's farmers in its source day's order -- so cycle 0 reproduces the
    observed files exactly; entity order matters for tie-breaking and degenerate LP vertices.
    """
    static = {t["intermediary_id"]: {"capacity": t["capacity"], "location": t["location"]}
              for t in days[0]["intermediaries"]}
    ids = [t["intermediary_id"] for t in days[0]["intermediaries"]]
    for day in days:
        if [t["intermediary_id"] for t in day["intermediaries"]] != ids:
            raise ValueError("observed days list the intermediaries in different orders")
    out = []
    for day in days:
        coll = {t: {"farmers": [], "routes": []} for t in ids}
        for farmer in day["farmers"]:
            coll[farmer["intermediary_id"]]["farmers"].append(farmer)
        for t in day["intermediaries"]:
            if {"capacity": t["capacity"], "location": t["location"]} != static[t["intermediary_id"]]:
                raise ValueError(f"intermediary {t['intermediary_id']} differs across days")
            coll[t["intermediary_id"]]["routes"] = t["routes"]
        out.append(coll)
    return ids, static, out


def draw_permutation(rng: np.random.Generator) -> tuple[list[int], int]:
    """
    Non-overlapping swaps of days adjacent on the 14-day cycle: the protocol's walk run from a
    random start day s over the pairs (s+k, s+k+1) mod 14, k = 0..12. Returns pi, with
    pi[d-1] = source day of day d, and s (1-based).
    """
    start = int(rng.integers(N_DAYS))  # 0-based position of the start day
    pi = list(range(1, N_DAYS + 1))
    k = 0
    while k <= N_DAYS - 2:
        if rng.random() < 0.5:
            i, j = (start + k) % N_DAYS, (start + k + 1) % N_DAYS
            pi[i], pi[j] = pi[j], pi[i]
            k += 2
        else:
            k += 1
    return pi, start + 1


def permutations_for_cycle(cycle: int, ids: list[str]) -> tuple[dict[str, list[int]], dict[str, int | None]]:
    if cycle == 0:
        return {t: list(range(1, N_DAYS + 1)) for t in ids}, {t: None for t in ids}
    by_id = sorted(ids)  # streams assigned by sorted ID, independent of the layout order
    streams = np.random.SeedSequence([MASTER_SEED, cycle]).spawn(len(by_id))
    draws = {t: draw_permutation(np.random.default_rng(s)) for t, s in zip(by_id, streams, strict=True)}
    return {t: d[0] for t, d in draws.items()}, {t: d[1] for t, d in draws.items()}


def perturb_quantity(q: float, u: float) -> float:
    """Nearest 0.1 t, clipped to [0.1, 9]; the result is an exact multiple of 0.1 up to float error."""
    return float(np.clip(np.round((q + u) * 10.0) / 10.0, MIN_QUANTITY, MAX_QUANTITY))


def build_instance(cycle: int, day: int, dates: list[str], ids: list[str], static: dict,
                   colls: list[dict], mills: list, pis: dict[str, list[int]],
                   starts: dict[str, int | None], travel: dict[str, float]) -> dict:
    source = {t: pis[t][day - 1] for t in ids}
    farmers, intermediaries = [], []
    for t in ids:
        c = colls[source[t] - 1][t]
        farmers += [dict(f) for f in c["farmers"]]
        intermediaries.append({"capacity": static[t]["capacity"], "intermediary_id": t,
                               "location": static[t]["location"], "routes": c["routes"]})
    observed_q = {f["farmer_id"]: float(f["quantity"]) for f in farmers}
    if cycle == 0:
        u = {f["farmer_id"]: 0.0 for f in farmers}
        nu = {t: 0.0 for t in ids}
    else:
        ss = np.random.SeedSequence([MASTER_SEED, cycle, day])
        q_ss, c_ss = ss.spawn(2)
        q_rng, c_rng = np.random.default_rng(q_ss), np.random.default_rng(c_ss)
        u = {f["farmer_id"]: float(q_rng.uniform(-MAX_PERTURB, MAX_PERTURB)) for f in farmers}
        nu = {t: float(c_rng.normal(0.0, FIXED_COST_NOISE_SD)) for t in ids}
        for f in farmers:
            f["quantity"] = perturb_quantity(observed_q[f["farmer_id"]], u[f["farmer_id"]])
    return {
        "instance_id": f"c{cycle:02d}_d{day:02d}",
        "farmers": farmers,
        "intermediaries": intermediaries,
        "mills": mills,
        "provenance": {
            "generator_version": GENERATOR_VERSION,
            "master_seed": MASTER_SEED,
            "cycle": cycle,
            "day": day,
            "date": dates[day - 1],
            "noise_seed_sequence": [MASTER_SEED, cycle, day] if cycle else None,
            "source_day": source,
            "permutation_start_day": starts,
            "source_date": {t: dates[source[t] - 1] for t in ids},
            "observed_quantity": observed_q,
            "quantity_noise": u,
            "fixed_cost_noise": nu,
            "travel_cost_to_mill": travel,
            "travel_cost_constants": travel_cost_constants(),
            "rules": {
                "permutation": "non-overlapping swaps of days adjacent on the 14-day cycle "
                               "(protocol walk from a random start day, wraparound)",
                "quantity": f"clip(round(10 (q + u)) / 10, {MIN_QUANTITY}, {MAX_QUANTITY}), "
                            f"u ~ U[-{MAX_PERTURB}, {MAX_PERTURB}]",
                "fixed_cost": f"truck fixed cost + {FIXED_COST_TRAVEL_FACTOR:g} * travel_cost_to_mill + nu, "
                              f"nu ~ Normal(mean 0, SD {FIXED_COST_NOISE_SD:.0f} Rp); travel_cost_to_mill = "
                              "one-way shortest path on the full road graph, in Rp; computed at load time",
            },
        },
    }


def travel_cost_constants() -> dict[str, float]:
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    return {"truck_cost_per_m": float(Instance.TRUCK_COST_PER_M),
            "dirt_factor": float(RoadGraph.DIRT_FACTOR)}


def road_travel_costs(day_path: Path) -> dict[str, float]:
    """
    One-way travel cost (Rp) from each intermediary's location to the mill along the shortest
    path on the full road graph, with the routing's edge weights (dirt edges DIRT_FACTOR x their
    length) and unit cost. Locations are static, so one observed day gives every intermediary.
    """
    import pickle
    import networkx as nx
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(day_path)
    instance.set_graph(graph)
    mill = instance.entity_id_to_graph_node[instance.mill.id]
    lengths = nx.single_source_dijkstra_path_length(graph.undirected_graph, mill, weight="weight")
    return {t.id: float(lengths[instance.entity_id_to_graph_node[t.id]] * instance.truck_cost_per_m)
            for t in instance.intermediaries}


def fixed_costs(instance, provenance: dict) -> dict[str, float]:
    """
    sigma_t = truck fixed cost + 2 * travel_t + nu_t for a loaded Instance (no graph needed). Uses
    the instance's own truck fixed cost, so sigma_t and the routing costs share one constant, and
    refuses if the stored travel costs were computed with other unit costs than the current ones.

    The result is the TOTAL fixed cost, including F = truck fixed cost. The optimizer's routes
    already charge F per truck, so the runner passes het_costs = sigma_t - F (run_case_study.py).
    F is read from the code's constant, not from the instance file: changing
    Instance.TRUCK_FIXED_COST changes sigma_t too (the runs record the F they used).
    """
    if provenance["travel_cost_constants"] != travel_cost_constants():
        raise ValueError(f"travel costs stored with {provenance['travel_cost_constants']}, "
                         f"current constants are {travel_cost_constants()}; regenerate the instances")
    return {t.id: instance.truck_fixed_cost
            + FIXED_COST_TRAVEL_FACTOR * provenance["travel_cost_to_mill"][t.id]
            + provenance["fixed_cost_noise"][t.id] for t in instance.intermediaries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing instance set")
    args = parser.parse_args()
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()) and not args.force:
        sys.exit(f"{OUT_DIR} already holds instances; they must not be regenerated (use --force "
                 "only if no run has used them yet).")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dates, days = load_base_days()
    ids, static, colls = collections_by_day(days)
    mills = days[0]["mills"]
    travel = road_travel_costs(sorted(BASE_DIR.glob("2020-*.yaml"))[0])
    assert set(travel) == set(ids)

    inst_rows, perm_rows = [], []
    for cycle in range(N_CYCLES + 1):
        pis, starts = permutations_for_cycle(cycle, ids)
        perm_rows += [{"cycle": cycle, "intermediary": t, "start_day": starts[t], "pi": json.dumps(pis[t])}
                      for t in ids]
        for day in range(1, N_DAYS + 1):
            inst = build_instance(cycle, day, dates, ids, static, colls, mills, pis, starts, travel)
            with (OUT_DIR / f"{inst['instance_id']}.yaml").open("w") as file:
                yaml.safe_dump(inst, file, sort_keys=False)
            prov = inst["provenance"]
            for t in ids:
                mine = [f for f in inst["farmers"] if f["intermediary_id"] == t]
                inst_rows.append({
                    "instance": inst["instance_id"], "cycle": cycle, "day": day,
                    "intermediary": t, "source_day": prov["source_day"][t],
                    "n_farmers": len(mine), "n_t": round(sum(f["quantity"] for f in mine), 10),
                    "n_t_observed": round(sum(prov["observed_quantity"][f["farmer_id"]] for f in mine), 10),
                    "travel_cost_to_mill": travel[t],
                    "fixed_cost_noise": prov["fixed_cost_noise"][t],
                    "noise_seed": json.dumps(prov["noise_seed_sequence"]),
                })

    for name, rows in [("instances.csv", inst_rows), ("permutations.csv", perm_rows)]:
        with (OUT_DIR / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {(N_CYCLES + 1) * N_DAYS} instances to {OUT_DIR} (master seed {MASTER_SEED})")


if __name__ == "__main__":
    main()
