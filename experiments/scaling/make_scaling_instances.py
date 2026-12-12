"""Generate the scaling instances once and write them as case-study instance files.

Each file is one synthetic day in the format of the case-study instance sets
(data/case_study_instances_v2_mills), so case_study_scaling.py solves it with the case-study code
(run_case_study.load_instance, case_costs.fixed_costs, --mill), and the same files can be inspected,
validated and re-solved without re-running the generator.

Instance j (= array index j, the j-th file in sorted order) has T = T_LEVELS[j // N_REPLICATES]
intermediaries and replicate r = j % N_REPLICATES, with the seed streams of the earlier exp_18_v2
job j (SeedSequence([BASE_SEED, j]) spawned into intermediary, calendar, day-sampling and solver
seeds) and its calendar (two 14-day cycles; the day is drawn from the second). The solver seed is
stored in the provenance. Farmers are placed on the road network (SUPPORT = road_nodes: the
road-graph nodes, weighted by the road length each stands for), none within BASE_EXCLUSION_M of any
base, with alpha and sigmas fitted on that support (data/generator_v2_roads, fit_alpha_sigma.py);
so the farmers differ from exp_18_v2's, which used a 250 m grid.

Every file lists every mill of the multi-mill case-study set, with the same ids, locations and order
(mill_7 first, then mill_main, mill_alt, mill_c01, ...; read from its MANIFEST.json), and stores
one-way travel costs from every intermediary to every mill (provenance.travel_cost_to_mills), so the
mill is chosen at solve time. Travel costs are computed as case_costs.road_travel_costs does
(shortest path on the full road graph, routing edge weights, nearest-node snapping); the build checks
this against the travel costs stored in the case-study set, for every mill and truck.

Farmers: one per generated pickup on the day, with its tons (scaled_quantity: each truck-day at most
9 t) and its one intermediary; every intermediary's status quo (`routes`) is its own farmers that day,
as in the case study (hist_set_method instance_farmers). Intermediaries with no farmer that day are
present with an empty status quo. provenance.intermediary_types records which of the 14 calibration
trucks each generated intermediary is modelled on.

    python experiments/scaling/make_scaling_instances.py [--out data/scaling_instances_v2] [--workers 8]

Writes the instance files and MANIFEST.json (SHA-256 of every file; the set's fingerprint is the first
16 hex digits of the manifest's SHA-256). data/ is not in git: rsync the folder to the cluster.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "case_study"))
import case_costs  # noqa: E402

from stable_platform_matchings import InstanceGenerator  # noqa: E402
from stable_platform_matchings.domain.instance import Instance  # noqa: E402
from stable_platform_matchings.graphs.road_graphs import RoadGraph  # noqa: E402

BASE_SEED = 20261129  # the seed of the exp_18 jobs
T_LEVELS = [15, 30, 45, 60, 75, 90, 105, 120, 135, 150]
N_REPLICATES = 10
N_INSTANCES = len(T_LEVELS) * N_REPLICATES

CALIBRATION_DIR = Path("data/generator_v2")  # the v2 data (build_calibration_v2.py)
FARMERS_CSV_PATH = CALIBRATION_DIR / "farmers.csv"  # both the full history and the inactivity data
INTERMEDIARIES_CSV_PATH = CALIBRATION_DIR / "intermediaries.csv"
# inactivity: an intermediary is inactive on a day when it is tracked and collects nothing. The daily
# rate is drawn from the 124 v2 days' idle_share = 1 - (trucks collecting) / (trucks with complete GPS
# coverage after S5): pooled 1 - 978 / 1,194 = 18.1%. Days without GPS are missing data, so the share
# of the 14 trucks with no farmers (43.7%) would overstate inactivity. See build_calibration_v2.py.
COVERAGE_CSV_PATH = CALIBRATION_DIR / "coverage_by_day.csv"
# farmers on the road network, none at a base: candidate locations are the road-graph nodes (the
# points the solver snaps every location to; weighted by the road length each stands for), and no
# farmer lies within BASE_EXCLUSION_M of any intermediary's base: the case study's rule (b) of S3
# (InstancePipeline config DEPOT_RADIUS_M with DEPOT_ANY_TRUCK). The generator has only the static
# bases, not the case study's depot points (endpoint clusters), so the rule is applied to the bases.
SUPPORT = "road_nodes"
BASE_EXCLUSION_M = 200.0  # case study S3(b): within 200 m of any intermediary's base
FIT_DIR = Path("data/generator_v2_roads")  # alpha and sigmas fitted on that support (fit_alpha_sigma.py)
ALPHA_JSON_PATH = FIT_DIR / "alpha.json"
SIGMAS_JSON_PATH = FIT_DIR / "sigmas.json"
CALIBRATION_FILES = [CALIBRATION_DIR / f for f in ["SOURCE.json", "farmers.csv", "intermediaries.csv",
                                                   "coverage_by_day.csv"]] + \
    [FIT_DIR / f for f in ["alpha.json", "sigmas.json", "fit_log.json"]]
GRAPH_PKL_PATH = case_costs.GRAPH_PATH

CYCLE_LENGTH = 14
N_HIST_SETS = 1
N_CYCLES = N_HIST_SETS + 1
INSTANCE_DAYS = list(range(N_HIST_SETS * CYCLE_LENGTH, N_CYCLES * CYCLE_LENGTH))
HIST_SET_METHOD = "instance_farmers"

MILL_SET_DIR = Path("data/case_study_instances_v2_mills")  # source of the mills and the travel-cost check
DEFAULT_OUT = Path("data/scaling_instances_v2")


def file_name(job_id: int) -> str:
    return f"T{T_LEVELS[job_id // N_REPLICATES]:03d}_r{job_id % N_REPLICATES:02d}.yaml"


def seeds(job_id: int) -> dict:
    """The exp_18 job's seed streams: intermediaries, calendar, the day, and the solver."""
    ss = np.random.SeedSequence([BASE_SEED, job_id])
    intermediary_ss, calendar_ss, sampling_ss, optimizer_ss = ss.spawn(4)
    return {"intermediary_seed": int(intermediary_ss.generate_state(1, dtype=np.uint32)[0]),
            "calendar_seed": int(calendar_ss.generate_state(1, dtype=np.uint32)[0]),
            "day": int(np.random.default_rng(sampling_ss).choice(INSTANCE_DAYS)),
            "optimizer_seed": int(optimizer_ss.generate_state(1, dtype=np.uint32)[0])}


# --------------------------------------------------------------------------- generation (workers)

_GEN: InstanceGenerator | None = None


def _generator() -> InstanceGenerator:
    global _GEN
    if _GEN is None:
        _GEN = InstanceGenerator(FARMERS_CSV_PATH, FARMERS_CSV_PATH, INTERMEDIARIES_CSV_PATH,
                                 GRAPH_PKL_PATH, ALPHA_JSON_PATH, SIGMAS_JSON_PATH,
                                 support=SUPPORT, base_exclusion_m=BASE_EXCLUSION_M,
                                 coverage_csv_path=COVERAGE_CSV_PATH)
    return _GEN


def generate(job_id: int) -> dict:
    """Farmers and intermediaries of instance j (no graph, no costs)."""
    gen = _generator()
    s = seeds(job_id)
    gen.gen_intermediaries(n_intermediaries=T_LEVELS[job_id // N_REPLICATES], seed=s["intermediary_seed"])
    gen.gen_calendar(n_cycles=N_CYCLES, cycle_length=CYCLE_LENGTH, seed=s["calendar_seed"])
    day = gen.calendar_df[gen.calendar_df.day == s["day"]]
    farmers = [{"farmer_id": str(r.farmer_id), "intermediary_id": str(r.intermediary_id),
                "location": [float(r.farmer_lat), float(r.farmer_lon)], "quantity": float(r.scaled_quantity)}
               for r in day.itertuples(index=False)]
    if len({f["farmer_id"] for f in farmers}) != len(farmers):
        raise RuntimeError(f"instance {job_id}: duplicate farmer ids")
    intermediaries = [{"intermediary_id": t, "location": [float(d["ll"][0]), float(d["ll"][1])],
                       "type": str(d["type"])} for t, d in gen.intermediaries.items()]
    return {"job_id": job_id, "seeds": s, "farmers": farmers, "intermediaries": intermediaries}


# --------------------------------------------------------------------------------- travel costs

class TravelCosts:
    """One-way road travel cost (Rp) from any location to each mill: case_costs.road_travel_costs
    (nearest graph node, shortest path on the full road graph with the routing weights)."""

    def __init__(self, graph: RoadGraph, mills: list[dict]):
        self.graph = graph
        self.per_m = float(Instance.TRUCK_COST_PER_M)
        mill_nodes = graph.get_closest_points([tuple(m["location"]) for m in mills])
        self.lengths = {m["mill_id"]: nx.single_source_dijkstra_path_length(graph.undirected_graph, node,
                                                                            weight="weight")
                        for m, node in zip(mills, mill_nodes)}

    def __call__(self, locations: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        ids = list(locations)
        nodes = dict(zip(ids, self.graph.get_closest_points([tuple(locations[i]) for i in ids])))
        return {mid: {i: float(lengths[nodes[i]] * self.per_m) for i in ids} for mid, lengths in self.lengths.items()}


def check_against_case_study(travel: TravelCosts) -> None:
    """The travel costs of the 14 case-study trucks equal those stored in the multi-mill set, every mill."""
    probe = yaml.safe_load(sorted(MILL_SET_DIR.glob("*.yaml"))[0].read_text())
    stored = probe["provenance"]["travel_cost_to_mills"]
    mine = travel({t["intermediary_id"]: t["location"] for t in probe["intermediaries"]})
    assert sorted(mine) == sorted(stored), (sorted(mine), sorted(stored))
    for mid, costs in stored.items():
        for t, v in costs.items():
            if not math.isclose(v, mine[mid][t], rel_tol=1e-9, abs_tol=1e-6):
                raise SystemExit(f"travel cost {t} -> {mid}: {mine[mid][t]} here, {v} in {MILL_SET_DIR}")
    print(f"travel costs: reproduce the case-study set for all {len(stored)} mills x {len(probe['intermediaries'])} trucks")


# -------------------------------------------------------------------------------------- writing

def instance_dict(g: dict, mills: list[dict], travel: TravelCosts, alpha: float, sigmas: dict,
                  calibration: dict) -> dict:
    job_id, s = g["job_id"], g["seeds"]
    T, rep = T_LEVELS[job_id // N_REPLICATES], job_id % N_REPLICATES
    own = {t["intermediary_id"]: [] for t in g["intermediaries"]}
    for f in g["farmers"]:
        own[f["intermediary_id"]].append(f["farmer_id"])
    costs = travel({t["intermediary_id"]: t["location"] for t in g["intermediaries"]})
    return {
        "instance_id": Path(file_name(job_id)).stem,
        "farmers": g["farmers"],
        "intermediaries": [{"intermediary_id": t["intermediary_id"], "location": t["location"],
                            "capacity": 9.0, "routes": [own[t["intermediary_id"]]] if own[t["intermediary_id"]] else []}
                           for t in g["intermediaries"]],
        "mills": mills,
        "provenance": {
            "generator": "experiments/scaling/make_scaling_instances.py (stable_platform_matchings.InstanceGenerator)",
            "calibration": calibration,
            "alpha": alpha,
            "rules": {
                "intermediaries": f"{T} intermediaries: locations from the KDE of the 14 case-study bases; each "
                                  "modelled on one of the 14 trucks (intermediary_types), whose daily farmer counts, "
                                  "farmer tons, farmer-distance distribution and clustering sigma it uses",
                "farmers": f"one per generated pickup on the day; at road-graph nodes (weighted by road length), "
                           f"none within {BASE_EXCLUSION_M:g} m of any base",
                "quantity": "the modelled truck's v2 farmer tons; a truck-day above 9 t scaled down to 9; 0.1 t steps",
                "calendar": f"{N_CYCLES} cycles of {CYCLE_LENGTH} days with the v2 offsets; the day is drawn from "
                            "the last cycle",
                "inactivity": "each day, a share of the intermediaries drawn from the v2 days' idle share "
                              "(tracked trucks that collected nothing: 1 - collecting / covered after S5; "
                              "pooled 18.1%) is set inactive at random",
                "status_quo": "the intermediary's own farmers that day (unique intermediary)",
                "fixed_cost": "truck fixed cost + 2 * travel_cost_to_mills[mill] (no noise)",
            },
            "job_id": job_id,
            "t_level": T,
            "replicate": rep,
            "base_seed": BASE_SEED,
            **s,
            "instance_days": INSTANCE_DAYS,
            "hist_set_method": HIST_SET_METHOD,
            "intermediary_types": {t["intermediary_id"]: t["type"] for t in g["intermediaries"]},
            "clustering_sigma_m": {t["intermediary_id"]: float(sigmas[t["type"]]) for t in g["intermediaries"]},
            "trucks_collecting": sorted(t for t, fs in own.items() if fs),
            "travel_cost_constants": case_costs.travel_cost_constants(),
            "fixed_cost_noise": {t["intermediary_id"]: 0.0 for t in g["intermediaries"]},
            "travel_cost_to_mills": costs,
        },
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--jobs", type=int, nargs="*", help="only these instance indices (for a test; no manifest)")
    args = ap.parse_args()

    mill_manifest = json.loads((MILL_SET_DIR / "MANIFEST.json").read_text())
    mills = [{"mill_id": mid, "location": list(m["location"])} for mid, m in mill_manifest["mills"].items()]
    probe_mills = yaml.safe_load(sorted(MILL_SET_DIR.glob("*.yaml"))[0].read_text())["mills"]
    assert mills == probe_mills, "the mill set's manifest and files list different mills"
    calibration = {"data": str(CALIBRATION_DIR), "fit": str(FIT_DIR), "support": SUPPORT,
                   "base_exclusion_m": BASE_EXCLUSION_M,
                   "source": json.loads((CALIBRATION_DIR / "SOURCE.json").read_text()),
                   "sha256": {str(f): sha256(f) for f in CALIBRATION_FILES}}
    alpha = float(json.loads(ALPHA_JSON_PATH.read_text()))
    sigmas = json.loads(SIGMAS_JSON_PATH.read_text())

    t0 = time.perf_counter()
    with GRAPH_PKL_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    travel = TravelCosts(graph, mills)
    check_against_case_study(travel)
    print(f"graph and {len(mills)} mill distance tables: {time.perf_counter() - t0:.0f} s", flush=True)

    jobs = args.jobs if args.jobs else list(range(N_INSTANCES))
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for g in pool.map(generate, jobs):
            d = instance_dict(g, mills, travel, alpha, sigmas, calibration)
            path = args.out / file_name(g["job_id"])
            path.write_text(yaml.safe_dump(d, sort_keys=False))
            Instance.MILL_LOC = list(mills[0]["location"])
            inst = Instance.from_yaml(path)  # loads as the case-study runner would
            assert len(inst.farmers) == len(g["farmers"]) and len(inst.intermediaries) == len(g["intermediaries"])
            print(f"{path.name}: {len(g['farmers'])} farmers, {sum(f['quantity'] for f in g['farmers']):.1f} t, "
                  f"{len(d['provenance']['trucks_collecting'])}/{len(g['intermediaries'])} intermediaries collecting "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)

    if args.jobs:
        print("--jobs given: no MANIFEST.json written")
        return
    files = sorted(args.out.glob("*.yaml"))
    assert [f.name for f in files] == sorted(file_name(j) for j in range(N_INSTANCES)), "unexpected files in --out"
    manifest = {
        "experiment": "case_study_scaling",
        "built": date.today().isoformat(),
        "built_by": "experiments/scaling/make_scaling_instances.py",
        "calibration": calibration,
        "base_seed": BASE_SEED,
        "t_levels": T_LEVELS,
        "n_replicates": N_REPLICATES,
        "n_instances": N_INSTANCES,
        "index_to_file": "array index j = j-th file in sorted order = T_LEVELS[j // 10], replicate j % 10",
        "mills": mill_manifest["mills"],
        "mills_from": f"{MILL_SET_DIR}/MANIFEST.json",
        "files": {f.name: sha256(f) for f in files},
    }
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(files)} files; fingerprint {sha256(args.out / 'MANIFEST.json')[:16]}")


if __name__ == "__main__":
    main()
