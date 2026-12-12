"""
One instance set that carries several candidate mills; the runner picks one with --mill.

Mills are anonymous here: the instance files, MANIFEST.json, result files and this repository hold
only mill ids and coordinates. The original mill keeps its id (mill_7); each extra mill is given
as KEY:ID (e.g. ...:mill_main), or KEY alone for mill_alt1, mill_alt2, ... by position; --others adds
every remaining mill of MILL_LOCS as mill_c01, mill_c02, ... (north to south). Their coordinates are
read at build time from the local InstancePipeline config (MILL_LOCS, outside this repository), which is also where the choice
is documented (InstancePipeline/notebooks/mill_popularity.ipynb).

Copies the 124 daily instances (default data/case_study_instances_v2) to a new directory (default
data/case_study_instances_v2_mills) and, in every file:
  * appends the extra mills to `mills:` (the original mill stays first and unchanged), and
  * appends to `provenance:`
        travel_cost_to_mills:  {mill_id: {intermediary: one-way road travel cost (Rp) to that mill}}
    `travel_cost_to_mill` (the original mill's costs) is kept, so code that ignores the new key still
    reads the v2 numbers.
Every other byte of each file is unchanged, so farmers, tons, trucks, the status quo and the noise are
those of the source set, and index j keeps its seed. A new MANIFEST.json (source manifest + mill ids
and locations + fresh checksums) is written; the runner checks it.

Snapping: every mill must lie within --max-snap-m (default 500 m) of a road-graph node, since its
travel costs and the farmers' distances are measured from that node. A mill named in --mills that is
farther stops the build; one from --others is left out (and reported).

Travel costs: case_costs.road_travel_costs (shortest path on the full road graph, routing edge weights
and unit cost) from one probe day; intermediary locations are static, so one day gives every truck. The
original mill's costs recomputed this way must equal the stored travel_cost_to_mill (checked, all files).

    python experiments/case_study/make_mill_sets.py --mills KEY[:ID] [KEY[:ID] ...] [--others] \
        [--pipeline-config ../InstancePipeline/config.py] [--src data/case_study_instances_v2] \
        [--out data/case_study_instances_v2_mills]

KEY = a key of the pipeline's MILL_LOCS (the command line is the only place it appears); the
current set was built with `--mills <main>:mill_main <alt>:mill_alt --others`. Run from the
repo root with the venv active. Then, per extra mill:
    sbatch --array=0-123%25 --job-name=cs_main experiments/case_study/run_case_study.sbatch \
        --instances data/case_study_instances_v2_mills --mill mill_main --results results/case_study_v2_mill_main
"""
import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, "src")
sys.path.insert(0, ".")

from experiments.case_study import case_costs as cc  # noqa: E402
from stable_platform_matchings.domain.instance import Instance  # noqa: E402


def pipeline_mill_locs(config_path: Path) -> dict[str, tuple[float, float]]:
    spec = importlib.util.spec_from_file_location("pipeline_config", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {k: (float(v[0]), float(v[1])) for k, v in module.MILL_LOCS.items()}


def snap_distances(locations: list[list[float]]) -> list[float]:
    """Metres from each (lat, lon) to its nearest road-graph node (the node Instance snaps it to)."""
    import pickle
    import geopandas as gpd
    import osmnx as ox
    from shapely.geometry import Point
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    with cc.GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file)).graph
    gdf = gpd.GeoDataFrame(geometry=[Point(lo, la) for la, lo in locations], crs=RoadGraph.LOCAL_CRS)
    proj = ox.projection.project_gdf(gdf, to_crs=graph.graph["crs"])
    _, dist = ox.nearest_nodes(graph, proj.geometry.x, proj.geometry.y, return_dist=True)
    return [float(d) for d in dist]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mills", nargs="+", required=True, help="extra mills as KEY[:ID], KEY a MILL_LOCS key; ID defaults to mill_alt<position>")
    ap.add_argument("--others", action="store_true",
                    help="also add every remaining MILL_LOCS mill as mill_c01, mill_c02, ... (north to south)")
    ap.add_argument("--max-snap-m", type=float, default=500.0)
    ap.add_argument("--pipeline-config", type=Path, default=Path("../InstancePipeline/config.py"))
    ap.add_argument("--src", type=Path, default=Path("data/case_study_instances_v2"))
    ap.add_argument("--out", type=Path, default=Path("data/case_study_instances_v2_mills"))
    a = ap.parse_args()
    locs = pipeline_mill_locs(a.pipeline_config)
    extra = [(m.split(":", 1) + [f"mill_alt{i}"])[:2] for i, m in enumerate(a.mills, 1)]  # [key, id]
    unknown = [k for k, _ in extra if k not in locs]
    if unknown:
        raise SystemExit(f"{len(unknown)} key(s) not in MILL_LOCS of {a.pipeline_config}")

    manifest = json.loads((a.src / "MANIFEST.json").read_text())
    files = sorted(a.src.glob("*.yaml"))
    assert [f.name for f in files] == sorted(manifest["files"]), "source files differ from its MANIFEST.json"
    for f in files:
        assert hashlib.sha256(f.read_bytes()).hexdigest() == manifest["files"][f.name], f"{f} fails its checksum"

    probe = yaml.safe_load(files[0].read_text())
    assert len(probe["mills"]) == 1, "the source set must have one mill"
    original = probe["mills"][0]
    named = [original] + [{"mill_id": mid, "location": list(locs[k])} for k, mid in extra]
    taken = {tuple(m["location"]) for m in named}
    others = sorted((list(v) for v in locs.values() if tuple(v) not in taken), key=lambda v: -v[0]) if a.others else []
    snap_named = snap_distances([m["location"] for m in named])
    snap_others = snap_distances(others) if others else []
    far = [m["mill_id"] for m, d in zip(named, snap_named) if d > a.max_snap_m]
    if far:
        raise SystemExit(f"mills {far} are more than {a.max_snap_m:g} m from the road graph")
    dropped = [d for d in snap_others if d > a.max_snap_m]
    if dropped:
        print(f"--others: left out {len(dropped)} mill(s) more than {a.max_snap_m:g} m from the road graph "
              f"({', '.join(f'{d:,.0f} m' for d in dropped)})")
    kept = [(v, d) for v, d in zip(others, snap_others) if d <= a.max_snap_m]
    mills = named + [{"mill_id": f"mill_c{i:02d}", "location": v} for i, (v, _) in enumerate(kept, 1)]
    snap = dict(zip([m["mill_id"] for m in mills], snap_named + [d for _, d in kept]))
    ids = [m["mill_id"] for m in mills]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"mill_\w+", i) for i in ids):
        raise SystemExit(f"mill ids must be distinct and look like mill_<word>: {ids}")
    if any(m["location"] == original["location"] for m in mills[1:]):
        raise SystemExit("an extra mill has the original mill's location")

    # Travel costs per mill from one probe day: a temporary copy listing every mill, and
    # Instance.MILL_LOC set to the mill being measured (Instance.from_yaml picks the mill by location).
    trucks = sorted(t["intermediary_id"] for t in probe["intermediaries"])
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "_probe.yaml"
    probe["mills"] = mills
    tmp.write_text(yaml.safe_dump(probe, sort_keys=False))
    travel = {}
    default_loc = list(Instance.MILL_LOC)
    try:
        for m in mills:
            Instance.MILL_LOC = list(m["location"])
            travel[m["mill_id"]] = cc.road_travel_costs(tmp)
            assert sorted(travel[m["mill_id"]]) == trucks
            vals = travel[m["mill_id"]].values()
            print(f"{m['mill_id']:>10} (snap {snap[m['mill_id']]:>4,.0f} m): one-way travel {min(vals):>9,.0f} - {max(vals):>9,.0f} Rp, sigma "
                  f"{(Instance.TRUCK_FIXED_COST + 2 * min(vals)) / 1e3:,.0f} - "
                  f"{(Instance.TRUCK_FIXED_COST + 2 * max(vals)) / 1e3:,.0f} k Rp")
    finally:
        tmp.unlink()
        Instance.MILL_LOC = default_loc

    mill_lines = "".join(f"- mill_id: {m['mill_id']}\n  location:\n  - {m['location'][0]!r}\n  - {m['location'][1]!r}\n"
                         for m in mills[1:])
    prov_lines = "  travel_cost_to_mills:\n" + "".join(
        f"    {mid}:\n" + "".join(f"      {t}: {v!r}\n" for t, v in costs.items()) for mid, costs in travel.items())

    checksums = {}
    for f in files:
        text = f.read_text()
        old = yaml.safe_load(text)
        # the source layout this edit relies on: the one original mill, then provenance as the last block
        assert old["mills"] == [original], f.name
        assert list(old)[-1] == "provenance" and text.endswith("\n") and text.count("\nprovenance:\n") == 1, f.name
        stored = old["provenance"]["travel_cost_to_mill"]
        assert sorted(stored) == trucks, f"{f.name}: other intermediaries than the probe day"
        for t, v in stored.items():  # recomputed original-mill costs = stored ones
            assert math.isclose(v, travel[original["mill_id"]][t], rel_tol=1e-9), f"{f.name} {t}"
        new_text = text.replace("\nprovenance:\n", "\n" + mill_lines + "provenance:\n", 1) + prov_lines
        new = yaml.safe_load(new_text)
        # nothing else changed
        assert new["mills"] == mills
        assert {k: v for k, v in new["provenance"].items() if k != "travel_cost_to_mills"} == old["provenance"]
        assert {k: v for k, v in new.items() if k not in ("mills", "provenance")} == \
            {k: v for k, v in old.items() if k not in ("mills", "provenance")}
        (a.out / f.name).write_text(new_text)
        checksums[f.name] = hashlib.sha256(new_text.encode()).hexdigest()

    out_manifest = {k: v for k, v in manifest.items() if k != "files"}
    out_manifest.update({
        "source": f"{a.src} (MANIFEST sha256 {hashlib.sha256((a.src / 'MANIFEST.json').read_bytes()).hexdigest()[:16]})"
                  " + experiments/case_study/make_mill_sets.py",
        "mills": {m["mill_id"]: {"location": m["location"], "snap_m": round(snap[m["mill_id"]], 1)} for m in mills},
        "mill_selection": f"run_case_study.py --mill MILL_ID (default: the first mill, {original['mill_id']} = the v2 runs)",
        "files": checksums,
    })
    (a.out / "MANIFEST.json").write_text(json.dumps(out_manifest, indent=1) + "\n")
    fp = hashlib.sha256((a.out / "MANIFEST.json").read_bytes()).hexdigest()[:16]
    print(f"\nwrote {len(files)} files + MANIFEST.json to {a.out} (fingerprint {fp})")
    print("run per extra mill:")
    for m in mills[1:]:
        tag = m["mill_id"].removeprefix("mill_")
        print(f"  sbatch --array=0-123%25 --job-name=cs_{tag} experiments/case_study/run_case_study.sbatch "
              f"--instances {a.out} --mill {m['mill_id']} --results results/case_study_v2_mill_{tag}")


if __name__ == "__main__":
    main()
