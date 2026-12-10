"""
Extract every classified pickup stop from AllDatesInstances/gps_data.p into an anonymized table.

gps_data.p ("farmer_data") holds the pickups the existing stop classifier found, already grouped
into farmers one truck at a time (the grouping was done upstream, in a notebook not in this
repository). Each stop is written with its truck and its current (per-truck) farmer:

    data/daily_instances/pickups.csv.gz
        pickup        row id (source order)
        truck         anonymized intermediary id (as in data/anon_all_instances)
        old_farmer    current farmer id, "<truck>_<number>" (the anonymized ids of the builder)
        seq           position of the stop in that farmer's source list (the builder's node ids
                      "<old_farmer>_<i>" count positions after its load filter)
        time          stop start time, local, as recorded
        lat, lon      stop position (degrees)
        duration_s    dwell time (seconds); the builder's load proxy is duration / (18.6 min)
    data/daily_instances/static.json
        trucks: id, number (1..14, in id order: used wherever a chart must not show ids), location
        (the base used in data/anon_all_instances); mill: the instance mill (Instance.MILL_LOC)

Check: the old rules (old_pipeline below, a transcription of build_all_instances.py) applied to
the extracted table reproduce the farmer ids and quantities of all 236 files of
data/anon_all_instances exactly.

Run from the repository root:  python3 experiments/archive/daily_instances/extract_pickups.py
"""

from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gps_routes"))
import common as C  # noqa: E402
from build_anon_routes import load_mapping  # noqa: E402

from stable_platform_matchings.domain.instance import Instance  # noqa: E402

YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def old_pipeline(pickups: pd.DataFrame) -> dict[pd.Timestamp, dict[str, float]]:
    """The existing builder's farmers and quantities, by date: {date: {node id: tons}}.

    Per current farmer: dropped unless regular (C.regular on all its stops); then stops below
    C.MIN_LOAD are dropped and the rest capped at C.MAX_LOAD; the farmer's quantity is the mean
    of its kept durations; each truck's daily total is scaled into [2, 8.99] t; quantities are
    floored to 0.01 then 0.1 t. Node id "<farmer>_<i>", i = position among the kept stops."""
    out: dict[pd.Timestamp, dict[str, float]] = collections.defaultdict(dict)
    kept = []
    for _farmer, g in pickups.sort_values(["old_farmer", "seq"]).groupby("old_farmer", sort=False):
        if not C.regular(g.time):
            continue
        g = g[C.load_ok(g.duration_s)].copy()
        if g.empty:
            continue
        g["i"] = np.arange(len(g))
        g["mean_dur"] = np.minimum(g.duration_s, C.MAX_LOAD * C.LOADING_TIME).mean()
        kept.append(g)
    kept = pd.concat(kept)
    for (date, _truck), g in kept.groupby(["date", "truck"]):
        total = (g.mean_dur / C.LOADING_TIME).sum()
        sf = (C.MAX_TOTAL - 0.01) / total if total > C.MAX_TOTAL else (
            C.MIN_TOTAL / total if total < C.MIN_TOTAL else 1.0)
        for row in g.itertuples():
            q = np.floor(np.floor(row.mean_dur * sf / C.LOADING_TIME * 100) / 100 * 10) / 10
            out[date][f"{row.old_farmer}_{row.i}"] = float(q)
    return out


def main() -> None:
    real_to_anon = load_mapping()
    data = pickle.load(open(C.GPS_DATA, "rb"))
    rows = []
    for real, farmers in data["farmer_data"].items():
        truck = real_to_anon[real]
        for f_id, f in farmers.items():
            assert f_id.startswith(real + "_")
            old = f_id.replace(real, truck, 1)
            assert len(f["stops"]) == len(f["times"]) == len(f["durations"])
            for seq, ((lat, lon), t, dur) in enumerate(zip(f["stops"], f["times"], f["durations"],
                                                           strict=True)):
                rows.append((truck, old, seq, pd.Timestamp(t), float(lat), float(lon), float(dur)))
    del data
    df = pd.DataFrame(rows, columns=["truck", "old_farmer", "seq", "time", "lat", "lon", "duration_s"])
    df.insert(0, "pickup", np.arange(len(df)))
    C.DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PICKUPS, index=False, float_format="%.9g")

    # static: truck bases and the mill, from the anonymized instances
    first = yaml.load(sorted(C.ANON_ALL.glob("*.yaml"))[0].read_text(), Loader=YAML_LOADER)
    trucks = sorted(first["intermediaries"], key=lambda t: t["intermediary_id"])
    assert {t["intermediary_id"] for t in trucks} == set(df.truck)
    mill = next(m for m in first["mills"] if m["location"] == Instance.MILL_LOC)
    static = {
        "trucks": [{"id": t["intermediary_id"], "number": k + 1, "location": t["location"]}
                   for k, t in enumerate(trucks)],
        "mill": {"mill_id": mill["mill_id"], "location": mill["location"]},
    }
    C.STATIC.write_text(json.dumps(static, indent=1))

    # check: the old rules reproduce data/anon_all_instances
    df = C.load_pickups()
    old = old_pipeline(df)
    n_files = n_farmers = 0
    for path in sorted(C.ANON_ALL.glob("*.yaml")):
        inst = yaml.load(path.read_text(), Loader=YAML_LOADER)
        want = {f["farmer_id"]: float(f["quantity"]) for f in inst["farmers"]}
        got = old.get(pd.Timestamp(path.stem), {})
        assert got == want, f"{path.name}: old rules do not reproduce the instance"
        n_files += 1
        n_farmers += len(want)
    assert n_files == len(old) == 236, (n_files, len(old))
    print(f"{len(df)} pickups, {df.truck.nunique()} trucks, {df.old_farmer.nunique()} current farmers "
          f"({df.time.min().date()} .. {df.time.max().date()})")
    print(f"check passed: the old rules reproduce all {n_files} anonymized daily instances "
          f"({n_farmers} farmer entries)")
    print(f"wrote {C.PICKUPS.relative_to(C.REPO)} and {C.STATIC.relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
