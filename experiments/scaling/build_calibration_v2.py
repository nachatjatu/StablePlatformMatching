"""Build the instance generator's calibration data from the v2 case-study instances.

Writes data/generator_v2/:
    farmers.csv          one row per v2 farmer (pickup): the format of data/farmers.csv, plus `place`
                         (the 50 m place id). Passed as both farmers_full_csv_path and
                         farmers_14_csv_path: the daily inactivity rate is the share of the 14 trucks
                         with no farmers on a v2 day (uncovered trucks included, as in the instances).
    intermediaries.csv   the 14 trucks' locations (the format of data/intermediaries.csv).
alpha.json and sigmas.json are written by fit_alpha_sigma.py.

    python experiments/scaling/build_calibration_v2.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer

INSTANCES = Path("data/case_study_instances_v2")
OUT = Path("data/generator_v2")
INDO_CRS, LL_CRS = "EPSG:23867", "EPSG:4326"


def main() -> None:
    to_xy = Transformer.from_crs(LL_CRS, INDO_CRS, always_xy=True)
    farmers, trucks = [], {}
    files = sorted(INSTANCES.glob("*.yaml"))
    for path in files:
        day = yaml.safe_load(path.read_text())
        for t in day["intermediaries"]:
            trucks.setdefault(t["intermediary_id"], tuple(t["location"]))
        for f in day["farmers"]:
            farmers.append({"farmer_id": f["farmer_id"], "intermediary_id": f["intermediary_id"],
                            "quantity": f["quantity"], "date": day["instance_id"], "place": f["place"],
                            "farmer_lat": f["location"][0], "farmer_lon": f["location"][1]})
    ints = pd.DataFrame([{"intermediary_id": k, "intermediary_lat": v[0], "intermediary_lon": v[1]}
                         for k, v in trucks.items()]).sort_values("intermediary_id", ignore_index=True)
    ints["intermediary_x"], ints["intermediary_y"] = to_xy.transform(ints.intermediary_lon.values,
                                                                     ints.intermediary_lat.values)
    df = pd.DataFrame(farmers).merge(ints, on="intermediary_id", how="left")
    df["farmer_x"], df["farmer_y"] = to_xy.transform(df.farmer_lon.values, df.farmer_lat.values)
    df["distance"] = np.hypot(df.farmer_x - df.intermediary_x, df.farmer_y - df.intermediary_y)  # metres
    cols = ["farmer_id", "intermediary_id", "quantity", "date", "intermediary_lat", "intermediary_lon",
            "intermediary_x", "intermediary_y", "farmer_lat", "farmer_lon", "farmer_x", "farmer_y",
            "distance", "place"]
    OUT.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(OUT / "farmers.csv", index=False)
    ints.to_csv(OUT / "intermediaries.csv", index=False)
    manifest = json.loads((INSTANCES / "MANIFEST.json").read_text())
    (OUT / "SOURCE.json").write_text(json.dumps({
        "source": str(INSTANCES), "n_instances": len(files),
        "instances_manifest_sha256": hashlib.sha256((INSTANCES / "MANIFEST.json").read_bytes()).hexdigest(),
        "protocol": manifest.get("protocol"), "farmers": len(df), "intermediaries": len(ints),
        "built_by": "experiments/scaling/build_calibration_v2.py"}, indent=2) + "\n")
    print(f"{len(df):,} farmers on {df.date.nunique()} days, {len(ints)} intermediaries -> {OUT}")


if __name__ == "__main__":
    main()
