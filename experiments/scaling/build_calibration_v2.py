"""Build the instance generator's calibration data from the v2 case-study instances.

Writes data/generator_v2/:
    farmers.csv          one row per v2 farmer (pickup): the format of data/farmers.csv, plus `place`
                         (the 50 m place id). Passed as both farmers_full_csv_path and
                         farmers_14_csv_path: the daily inactivity rate is the share of the 14 trucks
                         with no farmers on a v2 day (uncovered trucks included, as in the instances).
    intermediaries.csv   the 14 trucks' locations (the format of data/intermediaries.csv).
    coverage_by_day.csv  one row per v2 day: trucks_covered (trucks with complete GPS coverage that day,
                         after the study area S5), trucks_collecting (trucks with at least one farmer;
                         every one of them is covered) and idle_share = 1 - collecting / covered. The
                         generator draws its daily inactivity rate from idle_share: an intermediary is
                         inactive when it is tracked and collects nothing, not when it has no GPS.
                         Pooled over the 124 days: 1 - 978 / 1,194 = 18.1% (mean of daily shares 18.0%);
                         the share of the 14 trucks with no farmers, which counts no-GPS days as idle,
                         is 43.7%. Only counts leave the pipeline outputs (truck names stay local).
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

from stable_platform_matchings.generation.instance_generator import COVERAGE_COLUMNS

INSTANCES = Path("data/case_study_instances_v2")
OUT = Path("data/generator_v2")
PIPELINE = Path("../InstancePipeline/output/v2")  # local pipeline outputs: coverage.csv, report.json
INDO_CRS, LL_CRS = "EPSG:23867", "EPSG:4326"


def coverage_by_day(farmers: pd.DataFrame) -> pd.DataFrame:
    """Covered and collecting trucks per v2 day (counts only)."""
    cov = pd.read_csv(PIPELINE / "coverage.csv")
    report = json.loads((PIPELINE / "report.json").read_text())
    left_out = {tuple(s.rsplit(" ", 1)) for s in report["study_area"]["truck_days_left_out_list"]}  # S5
    keep = cov.covered & ~pd.Series([(t, d) in left_out for t, d in zip(cov.truck, cov.date)], index=cov.index)
    covered = cov[keep].groupby("date").size()
    collecting = farmers.groupby("date").intermediary_id.nunique()
    out = pd.DataFrame({"trucks_covered": covered.reindex(collecting.index),
                        "trucks_collecting": collecting}).rename_axis("date").reset_index()
    # the instances' eligibility (>= 8 covered trucks after S5) and the collecting trucks' coverage
    expected = report["days"]["eligible_after_study_area"] if "days" in report else None
    assert out.trucks_covered.notna().all() and (out.trucks_covered >= 8).all(), "coverage does not match the days"
    assert (out.trucks_collecting <= out.trucks_covered).all(), "a collecting truck is not covered"
    if expected:
        for m, n in expected.items():
            assert (out.trucks_covered >= int(m)).sum() == n, f"eligible days at m = {m}"
    out["idle_share"] = 1.0 - out.trucks_collecting / out.trucks_covered
    return out[COVERAGE_COLUMNS]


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
    cov = coverage_by_day(df)
    cov.to_csv(OUT / "coverage_by_day.csv", index=False)
    manifest = json.loads((INSTANCES / "MANIFEST.json").read_text())
    (OUT / "SOURCE.json").write_text(json.dumps({
        "source": str(INSTANCES), "n_instances": len(files),
        "instances_manifest_sha256": hashlib.sha256((INSTANCES / "MANIFEST.json").read_bytes()).hexdigest(),
        "protocol": manifest.get("protocol"), "farmers": len(df), "intermediaries": len(ints),
        "coverage": {"source": str(PIPELINE / "coverage.csv"), "rule": "covered and not left out by S5",
                     "truck_days_covered": int(cov.trucks_covered.sum()),
                     "truck_days_collecting": int(cov.trucks_collecting.sum()),
                     "idle_share_pooled": round(1 - cov.trucks_collecting.sum() / cov.trucks_covered.sum(), 4),
                     "idle_share_mean_of_days": round(float(cov.idle_share.mean()), 4),
                     "no_farmers_share_of_14": round(float((1 - cov.trucks_collecting / len(ints)).mean()), 4)},
        "built_by": "experiments/scaling/build_calibration_v2.py"}, indent=2) + "\n")
    print(f"idle share among covered trucks: {1 - cov.trucks_collecting.sum() / cov.trucks_covered.sum():.4f}")
    print(f"{len(df):,} farmers on {df.date.nunique()} days, {len(ints)} intermediaries -> {OUT}")


if __name__ == "__main__":
    main()
