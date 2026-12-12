"""Covered trucks per v2 case-study day, under their anonymized ids.

A truck is covered on a day when it has complete GPS coverage that day and the study-area step (S5)
did not leave its day out: the trucks the build counts for eligibility (report.json
days.eligible_after_study_area). Every truck with farmers in an instance is covered; a covered truck
without farmers was tracked and idle.

Reads the local pipeline outputs (InstancePipeline/output/v2: coverage.csv, report.json) and maps
real names to ids with the pipeline's verified mapping (pipeline/anon_mapping.py). Only anonymized
ids are written or printed.

Writes data/case_study_v2_coverage.json: {"days": {date: [covered ids]}, ...provenance}. Used by
run_case_study.py --restrict.

    python experiments/case_study/build_coverage.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = REPO.parent / "InstancePipeline"
PIPELINE = PIPELINE_ROOT / "output" / "v2"
INSTANCES = REPO / "data" / "case_study_instances_v2_mills"
OUT = REPO / "data" / "case_study_v2_coverage.json"


def main() -> None:
    sys.path.insert(0, str(PIPELINE_ROOT))
    sys.path.insert(0, str(PIPELINE_ROOT / "pipeline"))
    from anon_mapping import load_mapping  # noqa: E402  (pipeline module; verifies itself)

    real_to_anon = load_mapping()
    cov = pd.read_csv(PIPELINE / "coverage.csv")
    report = json.loads((PIPELINE / "report.json").read_text())
    left_out = {tuple(s.rsplit(" ", 1)) for s in report["study_area"]["truck_days_left_out_list"]}
    keep = cov.covered & pd.Series([(t, d) not in left_out for t, d in zip(cov.truck, cov.date)], index=cov.index)
    covered = {d: sorted(real_to_anon[t] for t in g.truck) for d, g in cov[keep].groupby("date")}

    days = {}
    for path in sorted(INSTANCES.glob("*.yaml")):
        inst = yaml.safe_load(path.read_text())
        date = inst["instance_id"]
        ids = {t["intermediary_id"] for t in inst["intermediaries"]}
        collecting = {f["intermediary_id"] for f in inst["farmers"]}
        c = covered[date]
        assert set(c) <= ids, f"{date}: covered id not in the instance"
        assert collecting <= set(c), f"{date}: a truck with farmers is not covered"
        days[date] = c
    assert len(days) == 124
    for m, n in report["days"]["eligible_after_study_area"].items():
        assert sum(len(c) >= int(m) for c in days.values()) == n, f"eligible days at m = {m}"

    n_cov = sum(len(c) for c in days.values())
    OUT.write_text(json.dumps({
        "rule": "complete GPS coverage that day and not left out by the study area (S5)",
        "source": "InstancePipeline/output/v2 coverage.csv, report.json; ids by pipeline/anon_mapping.py",
        "instances": str(INSTANCES.relative_to(REPO)),
        "instances_manifest_sha256": hashlib.sha256((INSTANCES / "MANIFEST.json").read_bytes()).hexdigest(),
        "n_days": len(days), "truck_days_covered": n_cov,
        "days": days,
    }, indent=1) + "\n")
    print(f"{len(days)} days, {n_cov} covered truck-days (mean {n_cov / len(days):.2f}) -> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
