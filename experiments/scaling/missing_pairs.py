"""List the (instance, method) pairs a scaling run still lacks, one "JOB_ID METHOD" per line, for
case_study_scaling_method.sbatch.

A pair is missing if neither ROUTES_FROM/job_<id>/job_<id>.json.gz (the four-method job) nor
METHODS_DIR/job_<id>/job_<id>_<method>.json.gz (a one-method job) has a run of the method. Every
listed instance must have a saved VRP solution in ROUTES_FROM (its first method saves it); instances
without one are reported on stderr and not listed. With --overrun SECONDS, a saved run whose wall
time exceeds its time limit by more than SECONDS counts as missing too (it is re-run under the
enforced limit; the old run stays in its file).

    python experiments/scaling/missing_pairs.py results/case_study_scaling_v5 \\
        results/case_study_scaling_v5_methods > pairs.txt
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from case_study_scaling import METHODS, N_INSTANCES  # noqa: E402


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("routes_from", type=Path)
    parser.add_argument("methods_dir", type=Path)
    parser.add_argument("--overrun", type=float, default=None,
                        help="also list runs that overran their time limit by more than this many seconds")
    args = parser.parse_args()

    n_listed = 0
    for job in range(N_INSTANCES):
        source = load(args.routes_from / f"job_{job}" / f"job_{job}.json.gz")
        if source is None or not any(r.get("routes") for r in source["timing"]["vrp_solves"]):
            print(f"job {job}: no saved VRP solution in {args.routes_from}; not listed", file=sys.stderr)
            continue
        limit = source["experiment_metadata"]["constants"]["method_time_limit_seconds"]
        done = {}
        for run in source["runs"]:
            done[run["method"]] = run["wall_time"]
        for method in METHODS:
            one = load(args.methods_dir / f"job_{job}" / f"job_{job}_{method}.json.gz")
            if one is not None and one["runs"]:
                done[method] = 0.0  # a one-method job ran under the enforced limit
        for method in METHODS:
            overran = (args.overrun is not None and method in done
                       and done[method] > limit + args.overrun)
            if method not in done or overran:
                print(job, method)
                n_listed += 1
    print(f"{n_listed} pairs listed", file=sys.stderr)


if __name__ == "__main__":
    main()
