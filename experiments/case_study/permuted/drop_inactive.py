"""
Case-study variant without the intermediaries that collected nothing in the observation window.

Two of the 14 intermediaries in the observed files (keen_visvesvaraya, exciting_fermi) have no
farmer on any of the 14 observed days (2020-08-27 .. 2020-09-09); they start operating in late
December 2020 and are listed in every file only because the instance builder lists every
intermediary on every day. This script copies the 714 case-study instances with those
intermediaries removed and nothing else changed: the same farmers, quantities, permutations and
fixed-cost noise as data/case_study_instances, so the two runs differ only in the intermediaries
available. (Deriving from the existing files, rather than regenerating, keeps every random draw:
the generator assigns permutation streams and fixed-cost draws by intermediary order, which
dropping two intermediaries would shift.)

What still changes downstream, by construction: the routing tree of each instance is built over
all entities, intermediary bases included, so removing two bases can change the tree slightly;
and the scenario rules use the mean over intermediaries (n_bar for eps_t, sigma_bar for
kappa_cost), now over 12.

Run from the repo root:  python experiments/case_study/permuted/drop_inactive.py [--force]
Output:                  data/case_study_instances_12/c{cc}_d{dd}.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

SRC = Path("data/case_study_instances")
BASE_DIR = Path("data/anon_14_day_instances")
OUT = Path("data/case_study_instances_12")
EXPECTED = {"keen_visvesvaraya", "exciting_fermi"}
PER_INTERMEDIARY = ["source_day", "permutation_start_day", "source_date", "fixed_cost_noise",
                    "travel_cost_to_mill"]


def load(path: Path) -> dict:
    with path.open() as file:
        return yaml.load(file, Loader=yaml.CSafeLoader)


def inactive_in_window() -> set[str]:
    days = [load(p) for p in sorted(BASE_DIR.glob("2020-*.yaml"))]
    if len(days) != 14:
        raise SystemExit(f"expected 14 observed days in {BASE_DIR}, found {len(days)}")
    listed = {t["intermediary_id"] for t in days[0]["intermediaries"]}
    active = {f["intermediary_id"] for d in days for f in d["farmers"]}
    return listed - active


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args()

    drop = inactive_in_window()
    if drop != EXPECTED:
        raise SystemExit(f"inactive intermediaries are {sorted(drop)}, expected {sorted(EXPECTED)}")
    paths = sorted(SRC.glob("c*_d*.yaml"))
    if len(paths) != 714:
        raise SystemExit(f"expected 714 instances in {SRC}, found {len(paths)}")
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.glob("c*_d*.yaml")) and not args.force:
        raise SystemExit(f"{OUT} already has instances; rerun with --force to overwrite")

    for path in paths:
        inst = load(path)
        if any(f["intermediary_id"] in drop for f in inst["farmers"]):
            raise SystemExit(f"{path.stem}: a dropped intermediary has farmers")
        before = [t["intermediary_id"] for t in inst["intermediaries"]]
        inst["intermediaries"] = [t for t in inst["intermediaries"] if t["intermediary_id"] not in drop]
        if len(before) - len(inst["intermediaries"]) != len(drop):
            raise SystemExit(f"{path.stem}: expected to drop {sorted(drop)}, file lists {before}")
        prov = inst["provenance"]
        for key in PER_INTERMEDIARY:
            if isinstance(prov.get(key), dict):
                prov[key] = {t: v for t, v in prov[key].items() if t not in drop}
        prov["variant"] = {"name": "12_intermediaries", "derived_from": str(SRC),
                           "dropped_intermediaries": sorted(drop),
                           "reason": "no farmer on any of the 14 observed days"}
        with (OUT / path.name).open("w") as file:
            yaml.safe_dump(inst, file, sort_keys=False)

    # check: everything but the dropped intermediaries is identical to the source
    for path in paths:
        a, b = load(path), load(OUT / path.name)
        assert a["farmers"] == b["farmers"] and a["mills"] == b["mills"], path.stem
        assert [t for t in a["intermediaries"] if t["intermediary_id"] not in drop] == b["intermediaries"], path.stem
        for key in PER_INTERMEDIARY:
            if isinstance(a["provenance"].get(key), dict):
                assert {t: v for t, v in a["provenance"][key].items() if t not in drop} == b["provenance"][key], (path.stem, key)
        same = {k for k in a["provenance"] if k not in PER_INTERMEDIARY}
        assert all(a["provenance"][k] == b["provenance"][k] for k in same), path.stem
    print(f"wrote {len(paths)} instances to {OUT} without {sorted(drop)}; all other fields identical to {SRC}")


if __name__ == "__main__":
    main()
