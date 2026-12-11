"""
One instance set per mill: the v2 daily instances with the mill moved to another of the 13 known mills
(InstancePipeline/config.py MILL_LOCS). Only the mill's location and the intermediaries' one-way road travel
cost to it (provenance.travel_cost_to_mill; sigma_t = truck fixed cost + 2 * travel) change. Farmers, tons,
trucks and the status quo do not depend on the mill, and the runner derives the farmers' distances to the mill
from the road graph at load time. Locations are static, so one day gives every intermediary's travel cost.

    python experiments/case_study/make_mill_sets.py [--mills NHR PN ...] [--src data/case_study_instances_v2]
        [--out-prefix data/case_study_instances_v2_mill_] [--check-day 2020-05-02]

Writes {out_prefix}{Mill}/ with the 124 files, same names (so index j gets the same seed as in the main run).
Run on the repo root with the venv active. The run command per mill is printed at the end.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, ".")

from experiments.case_study import case_costs as cc  # noqa: E402
from stable_platform_matchings.domain.instance import Instance  # noqa: E402

MILLS = {"Arvena": (-0.659688, 102.344715), "BIM": (-0.722528, 102.62739), "BSS": (-0.707525, 102.659475),
         "Inecda": (-0.49291, 102.367313), "KAT": (-0.640197, 102.492732), "MNIS": (-0.568635, 102.309714),
         "NHR": (-0.733834, 102.524376), "PKS": (-0.853909, 102.657783), "PN": (-0.374579, 102.384353),
         "SKIP": (-0.682643, 102.501522), "SRJ": (-0.793145, 102.596242), "SSR": (-0.487269, 102.480859),
         "Tasma": (-0.83322, 102.262056)}  # SKIP is the v2 mill
LOC = re.compile(r"(mills:\n- mill_id: )\S+(\n  location:\n  - )[-\d.]+(\n  - )[-\d.]+")
TRAVEL = re.compile(r"(  travel_cost_to_mill:\n)((?:    \S+: [-\d.e+]+\n)+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mills", nargs="*", default=list(MILLS))
    ap.add_argument("--src", default="data/case_study_instances_v2")
    ap.add_argument("--out-prefix", default="data/case_study_instances_v2_mill_")
    ap.add_argument("--check-day", default="2020-05-02")
    a = ap.parse_args()
    files = sorted(Path(a.src).glob("*.yaml"))
    assert len(files) == 124, f"expected 124 instances in {a.src}, found {len(files)}"
    probe = Path(a.src) / f"{a.check_day}.yaml"
    for name in a.mills:
        la, lo = MILLS[name]
        Instance.MILL_LOC = [la, lo]
        probe_text = LOC.sub(rf"\g<1>mill_{name}\g<2>{la}\g<3>{lo}", probe.read_text())
        tmp = Path(a.out_prefix + name + ".probe.yaml")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(probe_text)
        try:
            travel = cc.road_travel_costs(tmp)
        finally:
            tmp.unlink()
        block = "".join(f"    {k}: {v!r}\n" for k, v in travel.items())
        out = Path(a.out_prefix + name)
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            t = f.read_text()
            assert LOC.search(t) and TRAVEL.search(t), f"{f.name}: mill or travel_cost_to_mill block not found"
            t = LOC.sub(rf"\g<1>mill_{name}\g<2>{la}\g<3>{lo}", t, count=1)
            t = TRAVEL.sub(lambda m: m.group(1) + block, t, count=1)
            (out / f.name).write_text(t)
        print(f"{name}: wrote {len(files)} files to {out}; sigma range "
              f"{(900000 + 2 * min(travel.values())) / 1e3:,.0f}-{(900000 + 2 * max(travel.values())) / 1e3:,.0f} k IDR")
    print("\nrun (per mill):\n  sbatch --array=0-123%25 --job-name=cs_mill experiments/case_study/run_case_study.sbatch "
          "--instances data/case_study_instances_v2_mill_<Mill> --results results/case_study_v2_mill_<Mill>")


if __name__ == "__main__":
    main()
