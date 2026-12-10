"""
Case-study variant with every intermediary's collection capped at one truckload.

After quantity noise, an intermediary's collection n_t (the total of its farmers' quantities) can
exceed one truck (K = 9 t), which never happens in the observed data: the data builder
(AllDatesInstances/build_all_instances.py) rescales every observed intermediary-day whose load
exceeds the truck's capacity to (capacity - 0.01) t. This script applies the same rule to the
noised collections:

    if n_t > K:   q_f <- max(0.1, floor(10 * q_f * s) / 10),   s = (K - 0.01) / n_t

for every farmer f of t: scaled, then rounded down to 0.1 t (the builder floors to 0.01 t and then to
0.1 t, which is the same thing), with a minimum of 0.1 t, as in the noise rule. Everything else is copied unchanged: the
same farmers, permutations, noise draws and fixed costs, and collections at or below K keep their
quantities exactly, so instances without such a collection are byte-identical to the source.
Each capped file records the rule, the load and scale factor of each capped collection, and the
quantities before capping (provenance.collection_cap).

Modes, run from the repo root:
    python experiments/case_study/permuted/cap_collections.py SRC OUT [--force]
        write the capped copies of SRC's 714 instances to OUT, and OUT/capped_instances.txt
        (array index and name of every instance that changed)
    python experiments/case_study/permuted/cap_collections.py --copy-results SRC_INSTANCES OUT_INSTANCES SRC_RESULTS OUT_RESULTS
        copy SRC_RESULTS/{name}.json.gz to OUT_RESULTS for every instance whose file is identical in
        SRC_INSTANCES and OUT_INSTANCES (those results are valid for the capped set as they are)

e.g.  python experiments/case_study/permuted/cap_collections.py data/case_study_instances data/case_study_instances_cap
      python experiments/case_study/permuted/cap_collections.py data/case_study_instances_12 data/case_study_instances_12_cap
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
from pathlib import Path

import yaml

N_INSTANCES = 714
MIN_QUANTITY = 0.1
RULE = ("if n_t > K: q_f <- max(0.1, floor(10 * q_f * s) / 10), s = (K - 0.01) / n_t "
        "(the observed data builder's rescaling, AllDatesInstances/build_all_instances.py)")


def load(path: Path) -> dict:
    with path.open() as file:
        return yaml.load(file, Loader=yaml.CSafeLoader)


def floor_to(x: float, step: int) -> float:
    """floor(x * step) / step, robust to float error just below a grid point."""
    return math.floor(x * step + 1e-9) / step


def cap_instance(inst: dict) -> dict | None:
    """The capped instance, or None if no collection exceeds its intermediary's capacity."""
    capacity = {t["intermediary_id"]: float(t["capacity"]) for t in inst["intermediaries"]}
    load_t = {t: 0.0 for t in capacity}
    for f in inst["farmers"]:
        load_t[f["intermediary_id"]] += f["quantity"]
    over = {t: n for t, n in load_t.items() if n > capacity[t] + 1e-9}
    if not over:
        return None
    before, capped = {}, {}
    for t, n in over.items():
        s = (capacity[t] - 0.01) / n
        for f in inst["farmers"]:
            if f["intermediary_id"] == t:
                before[f["farmer_id"]] = f["quantity"]
                f["quantity"] = max(MIN_QUANTITY, floor_to(f["quantity"] * s, 10))
        after = sum(f["quantity"] for f in inst["farmers"] if f["intermediary_id"] == t)
        if after > capacity[t] + 1e-9:
            raise ValueError(f"{inst['instance_id']}: {t} still carries {after:.2f} t after capping")
        capped[t] = {"load_before": round(n, 10), "scale_factor": s, "load_after": round(after, 10)}
    inst["provenance"]["collection_cap"] = {"rule": RULE, "capped": capped, "quantity_before_cap": before}
    return inst


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(src: Path, out: Path, force: bool) -> None:
    paths = sorted(src.glob("c*_d*.yaml"))
    if len(paths) != N_INSTANCES:
        raise SystemExit(f"expected {N_INSTANCES} instances in {src}, found {len(paths)}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("c*_d*.yaml")) and not force:
        raise SystemExit(f"{out} already has instances; rerun with --force to overwrite")
    changed = []
    for index, path in enumerate(paths):
        inst = load(path)
        capped = cap_instance(inst)
        if capped is None:
            shutil.copyfile(path, out / path.name)  # byte-identical
        else:
            with (out / path.name).open("w") as file:
                yaml.safe_dump(capped, file, sort_keys=False)
            changed.append((index, path.stem, capped["provenance"]["collection_cap"]["capped"]))
    (out / "capped_instances.txt").write_text(
        "# array index, instance, capped intermediaries (load before -> after, tons)\n"
        + "".join(f"{i} {name} " + "; ".join(f"{t} {c['load_before']:.1f}->{c['load_after']:.1f}"
                                             for t, c in caps.items()) + "\n" for i, name, caps in changed))

    # check: unchanged files identical; in changed files only the capped collections' quantities
    # (and the provenance block) differ, every quantity on the 0.1 t grid, every load <= capacity
    for path in paths:
        a, b = load(path), load(out / path.name)
        caps = (b["provenance"].get("collection_cap") or {}).get("capped", {})
        if not caps:
            assert sha(path) == sha(out / path.name), path.stem
            continue
        assert [t for t in a["intermediaries"]] == b["intermediaries"] and a["mills"] == b["mills"], path.stem
        assert {k: v for k, v in a["provenance"].items()} == {k: v for k, v in b["provenance"].items()
                                                              if k != "collection_cap"}, path.stem
        for fa, fb in zip(a["farmers"], b["farmers"], strict=True):
            assert {k: v for k, v in fa.items() if k != "quantity"} == {k: v for k, v in fb.items() if k != "quantity"}
            if fa["intermediary_id"] in caps:
                assert fb["quantity"] <= fa["quantity"] + 1e-9, (path.stem, fa["farmer_id"])
            else:
                assert fa["quantity"] == fb["quantity"], (path.stem, fa["farmer_id"])
            assert abs(fb["quantity"] * 10 - round(fb["quantity"] * 10)) < 1e-6 and fb["quantity"] >= MIN_QUANTITY
        cap_t = {t["intermediary_id"]: t["capacity"] for t in b["intermediaries"]}
        for t in cap_t:
            assert sum(f["quantity"] for f in b["farmers"] if f["intermediary_id"] == t) <= cap_t[t] + 1e-9
    digest = hashlib.sha256("".join(sha(out / p.name) for p in paths).encode()).hexdigest()[:16]
    n_coll = sum(len(c) for _, _, c in changed)
    print(f"wrote {len(paths)} instances to {out}: {len(changed)} changed ({n_coll} collections capped), "
          f"{len(paths) - len(changed)} identical to {src}; checks passed; digest {digest}")


def copy_results(src_inst: Path, out_inst: Path, src_res: Path, out_res: Path) -> None:
    paths = sorted(src_inst.glob("c*_d*.yaml"))
    if len(paths) != N_INSTANCES or len(list(out_inst.glob("c*_d*.yaml"))) != N_INSTANCES:
        raise SystemExit("both instance directories must hold 714 instances")
    out_res.mkdir(parents=True, exist_ok=True)
    copied, rerun, missing = 0, 0, []
    for path in paths:
        if sha(path) != sha(out_inst / path.name):
            rerun += 1
            continue
        res = src_res / f"{path.stem}.json.gz"
        if not res.is_file():
            missing.append(path.stem)
            continue
        if not (out_res / res.name).exists():
            shutil.copyfile(res, out_res / res.name)
            copied += 1
    print(f"copied {copied} result files to {out_res}; {rerun} instances differ and need running; "
          f"{len(missing)} unchanged instances have no result in {src_res} {missing[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--force", action="store_true", help="overwrite existing output instances")
    parser.add_argument("--copy-results", action="store_true",
                        help="copy results of unchanged instances: SRC_INSTANCES OUT_INSTANCES SRC_RESULTS OUT_RESULTS")
    args = parser.parse_args()
    if args.copy_results:
        if len(args.paths) != 4:
            parser.error("--copy-results takes SRC_INSTANCES OUT_INSTANCES SRC_RESULTS OUT_RESULTS")
        copy_results(*args.paths)
    else:
        if len(args.paths) != 2:
            parser.error("give SRC and OUT")
        make(*args.paths, force=args.force)


if __name__ == "__main__":
    main()
