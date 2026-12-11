"""Copy an InstancePipeline instances_solver folder into data/ and write its MANIFEST.json
(sha256 of every file, farmer and ton totals, the provenance's protocol and variant).

    python experiments/case_study/import_instances.py SRC_DIR DATA_DIR "source text"
    e.g. python experiments/case_study/import_instances.py \
             ../InstancePipeline/output/v2_sens_rate/instances_solver data/case_study_instances_v2_rate \
             "InstancePipeline: python build.py --protocol v2 --from 4 --out v2_sens_rate --set TONS_MODEL='rate' ..."

Prints the first 16 hex digits of the manifest's sha256 (the fingerprint to check on the cluster).
"""
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml


def main() -> None:
    src, out, source = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files, n_farmers, tons, prov = {}, 0, 0.0, None
    for p in sorted(src.glob("*.yaml")):
        shutil.copy2(p, out / p.name)
        b = (out / p.name).read_bytes()
        files[p.name] = hashlib.sha256(b).hexdigest()
        inst = yaml.load(b, Loader=yaml.CSafeLoader)
        n_farmers += len(inst["farmers"])
        tons += sum(f["quantity"] for f in inst["farmers"])
        prov = inst["provenance"]
    names = sorted(files)
    manifest = {"protocol": prov["protocol"], "variant": prov.get("variant"),
                "quantity_scale": prov.get("quantity_scale", 1.0), "source": source,
                "built": str(datetime.date.today()), "quantity": prov["rules"]["quantity"],
                "n_instances": len(files), "farmers": n_farmers, "tons": round(tons, 1),
                "index_to_file": f"array index i = i-th file in sorted order (0 = {names[0]}, "
                                 f"{len(names) - 1} = {names[-1]})",
                "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(out, len(files), n_farmers, round(tons, 1),
          hashlib.sha256((out / "MANIFEST.json").read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
