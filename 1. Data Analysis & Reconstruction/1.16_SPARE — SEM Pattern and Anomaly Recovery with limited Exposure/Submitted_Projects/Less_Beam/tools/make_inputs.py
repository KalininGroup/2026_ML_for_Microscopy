"""Build the folder run.py expects from the frames downloaded from the challenge portal.

python tools/make_inputs.py --download <unzipped download> --setting 1kv --slots 7 --out inputs_p2
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--download", type=Path, required=True)
ap.add_argument("--setting", required=True, help="1kv or 500v")
ap.add_argument("--slots", type=int, nargs="+", required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

manifests = sorted(a.download.rglob("inputs.json"))
if not manifests:
    raise SystemExit(f"no inputs.json found under {a.download}")
source = json.loads(manifests[0].read_text(encoding="utf-8"))
paths = []
for slot in a.slots:
    number = f"{slot:02d}"
    found = []
    for path in a.download.rglob("*.npy"):
        stem = path.stem.lower()
        if path.parent.name.lower() != a.setting.lower():
            continue
        if stem in {str(slot), number} or stem.endswith(
            (f"_{number}", f"-{number}", f"_slot_{number}", f"-slot-{number}")
        ):
            found.append(path)
    found.sort()
    if not found:
        raise SystemExit(f"slot {slot} of {a.setting} not found under {a.download}")
    paths.append(found[0])
    print(a.setting, slot, "sha256", hashlib.sha256(found[0].read_bytes()).hexdigest())

stack = np.stack([np.load(p, allow_pickle=False) for p in paths])
field = next(iter(source["cases"]))
(a.out / "frames" / a.setting).mkdir(parents=True, exist_ok=True)
np.save(a.out / "frames" / a.setting / f"{field}.npy", stack)
(a.out / "inputs.json").write_text(json.dumps(
    {**source, "frame_ids": {a.setting: a.slots}}, indent=2) + "\n", encoding="utf-8")
print("wrote", a.out / "inputs.json")
