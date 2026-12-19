"""Write materials.csv (material/orientation per image) next to a prepared Wei set.

    python -m trustatoms.wei_materials wei_atom.h5 [data/prepared/wei-experimental]
"""

import csv
import sys
from pathlib import Path

import h5py

from atoms_challenge.prepare import load_names


def main(h5, prepared="data/prepared/wei-experimental"):
    ids = {r["image_id"] for r in csv.DictReader(open(Path(prepared) / "manifest.csv"))}
    rows = []
    with h5py.File(h5, "r") as f:
        t = f["metadata/table"]
        nums = load_names(t.attrs["values_block_0_kind"])
        strs = load_names(t.attrs["values_block_1_kind"])
        for row in t:
            m = dict(zip(nums, map(float, row["values_block_0"])))
            m.update(zip(strs, [x.decode().rstrip("\x00") for x in row["values_block_1"]]))
            if f"wei-{m['key']}" in ids:
                rows.append({"image_id": f"wei-{m['key']}", **m})
    with open(Path(prepared) / "materials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    print(main(*sys.argv[1:]))
