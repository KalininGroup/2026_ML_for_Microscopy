"""Lay out prepare_data.py's output the way the super plan expects (section 3.2),
until Andrei's T1 (scripts/make_split.py) is on dev.

    python to_plan_format.py --bench benchmark --out ~/mh3data
    export MH3_DATA=~/mh3data MH3_SPLIT=~/mh3data/splits/split_v2.json

Creates <out>/processed/images, <out>/processed/masks (copies, values 0/1/255)
and <out>/splits/split_v2.json. Test = the paper's 7 test fields, 164-170.
"""

import argparse
import json
import os
import shutil

from prepare_data import NOTE, make_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    meta = json.load(open(os.path.join(a.bench, "benchmark.json")))
    for src, dst in (("images", "images"), ("labels", "masks")):
        d = os.path.join(out, "processed", dst)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(os.path.join(a.bench, src)):
            shutil.copy2(os.path.join(a.bench, src, f), os.path.join(d, f))
    os.makedirs(os.path.join(out, "splits"), exist_ok=True)
    # Recompute instead of copying meta["split"]: a benchmark.json from an older
    # prepare_data.py would otherwise put split_v1 into a file named split_v2.
    s = make_split([r["stem"] for r in meta["per_field"]], meta["seed"])
    split = {"train": s["train"], "val": s["val"], "test": s["test"], "seed": meta["seed"],
             "source": meta["source"], "notes": NOTE}
    with open(os.path.join(out, "splits", "split_v2.json"), "w") as fh:
        json.dump(split, fh, indent=2)
    print(f"{out}: {len(s['train'])} train / {len(s['val'])} val / {len(s['test'])} test")
    print(f"export MH3_DATA={out} MH3_SPLIT={out}/splits/split_v2.json")


if __name__ == "__main__":
    main()
