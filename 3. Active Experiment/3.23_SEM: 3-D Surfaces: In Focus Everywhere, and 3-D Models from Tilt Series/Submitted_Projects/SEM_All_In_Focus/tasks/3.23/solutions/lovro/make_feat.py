"""Inputs and targets of the paper height model for every cached training field (collect_train.py).
usage: make_feat.py TASK"""
import sys, glob, numpy as np
from pathlib import Path
from paper_feat import task_features, block, PREP, ZSCALE
FIELD_MM = 1003.4
MAG = {"S2-c": 5000.0, "S2-d": 20000.0}
TRAIN = Path(__file__).resolve().parent / "scratch" / "train"


if __name__ == "__main__":
    task = sys.argv[1]
    px = FIELD_MM * 1e-3 / MAG[task] / 2048 * 1e6
    for f in sorted(glob.glob(str(TRAIN / f"{task}_*.npz"))):
        out = TRAIN / ("feat_" + Path(f).name)
        if out.exists():
            continue
        d = np.load(f)
        hts = d["hts"]
        x = task_features(task, d["tilt_0"], hts, {float(t): d["tilt_%g" % t] for t in d["tilts"]}, hts,
                          float(d["angle"]), px)
        ht = -(d["wd_true"].astype(np.float64) - d["wd_offset"] - d["WD0"]) * 1e6
        P = PREP[task]
        y = (block(ht, P["pre0"] * P["ds"]) / ZSCALE).astype(np.float32)
        np.savez_compressed(out, x=x, y=y)
        print(out.name, x.shape, flush=True)
