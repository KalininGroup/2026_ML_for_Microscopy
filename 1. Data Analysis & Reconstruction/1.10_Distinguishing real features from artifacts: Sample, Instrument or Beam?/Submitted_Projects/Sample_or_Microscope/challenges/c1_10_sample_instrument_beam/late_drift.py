"""Do the rules see a drift that starts late? The undisturbed series of the first 240 (kit22), with only the stage log changed: from frame 4, or at frame 5 only, the specimen
moves 0.24 nm per frame that the log does not know. python late_drift.py      (some minutes; right answer: instrument)"""
import csv
from multiprocessing import Pool
import numpy as np
from origin import classify, defects, measure
from run import O, WORKERS


def one(c):
    z = np.load(O / "kit22" / (c["case"] + ".npz")); f, s, px = z["frames"], z["stage_nm"], float(c["pixel_A"]); t = np.random.default_rng(int(c["case"][1:])).uniform(0, 2 * np.pi); out = []
    for q in (3, 4):
        s2 = s.copy(); s2[q:] += (.24 * np.arange(1, 6 - q))[:, None] * [np.cos(t), np.sin(t)]; out.append(classify(measure(f, s2, px), *defects(f, s2, px)[:2], c["specimen"], float(c["kV"])))
    return c["specimen"], out


if __name__ == "__main__":
    with Pool(WORKERS) as p: R = p.map(one, [c for c in csv.DictReader(open(O / "kit22/truth.csv")) if c["origin"] == "sample"], chunksize=1)
    for j, n in enumerate(("from frame 4 on", "at frame 5 only")):
        for s in ("bio", "gr", "au", "si", "sto"):
            a = [o[j][0] for q, o in R if q == s]; print(f"moves {n}: {s:4s}", {v: a.count(v) for v in ("instrument", "sample", "beam")})
