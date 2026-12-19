"""200 (or N) balanced labelled cases for challenge 1.10, using make_series_v2.series().

    TEMVIEW_ROOT=/path/to/TEM-view python make_balanced.py OUTDIR [N=200] [SEED=2026] [PREFIX=syn04]

Balance, by design rather than by luck:
  * classes as equal as possible (N/3 each);
  * specimens per class in the organizers' proportions: sample and instrument split evenly over gr, bio, au, si, sto;
    beam split mof 40% / bio 30% / gr 30% (their 30 per class: 6 each; and 12 / 9 / 9);
  * instrument: the 5 artifact kinds equally often within every specimen, onset frames 1-4 equally often;
  * dose, counts, thickness and defocus are Latin-hypercube stratified inside each specimen x class cell, so every
    class covers the same ranges evenly (dose ranges differ only where physics needs it: gr kV, bio dose);
  * stage moves, drift, noise are drawn from the same distribution for every class.
The plan is shuffled, so case number says nothing about the class.
"""
import csv, sys, itertools
from pathlib import Path
import numpy as np
from make_series_v2 import series, tk

KINDS = ["focus", "astigmatism", "drift", "hot_pixels", "column"]


def split(n, keys, weights=None):
    w = np.array(weights or [1] * len(keys), float); raw = n * w / w.sum()
    k = np.floor(raw).astype(int); rest = n - k.sum()
    for i in np.argsort(-(raw - k))[:rest]: k[i] += 1
    return dict(zip(keys, k.tolist()))


def plan(n, rng):
    per = split(n, ["sample", "instrument", "beam"])
    rows = []
    for sp, k in split(per["sample"], ["gr", "bio", "au", "si", "sto"]).items():
        rows += [(sp, "sample", None, None)] * k
    inst = split(per["instrument"], ["gr", "bio", "au", "si", "sto"])
    j = 0
    for sp, k in inst.items():  # one global cycle so kinds and onsets stay balanced overall and per specimen
        for _ in range(k):
            rows.append((sp, "instrument", KINDS[j % 5], 1 + j % 4)); j += 1
    for sp, k in split(per["beam"], ["mof", "bio", "gr"], [4, 3, 3]).items():
        rows += [(sp, "beam", None, None)] * k
    # stratified settings: inside every specimen x class cell, each of dose, counts, thickness and defocus gets one
    # value from each of k equal slices of its range (Latin hypercube), so all classes see the same spread
    cells = {}
    for i, (sp, o, a, on) in enumerate(rows):
        cells.setdefault((sp, o), []).append(i)
    U = np.zeros((len(rows), 4))
    for idx in cells.values():
        k = len(idx)
        for d in range(4):
            U[idx, d] = (rng.permutation(k) + rng.random(k)) / k
    rows = [r + (U[i],) for i, r in enumerate(rows)]
    return [rows[i] for i in rng.permutation(len(rows))]


def main(out, n=200, seed=2026, prefix="syn04"):
    out = Path(out); (out / "series").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed); tem = tk.connect(); rows = []
    for i, (spec, origin, art, onset, u) in enumerate(plan(n, rng)):
        frames, stage, meta = series(tem, rng, spec, origin, art, onset, u)
        case = f"{prefix}-{i:03d}"
        np.savez_compressed(out / "series" / f"{case}.npz", frames=frames, stage_nm=stage)
        rows.append(dict(case=case, split="test", file=f"series/{case}.npz", **meta))
        print(case, spec, origin, meta["artifact"], meta["onset_frame"], flush=True)
    pub = ["case", "split", "file", "specimen", "kV", "pixel_A", "frame_interval_s", "dose_e_per_A2_per_s", "counts_per_px"]
    for name, cols in (("cases.csv", pub), ("labels.csv", ["case", "origin"]), ("truth_details.csv", list(rows[0]))):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 2026, a[4] if len(a) > 4 else "syn04")
