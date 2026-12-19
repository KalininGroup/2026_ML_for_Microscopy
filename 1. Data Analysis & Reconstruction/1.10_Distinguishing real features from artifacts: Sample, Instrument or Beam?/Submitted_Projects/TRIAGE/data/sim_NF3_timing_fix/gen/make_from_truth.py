"""Re-make an existing labelled sim set case by case with the timing fix (17 Dec 2026).

    TEMVIEW_ROOT=... python make_from_truth.py SRC_DIR OUTDIR [SEED=3] [PREFIX=syn03]

Reads SRC_DIR/truth_details.csv and reuses every case's plan: specimen, class, artifact kind, onset frame, dose,
counts, defocus and thickness. Only things drawn inside the series (stage moves, drift vector, artifact size,
hot-pixel positions, shot noise) are new random draws. Needed for New_folder_1: its generator drew the specimen
per case from the same random stream as the shot noise, so a changed image changes every later case's draws.
"""
import csv, sys
from pathlib import Path
import numpy as np
from make_series_v2 import series, tk, SPEC, THICK


def u_of(r):
    sp = r["specimen"]; p = SPEC[sp]
    kV, lo, hi = p["beam"] if r["origin"] == "beam" else p["calm"]
    u0 = (np.log(float(r["dose_e_per_A2_per_s"])) - np.log(lo)) / (np.log(hi) - np.log(lo))
    u1 = (float(r["counts_per_px"]) - p["counts"][0]) / (p["counts"][1] - p["counts"][0])
    u2 = (float(r["thickness_nm"]) - THICK[sp][0]) / (THICK[sp][1] - THICK[sp][0]) if sp in THICK else 0.5
    df = -float(r["defocus_nm"])
    u3 = (df - 80) / 40 if sp == "bio" else (df - 50) / 60
    return np.clip([u0, u1, u2, u3], 0, 0.999999)


def main(src, out, seed=3, prefix="syn03"):
    src, out = Path(src), Path(out); (out / "series").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed); tem = tk.connect(); rows = []
    for i, r in enumerate(csv.DictReader(open(src / "truth_details.csv"))):
        art = r["artifact"] if r["origin"] == "instrument" else None
        onset = int(r["onset_frame"]) if r["origin"] == "instrument" else None
        frames, stage, meta = series(tem, rng, r["specimen"], r["origin"], art, onset, u_of(r))
        case = f"{prefix}-{i:03d}"
        np.savez_compressed(out / "series" / f"{case}.npz", frames=frames, stage_nm=stage)
        rows.append(dict(case=case, split="dev", file=f"series/{case}.npz", **meta))
        print(case, r["specimen"], r["origin"], meta["artifact"], meta["onset_frame"], flush=True)
    pub = ["case", "split", "file", "specimen", "kV", "pixel_A", "frame_interval_s", "dose_e_per_A2_per_s", "counts_per_px"]
    for name, cols in (("cases.csv", pub), ("dev_labels.csv", ["case", "origin"]), ("truth_details.csv", list(rows[0]))):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 3, a[4] if len(a) > 4 else "syn03")
