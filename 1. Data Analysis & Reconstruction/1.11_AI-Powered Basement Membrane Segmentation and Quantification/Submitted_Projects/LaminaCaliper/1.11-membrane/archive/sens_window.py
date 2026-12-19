"""Sensitivity of SEPARATION to the search window (outer limit 150/200/250 nm),
all images, both rules, per-profile and pooled. Nothing else changes.
Window 150 must reproduce PART 1 (separation_rulea_v2 / separation_ruleb).
"""
import csv

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import separation as sep
from profile_check import OUT, trace_segments, pick_points, run_profiles
from profile_all import CASES, SEM_CASE, load
from profile_views import piece_signs

WINDOWS = (150, 200, 250)
N_BOOT = 200
rng = np.random.default_rng(0)


def prepare(case):
    name, annot, clean = case
    mask, img, _, px = load(annot, clean)
    segments, _ = trace_segments(skeletonize(mask))
    picks, _ = pick_points(segments, mask.shape)
    dist = ndi.distance_transform_edt(mask)
    rows, profs, t_nm = run_profiles(img, mask, px, segments, picks, dist)
    sg = piece_signs(rows, picks, segments)[0]        # one side per centre-line piece
    sig = [sep.point_noise(img, r["row"], r["col"], px) for r in rows]
    P = np.array([np.interp(s * sep.GRID, t_nm, p) for s, p in zip(sg, profs)])
    return dict(name=name, px=px, img=img, rows=rows, profs=profs, t_nm=t_nm, sg=sg,
                sig=sig, P=P)


def per_profile(d, rule):
    out = []
    for prof, s, sig in zip(d["profs"], d["sg"], d["sig"]):
        raw = lambda x, prof=prof, s=s: np.interp(s * np.asarray(x), d["t_nm"], prof)
        out.append(sep.measure(raw, d["px"], sig, rule=rule))
    return out


def pooled(P, sig, px, rule):
    m = P.mean(0)
    return sep.measure(lambda x: np.interp(x, sep.GRID, m), px, sig / np.sqrt(len(P)), rule=rule)


def group(d):
    return "SBF-SEM" if d["name"].startswith("SEM") else f"{d['px']:.2f}"


def main():
    data = [prepare(c) for c in CASES + [SEM_CASE]]
    res, pres = [], []
    for W in WINDOWS:
        sep.SEARCH = (10, W)
        for rule in ("a", "b"):
            for d in data:
                for m in per_profile(d, rule):
                    res.append(dict(W=W, rule=rule, image=d["name"], grp=group(d),
                                    ok=m["reason"] == "", sep=m["sep"]))
                sig = float(np.median(d["sig"]))
                r = pooled(d["P"], sig, d["px"], rule)
                bs = []
                for _ in range(N_BOOT):
                    rb = pooled(d["P"][rng.integers(0, len(d["P"]), len(d["P"]))], sig, d["px"], rule)
                    bs.append(rb["sep"] if rb["reason"] == "" else np.nan)
                pres.append(dict(W=W, rule=rule, image=d["name"], grp=group(d),
                                 sep=r["sep"] if r["reason"] == "" else np.nan,
                                 sd=np.nanstd(bs) if np.isfinite(bs).any() else np.nan,
                                 fail=np.mean(np.isnan(bs)), reason=r["reason"]))
            print(f"done window {W} rule {rule}", flush=True)

    print("\n=== PER-PROFILE: median SEPARATION (nm) [readable %] by group ===")
    groups = ["3.38", "5.51", "15.61", "SBF-SEM"]
    print(f"{'rule':4s} {'group':8s} | " + " | ".join(f"{'W=' + str(W):^16s}" for W in WINDOWS)
          + " | move 150->250")
    for rule in ("a", "b"):
        for g in groups:
            cells, meds = [], []
            for W in WINDOWS:
                x = [r for r in res if r["W"] == W and r["rule"] == rule and r["grp"] == g]
                v = np.array([r["sep"] for r in x if r["ok"]])
                med = np.median(v) if len(v) else np.nan
                meds.append(med)
                cells.append(f"{med:6.1f} [{100*len(v)/len(x):4.0f}%]")
            print(f"{rule:4s} {g:8s} | " + " | ".join(f"{c:^16s}" for c in cells)
                  + f" | {meds[-1]-meds[0]:+6.1f}")

    print("\n=== POOLED (averaged oriented profile): SEPARATION ± bootstrap SD (nm), fail% ===")
    print(f"{'rule':4s} {'image':9s} | " + " | ".join(f"{'W=' + str(W):^22s}" for W in WINDOWS))
    for rule in ("a", "b"):
        for d in data:
            cells = []
            for W in WINDOWS:
                r = next(p for p in pres if p["W"] == W and p["rule"] == rule and p["image"] == d["name"])
                cells.append(f"{r['sep']:6.1f} ± {r['sd']:5.1f} ({100*r['fail']:3.0f}%)"
                             if np.isfinite(r["sep"]) else f"{'none':>6s}         ({100*r['fail']:3.0f}%)")
            print(f"{rule:4s} {d['name']:9s} | " + " | ".join(cells))

    for fn, rows in (("sens_window_profiles.csv", res), ("sens_window_pooled.csv", pres)):
        with open(OUT / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\nsaved: results/sens_window_profiles.csv, results/sens_window_pooled.csv")


if __name__ == "__main__":
    main()
