"""A second signal for breaks: how much a place looks like the rest of the membrane.

Criteria: results/prototypes/criteria_gap_score.json. Uses the erasure of recover_v1; core.py is
used, never changed.   python gap_score_v1.py  -> results/prototypes/gap_score.json, .log
"""
import json
from datetime import datetime

import numpy as np
from scipy import ndimage as ndi

import core
import gap_floor_v1 as G
import recover_v1 as R
import verify_core as vc

OUT = G.OUT
X = np.arange(-150, 151, 5.0)
HALF_POS = 4                     # 4 positions x 25 nm on each side = 200 nm window
LENGTHS = (4, 8, 12, 20, 32, 40)          # 100 .. 1000 nm
N_GAPS, FALSE_Q = 60, 5.0


def log(msg):
    """time + message -> stdout and results/prototypes/gap_score.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(OUT / "gap_score.log", "a") as f:
        f.write(line + "\n")


def profiles(img, px, line, which):
    """y_i(x) for x in [-150, 150] nm, turned to the same side of the line: y_i(x) = raw_i(tau_i x)."""
    return np.array([p["raw"](p["tau"] * X) for p in R.measure_at(img, px, line, which)])


def score(prof, template, at):
    """c_i = corr( mean_{|j - i| <= 4} y_j , template ) for the positions `at` of one stretch."""
    out = []
    for i in at:
        y = prof[max(i - HALF_POS, 0):i + HALF_POS + 1].mean(0)
        out.append(np.corrcoef(y, template)[0, 1])
    return np.array(out)


def run_image(n):
    """Flag rate per gap length: share of windows with >= half of positions below the threshold,
    before and after erasing."""
    img, mask, px, _ = R.load_image(n)
    rng = np.random.default_rng(0)
    far = ndi.distance_transform_edt(~mask.astype(bool)) * px > R.DONOR_FAR_NM
    lines = [R.sample_line(img, px, p) for p in vc.skeleton_polylines(mask)
             if len(core.pixel_path(p, 1.0)[0]) >= 2]
    lines = [line for line in lines if len(line["idx"])]
    profs = [profiles(img, px, line, np.arange(len(line["idx"]))) for line in lines]
    template = np.vstack(profs).mean(0)
    intact = np.concatenate([score(p, template, range(len(p))) for p in profs])
    thr = float(np.percentile(intact, FALSE_Q))
    log(f"TEM {n}: {len(intact)} places, threshold {thr:.2f}, median score {np.median(intact):.2f}")
    table = []
    for length in LENGTHS:
        before, after = [], []
        for li, i0 in G.windows(lines, length, N_GAPS, rng):
            line = lines[li]
            lo, hi = max(i0 - HALF_POS, 0), min(i0 + length + HALF_POS, len(line["idx"]))
            which, gap = np.arange(lo, hi), range(i0 - lo, i0 - lo + length)
            before.append((score(profiles(img, px, line, which), template, gap) < thr).mean() >= 0.5)
            try:
                br, bc, old = R.erase(img, px, line, i0, length, far, rng)
            except (AssertionError, ValueError) as e:
                log(f"TEM {n} L={length}: not erased ({e})")
                before.pop()
                continue
            after.append((score(profiles(img, px, line, which), template, gap) < thr).mean() >= 0.5)
            img[br, bc] = old
        table.append(dict(gap_nm=length * 25, n=len(after), found=float(np.mean(after)),
                          false=float(np.mean(before))))
        log(f"TEM {n} {length * 25} nm: found {table[-1]['found']:.2f}, intact flagged "
            f"{table[-1]['false']:.2f} (n {table[-1]['n']})")
    return dict(px_nm=px, threshold=thr, table=table)


def main():
    """Both images, then the written pass mark."""
    log("start seed=0")
    out = {f"TEM {n}": run_image(n) for n in ("17", "38")}
    ok = all(next(t for t in d["table"] if t["gap_nm"] == 500)["found"] >= 0.8
             and next(t for t in d["table"] if t["gap_nm"] == 500)["false"] <= 0.15
             for d in out.values())
    (OUT / "gap_score.json").write_text(json.dumps(dict(images=out, passed=ok), indent=1))
    log(f"end passed={ok}")


if __name__ == "__main__":
    main()
