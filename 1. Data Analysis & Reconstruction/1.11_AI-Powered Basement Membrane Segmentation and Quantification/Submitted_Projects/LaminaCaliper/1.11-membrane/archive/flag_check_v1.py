"""The break flag exactly as the app applies it, on the erasure experiment (TEM 17 and 38).

Seed 0. Gaps of 100..1000 nm are erased one at a time on the doctor's lines; an erased window is
"found" if any flagged stretch overlaps it; the same windows before erasing are the control.
  python flag_check_v1.py  -> results/prototypes/flag_check.json, .log
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import core  # noqa: E402
import flags as F  # noqa: E402
import gap_floor_v1 as G  # noqa: E402
import recover_v1 as R  # noqa: E402
import verify_core as vc  # noqa: E402

LENGTHS, N_GAPS = (200, 500, 1000), 40


def log(msg):
    """time + message -> stdout and results/prototypes/flag_check.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(G.OUT / "flag_check.log", "a") as f:
        f.write(line + "\n")


def flagged(img, px, polys):
    """(positions, their image xy) of the app's break flag on the measured lines."""
    r = core.measure_lines(img, px, polys)
    hit = np.zeros(len(r["used"]), bool)
    for at in F.runs(F.possible_break_places(r), r, F.BREAK_NM):
        hit[at] = True
    return r, hit


def main():
    """Share of erased windows with a flag, and of the same windows flagged before erasing."""
    log(f"start seed=0 lengths={LENGTHS} n={N_GAPS}")
    out = {}
    for n in ("17", "38"):
        img, mask, px, _ = R.load_image(n)
        rng = np.random.default_rng(0)
        far = ndi.distance_transform_edt(~mask.astype(bool)) * px > R.DONOR_FAR_NM
        polys = [p for p in vc.skeleton_polylines(mask) if len(core.pixel_path(p, 1.0)[0]) >= 2]
        lines = [R.sample_line(img, px, p) for p in polys]
        polys = [p for p, s in zip(polys, lines) if len(s["idx"])]
        lines = [s for s in lines if len(s["idx"])]
        r0, hit0 = flagged(img, px, polys)
        table = []
        for nm in LENGTHS:
            length = int(nm // 25)
            found, false = [], []
            for li, i0 in G.windows(lines, length, N_GAPS, rng):
                line = lines[li]
                ij = line["path"][line["idx"][i0:i0 + length]][:, ::-1]        # (x, y)
                near = lambda r, hit: bool(hit.any() and np.min(np.linalg.norm(
                    r["xy"][hit][:, None] - ij[None], axis=2)) * px <= 30)
                try:
                    br, bc, old = R.erase(img, px, line, i0, length, far, rng)
                except (AssertionError, ValueError):
                    continue
                r1, hit1 = flagged(img, px, polys)
                img[br, bc] = old
                found.append(near(r1, hit1))
                false.append(near(r0, hit0))
            table.append(dict(gap_nm=nm, n=len(found), found=float(np.mean(found)),
                              false=float(np.mean(false))))
            log(f"TEM {n} {nm} nm: found {table[-1]['found']:.2f}, intact {table[-1]['false']:.2f}")
        out[f"TEM {n}"] = dict(px_nm=px, table=table, flagged_share_intact=float(hit0.mean()))
    (G.OUT / "flag_check.json").write_text(json.dumps(out, indent=1))
    log("end")


if __name__ == "__main__":
    main()
