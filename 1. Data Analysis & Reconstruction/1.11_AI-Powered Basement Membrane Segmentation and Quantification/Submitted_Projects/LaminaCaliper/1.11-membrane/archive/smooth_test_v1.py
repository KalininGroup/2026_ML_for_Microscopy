"""Smoothing and gap filling of the measured mask, tested against the synthetic truth.

Criteria: results/prototypes/criteria_smooth.json. synth_image noise seed is fixed in that module.
  python smooth_test_v1.py     -> results/prototypes/smooth_test.csv, .log
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import core  # noqa: E402
import prototypes as P  # noqa: E402
import synth_image as si  # noqa: E402
import verify_core as vc  # noqa: E402

CRIT = json.loads((P.OUT / "criteria_smooth.json").read_text())


def log(msg):
    """time + message -> stdout and results/prototypes/smooth_test.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(P.OUT / "smooth_test.log", "a") as f:
        f.write(line + "\n")


def score(truth, r, keep):
    """Error against truth over positions in `keep` that lie outside the true gaps (+/- 20 nm):

    e_i = |s_i - S(arc_i)|;  returns (median e, P90 e, P90 of neighbouring jumps, n).
    """
    _, s = si.signed(truth, (r["xy"] + 0.5) * r["px_nm"])
    gap = np.array([any(a - 20 <= v <= b + 20 for a, b in truth["gaps"]) for v in s])
    ok = keep & ~gap
    e = np.abs(r["sep_nm"][ok] - si.S_of(s[ok], truth["L"]))
    return float(np.median(e)), float(np.percentile(e, 90)), P.neighbour_jumps(r)[1], int(ok.sum()), gap


def main():
    """All conditions x pixel sizes x (raw, three windows, default + fill)."""
    log(f"start synth_image rng seed=7 windows={CRIT['windows_nm']}")
    depth, texture = si.A_LINE, si.TEXT_SD
    rows = []
    for name, d, t in (("standard", depth, texture), ("faint lines", 25.0, texture),
                       ("strong texture", depth, 15.0)):
        si.A_LINE, si.TEXT_SD = d, t
        si.rng = np.random.default_rng(7)              # same field for every condition
        truth = si.build_truth()
        for px in (3.38, 5.51):
            img, mask = si.render(truth, px)
            r = core.measure_lines(img, px, vc.skeleton_polylines(mask), 200, px)
            variants = [("raw", r, r["used"])]
            variants += [(f"smooth {w} nm", P.smooth_edges(r, w), r["used"]) for w in CRIT["windows_nm"]]
            f, filled = P.fill_short(P.smooth_edges(r, CRIT["default_window_nm"]))
            variants.append(("smooth 100 nm, filled places only", f, filled))
            for label, v, keep in variants:
                med, p90, jump, n, gap = score(truth, v, keep)
                rows.append(dict(condition=name, px_nm=px, variant=label, n=n, median_error_nm=med,
                                 p90_error_nm=p90, p90_jump_nm=jump,
                                 filled_inside_true_gaps=int((filled & gap).sum()) if "filled" in label else 0,
                                 positions_in_true_gaps=int(gap.sum())))
                log(f"{name} {px} {label}: n={n} median {med:.1f} p90 {p90:.1f} jump {jump:.1f}"
                    + (f" filled-in-gap {rows[-1]['filled_inside_true_gaps']}" if "filled" in label else ""))
    with open(P.OUT / "smooth_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.2f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    log("end -> smooth_test.csv")


if __name__ == "__main__":
    main()
