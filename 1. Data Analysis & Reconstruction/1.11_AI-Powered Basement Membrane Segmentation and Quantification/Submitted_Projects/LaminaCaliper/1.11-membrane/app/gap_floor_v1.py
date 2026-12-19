"""Resolution limit of the continuity profile: how long must a gap be before it is flagged?

Uses the erasure experiment of recover_v1.py (same erase(), same images, expert lines), with
longer gaps and with the same windows measured before erasing as a control.
core.py is used, never changed. Criteria: results/prototypes/criteria_gap_floor.json.

  python gap_floor_v1.py --smoke     TEM 38, 3 lengths, 3 gaps
  python gap_floor_v1.py             full run
"""
import csv
import json
import sys
from datetime import datetime

import numpy as np
from scipy import ndimage as ndi

import app_logic as logic
import core
import recover_v1 as R
import verify_core as vc

OUT = R.OUT / "prototypes"
CRIT = json.loads((OUT / "criteria_gap_floor.json").read_text())
MARGIN = 3
RUN_POS = 4                       # 4 positions x 25 nm = 100 nm


def log(msg):
    """time + message -> stdout and results/prototypes/gap_floor.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(OUT / "gap_floor.log", "a") as f:
        f.write(line + "\n")


def flagged(used, i0, length):
    """The two detection criteria for a window W = {i0, ..., i0+L-1}; u_i = 1 if readable.

    any(W) = [ exists i in W : u_i = 0 ]
    run(W) = [ exists a maximal block B of consecutive i with u_i = 0, |B| >= 4, B ∩ W != {} ]
    Returns (run, any) as 0/1.
    """
    bad = ~used
    lab, _ = ndi.label(bad)
    sizes = np.bincount(lab)
    inside = lab[i0:i0 + length]
    return (int(any(k and sizes[k] >= RUN_POS for k in inside)), int(bad[i0:i0 + length].any()))


def windows(lines, length, n, rng):
    """n random windows (line, start) of `length` consecutive positions inside one line piece.

    Admissible: arc_{i+1} - arc_i <= 1.5 * step over the whole window. Drawn without
    replacement, uniformly over all admissible starts; no condition on readability.
    """
    ok = [(li, i) for li, line in enumerate(lines)
          for i in range(0, len(line["idx"]) - length + 1)
          if length == 1 or np.all(np.diff(line["arc"][i:i + length]) <= 1.5 * R.STEP)]
    if not ok:
        return []
    return [ok[k] for k in rng.choice(len(ok), size=min(n, len(ok)), replace=False)]


def run_image(n, lengths, per_length):
    """One image: for every length L, erase per_length windows one at a time and record both
    criteria before and after. Fraction for (L, criterion) = sum of flags / number of windows;
    readable_after = sum_W sum_{i in W} u_i / sum_W L.
    """
    img, mask, px, _ = R.load_image(n)
    rng = np.random.default_rng(CRIT["seed"])
    far = ndi.distance_transform_edt(~mask.astype(bool)) * px > R.DONOR_FAR_NM
    lines = [R.sample_line(img, px, p) for p in vc.skeleton_polylines(mask)
             if len(core.pixel_path(p, 1.0)[0]) >= 2]
    lines = [line for line in lines if len(line["idx"])]
    rows = []
    for length in lengths:
        for li, i0 in windows(lines, length, per_length, rng):
            line = lines[li]
            lo, hi = max(i0 - MARGIN, 0), min(i0 + length + MARGIN, len(line["idx"]))
            which, j0 = np.arange(lo, hi), i0 - lo

            def read():
                return np.array([p["used"] for p in R.measure_at(img, px, line, which)], bool)

            before = read()
            try:
                br, bc, old = R.erase(img, px, line, i0, length, far, rng)
            except (AssertionError, ValueError) as e:        # no donor region of that size
                log(f"TEM {n} L={length} line {li} start {i0}: not erased ({e})")
                continue
            after = read()
            img[br, bc] = old
            run_b, any_b = flagged(before, j0, length)
            run_a, any_a = flagged(after, j0, length)
            rows.append(dict(image=f"TEM {n}", px_nm=round(px, 4), gap_positions=length,
                             gap_nm=length * R.STEP, line=li, start=int(i0),
                             readable_before=int(before[j0:j0 + length].sum()),
                             readable_after=int(after[j0:j0 + length].sum()),
                             run_before=run_b, run_after=run_a, any_before=any_b, any_after=any_a))
        got = [r for r in rows if r["gap_positions"] == length]
        if got:
            m = lambda k: np.mean([r[k] for r in got])
            log(f"TEM {n} L={length * R.STEP:.0f} nm n={len(got)}: run>=100 {m('run_after'):.2f} "
                f"(intact {m('run_before'):.2f}); any {m('any_after'):.2f} (intact {m('any_before'):.2f})")
    return rows


def limit(table, key):
    """Smallest L with f(L') >= 0.8 for every tested L' >= L, else None; f = flagged fraction."""
    best = None
    for t in sorted(table, key=lambda t: -t["gap_nm"]):
        if t[key] < 0.8:
            break
        best = t["gap_nm"]
    return best


def summarise(rows):
    """Per image: fractions per length and the two resolution limits (see limit())."""
    out = {}
    for name in dict.fromkeys(r["image"] for r in rows):
        sub = [r for r in rows if r["image"] == name]
        table = []
        for length in sorted({r["gap_positions"] for r in sub}):
            got = [r for r in sub if r["gap_positions"] == length]
            m = lambda k: float(np.mean([r[k] for r in got]))
            table.append(dict(gap_nm=length * R.STEP, n=len(got), run_after=m("run_after"),
                              run_before=m("run_before"), any_after=m("any_after"),
                              any_before=m("any_before"),
                              readable_after=m("readable_after") / length,
                              readable_before=m("readable_before") / length))
        out[name] = dict(px_nm=sub[0]["px_nm"], table=table, limit_run_nm=limit(table, "run_after"),
                         limit_any_nm=limit(table, "any_after"))
    return out


def main():
    """Run, write gap_floor.csv and gap_floor.json."""
    smoke = "--smoke" in sys.argv
    lengths = [1, 8, 40] if smoke else CRIT["gap_positions"]
    n = 3 if smoke else CRIT["gaps_per_length"]
    log(f"start seed={CRIT['seed']} smoke={smoke} lengths={lengths} per_length={n}")
    rows = []
    for image in (["38"] if smoke else ["17", "38"]):
        rows += run_image(image, lengths, n)
    stem = "gap_floor_smoke" if smoke else "gap_floor"
    with open(OUT / f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"{stem}.json").write_text(json.dumps(summarise(rows), indent=1))
    log(f"end -> {stem}.csv, {stem}.json")


if __name__ == "__main__":
    main()
