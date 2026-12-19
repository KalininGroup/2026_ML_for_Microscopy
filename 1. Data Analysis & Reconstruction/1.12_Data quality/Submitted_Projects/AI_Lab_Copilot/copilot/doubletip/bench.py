"""The agreed test of the classical double-tip route, on track B's demo scene (tip change at line 200 of 512).

    conda run -n microhack python -m copilot.doubletip.bench 400 424 [out.csv]        (first seed, end)

Per seed three scans of one surface: second apex from line 200 on, blunted tip (15 nm) from line 200 on, unchanged tip.
Pass (users, 2026-12-16): second apex found in at least 20 of 24 scans and tip error below that of the nominal tip;
false finds are counted on the other two. Tip error: `copilot.viewer.tip_compare.tip_error_nm`, true tip of the last line.
Seeds 400-423 are the final test: the method was developed on seeds 1000 and up and frozen before they were run.
Needs `real_scene(tip_after=...)` and `tip_compare` of 2026-12-16.
"""
from __future__ import annotations

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def job(a) -> dict:
    kind, seed = a
    from copilot.doubletip.doubletip import DoubleTip
    from copilot.mcp.real import double_tip, real_scene
    from copilot.viewer.tip_compare import tip_error_nm

    make = real_scene(seed=seed, tip_after=double_tip(seed) if kind == "double" else None)
    i = 1 if kind == "unchanged" else 0
    world, d, seen = make(i), DoubleTip(), []
    d.reset(world.header)
    for _ in range(world.header.n_lines):
        new = d.step(world.step())
        seen += [new] if new else []
    out = {"kind": kind, "seed": seed, "found": bool(seen)}
    tips, surface = make.truth(i)
    true, depth = tips[-1], float(np.ptp(np.percentile(surface, [0.1, 99.9])))
    error = lambda t: tip_error_nm(t, true, 1.0, depth)
    if kind == "double":
        t = true.lobes[0]
        out |= {"true_dx": t.du_nm, "true_dy": t.dv_nm, "true_dh": t.recess_nm, "nominal_err": error(world.header.nominal_tip)}
    if seen:
        f = d.finding
        dx, dy, dh = f.second_apex
        out |= {"line_found": seen[0].line, "first_line": f.first_line, "dx": dx, "dy": dy, "dh": dh, "pairs": f.n_pairs,
                "spikes": f.n_spikes, "spread": f.spread_nm, "main_radius": f.tip.radius_nm, "err": error(f.tip), "err_first": error(seen[0].tip)}
        if kind == "double":
            out |= {"offset_off": math.hypot(dx - t.du_nm, dy - t.dv_nm), "dh_off": dh - t.recess_nm}
    return out


def main(argv) -> int:
    seeds = range(int(argv[0]), int(argv[1]))
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(job, [(k, s) for k in ("double", "blunted", "unchanged") for s in seeds]))
    for r in rows:
        if r["kind"] == "double" or r["found"]:
            print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    if len(argv) > 2:
        with open(argv[2], "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    double = [r for r in rows if r["kind"] == "double"]
    hit = [r for r in double if r["found"]]
    print(f"second apex found in {len(hit)} of {len(double)}; false finds: " + ", ".join(
        f"{k} {sum(r['found'] for r in rows if r['kind'] == k)} of {len(seeds)}" for k in ("blunted", "unchanged")))
    if hit:
        med = lambda k: f"{np.median([r[k] for r in hit]):.2f} (largest {max(abs(r[k]) for r in hit):.2f})"
        print(f"tip error nm: {med('err')}, at the first report {med('err_first')}, nominal tip {med('nominal_err')}; better than "
              f"nominal in {sum(r['err'] < r['nominal_err'] for r in hit)}; offset off by {med('offset_off')} nm, height difference "
              f"by {med('dh_off')} nm; found at line {med('line_found')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
