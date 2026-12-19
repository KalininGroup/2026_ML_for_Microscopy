"""Track T: does holding the first map with 40 lines since the change help LiveTipMap? (simulation)

    conda run -n microhack --no-capture-output python results/track_t/t4_hold_check.py

Scans: 24 blunting (gradual: the radius grows line by line) and 24 fracture scans of the tune list with relief >= 5 nm
and at least 300 lines after the onset, and 12 new seeds (10-21) of the demo scene (abrupt, 2 -> 15 nm). Alarm = the true
change line. Per line from 40 lines after the change: tip-shape error (copilot.viewer.tip_compare.tip_error_nm) of the map in
force, mean over those lines, then over scans; 95 % range of the difference from resampled scans.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot import contracts as c                        # noqa: E402
from copilot.learned.tip_map import HOLD_LINES, LiveTipMap  # noqa: E402
from copilot.official import datasets                     # noqa: E402


def load(job):
    kind, i = job
    if kind == "demo":
        from copilot.mcp.real import real_scene
        make = real_scene(seed=i)
        world, (tips, surface) = make(0), make.truth(0)
        return [world.step() for _ in tips], tips, surface, 200
    lab = datasets.label("tune", i)
    s = datasets.generate(lab)
    _, t, _ = datasets._sim()
    tips = [c.TipParams.from_auburn(x) for x in
            t.tip_schedule(t.CLASSES[lab["degradation_class"]], lab["onset_line"], **lab["tip_params"])]
    recs = [c.LineRecord(y, lab["pixel_size_nm"], s["height_trace"][y], s["height_retrace"][y]) for y in range(datasets.N)]
    return recs, tips, s["true_surface"], lab["onset_line"]


def one(job):
    from copilot.viewer.tip_compare import tip_error_nm
    recs, tips, surface, on = load(job)
    depth, px = float(np.subtract(*np.percentile(surface, [99.9, .1]))), recs[0].pixel_size_nm
    if depth < 5:
        return None
    live, maps = LiveTipMap(), {}
    for y, rec in enumerate(recs[max(on - 160, 0):], max(on - 160, 0)):
        m = live.step(rec)
        if m:
            maps[y] = m
    held = min((y for y in maps if y >= on + HOLD_LINES), default=None)
    if held is None:
        return None
    err, free, keep, nom = {}, [], [], []

    def e(k, y):
        key = (k, tips[y])
        if key not in err:
            err[key] = tip_error_nm(maps[k] if k != "nom" else c.NOMINAL_TIP, tips[y], px, depth)
        return err[key]
    for y in range(held, len(recs)):
        free.append(e(max(k for k in maps if k <= y), y)); keep.append(e(held, y)); nom.append(e("nom", y))
    return job[0], [float(np.mean(v)) for v in (nom, free, keep)]


if __name__ == "__main__":
    jobs = [("demo", i) for i in range(10, 22)]
    for kind, cls in (("blunting", 1), ("fracture", 2)):
        ok = [i for i in range(600) if (l := datasets.label("tune", i))["degradation_class"] == cls and 20 <= l["onset_line"] <= 724]
        jobs += [(kind, i) for i in ok[:60]]
    got = {}
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(one, jobs):
            if r and len(got.setdefault(r[0], [])) < 24:
                got[r[0]].append(r[1])
    res, rng = {}, np.random.default_rng(0)
    for k, v in got.items():
        v = np.array(v)
        d = v[:, 2] - v[:, 1]
        ci = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
        res[k] = {"n": len(v), "nominal": v[:, 0].mean(), "without_hold": v[:, 1].mean(), "with_hold": v[:, 2].mean(),
                  "difference": d.mean(), "range_95": ci.tolist(), "share_hold_better": float((d < 0).mean())}
        print(k, {a: np.round(b, 2).tolist() for a, b in res[k].items()})
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
