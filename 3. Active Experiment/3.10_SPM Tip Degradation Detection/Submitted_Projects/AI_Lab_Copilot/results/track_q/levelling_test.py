"""Line levelling compared: plane, line mean, line median, line_level (simulation and real repeat pairs).
conda run -n microhack python -I results/track_q/levelling_test.py <repo root> <data folder> <repeat_pairs.json>

Analysis script as used on 2026-12-15 (track Q), kept for reruns."""
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
from copilot.quality import nhf
from copilot.quality.repeat import combine, align, level, pass_phase, _turn
from copilot.quality.line_level import level_line_jumps
from copilot.samples.silicon_wave import silicon_wave_scan
from copilot.samples.microstructure import microstructure_scan
from copilot.sim.afm_sim import pixel_mean
from copilot.quality.bench import line_offsets
def plane(a):
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]; B = np.c_[np.ones(a.size), x.ravel(), y.ravel()]; return a - (B @ np.linalg.lstsq(B, a.ravel(), rcond=None)[0]).reshape(a.shape)
M = {"plane only": plane, "line mean": lambda a: plane(a - a.mean(1, keepdims=True)), "line median": lambda a: plane(level(a)), "line_level": lambda a: plane(level_line_jumps(a)[0])}
rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
print("SIM: rms error nm against truth (plane removed); line offsets 0.3 nm jumps added")
for name, mk in (("silicon", lambda sd: silicon_wave_scan(sd)), ("lines along x", lambda sd: microstructure_scan(sd, "lines", height_nm=10.0, pitch_nm=160.0, angle_deg=0.0, shape=(300, 300))), ("mixed", lambda sd: microstructure_scan(sd, "mixed", shape=(300, 300)))):
    v = {k: [] for k in M}
    for sd in (1, 2, 3):
        d = mk(sd); h = 0.5 * (d["height_trace"] + d["height_retrace"]) + line_offsets(d["ideal"].shape[0], sd, 0.3)[:, None]; tr = plane(np.array([pixel_mean(r) for r in d["ideal"]]))
        for k, f in M.items(): v[k].append(rms(f(h) - tr))
    print(f"  {name:14s}", {k: round(float(np.mean(x)), 3) for k, x in v.items()})
J = json.load(open(sys.argv[3])); D = {d["name"]: d for d in (nhf.load_nhf(p) for p in nhf.list_files(Path(sys.argv[2])))}
def mean2(d): 
    ph = pass_phase(d["height_trace"], d["height_retrace"]); off = [np.median(d[k], 1, keepdims=True) for k in ("height_trace", "height_retrace")]
    return combine(d["height_trace"], d["height_retrace"], ph) + 0.5 * (off[0] + off[1])
res, inf = {k: [] for k in M}, []
for o in [o for o in J["pairs"] if o["res"] < 1]:
    a, b = D[o["a"]], D[o["b"]]; cut, warp, _ = align(combine(a["height_trace"], a["height_retrace"]), combine(b["height_trace"], b["height_retrace"]), 2.0); A, B = mean2(a), mean2(b)
    for k, f in M.items():
        x, y = plane(cut(f(A))), plane(warp(f(B))); lx, ly = x.mean(1), y.mean(1); res[k].append((rms(x - y) / np.sqrt(2), np.corrcoef(x.ravel(), y.ravel())[0, 1], np.corrcoef(lx, ly)[0, 1] if k not in ("line mean",) else np.nan, rms(x)))
print("REAL repeat pairs, medians: disagreement per frame nm | correlation | correlation of the line means | rms height nm")
for k, v in res.items(): print(f"  {k:12s}", np.round(np.median(v, 0), 3))
q = [level_line_jumps(mean2(d))[1] for d in D.values()]; print("real files: line_share", np.round([min(i["line_share"] for i in q), max(i["line_share"] for i in q)], 2), "guard", sum(i["guard"] for i in q), "jumps found per file", np.median([i["lines"] for i in q]))
