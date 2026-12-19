"""Is MinForce (most attractive tip-sample force per pixel) a sample-independent measure of
the tip radius?  One held AC image per sample; tip_radius changes every 2 lines."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afmac.client import SmartAFM
from afmac import core

RS = [3e-9, 5e-9, 8e-9, 12e-9, 16e-9, 20e-9, 25e-9, 35e-9, 50e-9, 80e-9, 120e-9]
SAMPLES = {"flat70G": {"profile": "flat", "E_sample": 7e10},
           "flat1G": {"profile": "flat", "E_sample": 1e9, "roughness_rms": 1e-9},
           "stiffsoft": {"profile": "stiff/soft"},
           "lam50": {"profile": "lamellar", "depth": 5e-8, "E_sample": 1e10}}
A0, R_SP = float(sys.argv[1]) * 1e-9 if len(sys.argv) > 1 else 30e-9, float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else list(SAMPLES)
PROBE = sys.argv[4] if len(sys.argv) > 4 else "AC240"
RS = [2e-9, 3e-9, 5e-9, 8e-9, 12e-9, 16e-9, 20e-9, 25e-9, 35e-9, 50e-9, 80e-9, 120e-9, 200e-9] if len(sys.argv) > 3 else RS
t = SmartAFM()
out = {}
for name, sp in [(n, SAMPLES[n]) for n in ONLY]:
    t._call("POST", "/api/settings/reset", {"part": "params"})
    t.put_settings(params={"probe": PROBE})
    t.put_settings(params={**sp, "tip_radius": RS[0]})
    inst = core.prepare_ac(t, log=lambda *a: None)

    class C:
        name = "radii"
        def start(self, scan): return {**scan, **inst.scan_for(A0, R_SP), "gain": 15}
        def update(self, line):
            n = line["number"] + 1
            if n % 2 == 0 and n // 2 < len(RS):
                t.next  # params change goes with next(); handled below
                self.pending = RS[n // 2]
            return None
        def report(self): return {}
    # custom loop: params change per line
    scan = {**core.summary(t)["settings"]["scan"], "points": 128, "lines": 2 * len(RS), "scan_rate": 1.0,
            "scan_size": 5e-7, "aspect": "1:1", **inst.scan_for(A0, R_SP), "gain": 15}
    rid = t.start_image(scan, hold=True)
    rows = []
    for d in t.lines(rid, channels=["MinForce", "MaxForce", "Phase"]):
        R = RS[d["number"] // 2]
        mn = np.concatenate([d["data"]["MinForce"][k] for k in core.DIRS])
        mx = np.concatenate([d["data"]["MaxForce"][k] for k in core.DIRS])
        rows.append((R, float(np.nanmedian(mn)), float(np.nanpercentile(mn, 5)), float(np.nanmedian(mx)),
                     float(np.nanmean(mx > 0.05e-9))))
        if d["number"] >= scan["lines"] - 1:
            break
        n = d["number"] + 1
        t._call("POST", f"/api/runs/{rid}/next", {"scan": {}, "params": {"tip_radius": RS[n // 2]} if n % 2 == 0 else {}})
    t.wait(rid)
    out[name] = rows
    print(name)
    for i in range(1, len(rows), 2):
        R, mmed, m5, xmed, touch = rows[i]
        print(f"   R {R*1e9:5.0f} nm  MinForce med {mmed*1e9:7.2f}  p5 {m5*1e9:7.2f}  MaxForce med {xmed*1e9:7.2f}  touch {touch:.2f}  ratio {-mmed/R:.3f} nN/nm")
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / f"minforce_{PROBE}_A{int(A0*1e9)}_r{R_SP}.json", "w"))
