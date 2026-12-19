"""Does the pull-off force of a contact force curve measure the tip radius independent of
the sample?  Contact force curves at several tip radii on several samples."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afmac.client import SmartAFM

t = SmartAFM()
law = t._call("GET", "/api/forcelaw", query={"radius": 25e-9})
print("forcelaw keys", law.keys(), [ (m.get("name"), [k for k in m]) for m in law["materials"]][:3])
rows = []
samples = {"flat70G": {"profile": "flat", "E_sample": 7e10},
           "flat1G": {"profile": "flat", "E_sample": 1e9},
           "stiffsoft": {"profile": "stiff/soft"}}
for sname, sp in samples.items():
    for R in (5e-9, 12e-9, 25e-9, 50e-9):
        t._call("POST", "/api/settings/reset", {"part": "params"})
        t.put_settings(params={**sp, "tip_radius": R}, scan={"mode": "Contact"})
        rid = t.start_force({"mode": "Contact", "force_dist": 5e-8, "velocity": 2e-7, "trig_force": 5e-9})
        t.wait(rid)
        c = t.force_curve(rid)
        seg = c["Segment"]
        F = c["Force"]
        ret = seg == 1
        app = seg == 0
        po = -float(np.min(F[ret]))
        snap = -float(np.min(F[app]))
        summ = t._call("GET", "/api/settings")["summary"]
        rows.append((sname, R, po, snap, summ.get("adhesion")))
        print(f"{sname:10s} R {R*1e9:4.0f} nm  pull-off {po*1e9:7.2f} nN  approach min {snap*1e9:6.2f} nN  summary adhesion {summ.get('adhesion',0)*1e9:6.2f} nN")
json.dump(rows, open(Path(__file__).resolve().parents[1] / "results" / "adhesion_probe.json", "w"))
