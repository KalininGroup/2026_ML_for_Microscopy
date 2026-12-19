"""Build the tip-radius calibration table for challenge 5 (offline, once per probe).

The twin is the forward model: for a ladder of tip radii, one held AC image at the fixed
gentle operating point (A0 = 4 nm, r = 0.5) records the median MinForce per line. Three
deliberately different samples are used; the table stores the mean over samples and their
spread, which is the evidence that the measure does not depend on the sample.

  python scripts/calibrate_tip_table.py AC240 [AC160 AC55]
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afmac.client import SmartAFM
from afmac import core, tipest

RS = [1.5e-9, 2e-9, 3e-9, 4e-9, 5e-9, 6.5e-9, 8e-9, 10e-9, 12e-9, 14e-9, 16e-9, 20e-9, 25e-9, 30e-9,
      35e-9, 42e-9, 50e-9, 60e-9, 80e-9, 100e-9, 120e-9, 150e-9]
SAMPLES = {"flat_70GPa": {"profile": "flat", "E_sample": 7e10, "roughness_rms": 3e-10},
           "stiff_soft": {"profile": "stiff/soft"},
           "steps50_1GPa_rough": {"profile": "lamellar", "depth": 5e-8, "E_sample": 1e9, "roughness_rms": 1.5e-9}}
PER = 4                     # lines per radius (the first one settles)
OUT = Path(__file__).resolve().parents[1] / "afmac" / "tip_tables"
OUT.mkdir(exist_ok=True)

t = SmartAFM()
for probe in sys.argv[1:] or ["AC240"]:
    per_sample, raw_all = {}, {}
    for name, sp in SAMPLES.items():
        t0 = time.time()
        t._call("POST", "/api/settings/reset", {"part": "params"})
        t.put_settings(params={"probe": probe})
        t.put_settings(params={**sp, "tip_radius": RS[0]})
        inst = core.prepare_ac(t, log=lambda *a: None)
        op = tipest.operating_point(inst)
        scan = {**core.summary(t)["settings"]["scan"], **tipest.SCAN, "lines": PER * len(RS),
                **inst.scan_for(op["A0"], op["r"]), "gain": op["gain"]}
        rid = t.start_image(scan, hold=True)
        vals, raw = {}, {}
        for d in t.lines(rid, channels=["MinForce"]):
            R = RS[d["number"] // PER]
            raw.setdefault(R, []).append(tipest.line_minforce(d))
            if d["number"] % PER == PER - 1:
                vals[R] = tipest.meniscus_value(raw[R][1:] if PER > 2 else raw[R])
            if d["number"] >= scan["lines"] - 1:
                break
            n = d["number"] + 1
            t._call("POST", f"/api/runs/{rid}/next",
                    {"scan": {}, "params": {"tip_radius": RS[n // PER]} if n % PER == 0 else {}})
        t.wait(rid)
        per_sample[name] = [vals[R] for R in RS]
        raw_all[name] = [raw[R] for R in RS]
        print(f"{probe} {name}: {time.time()-t0:.0f} s  " +
              " ".join(f"{R*1e9:g}:{v*1e9:.2f}" for R, v in zip(RS, per_sample[name])), flush=True)
    F = np.array(list(per_sample.values()))
    table = dict(probe=probe, operating_point=op, scan=tipest.SCAN, radius=RS,
                 minforce=F.mean(0).tolist(), spread=np.ptp(F, axis=0).tolist(),
                 per_sample=per_sample, per_line=raw_all, samples=SAMPLES, lines_per_radius=PER, made=time.strftime("%Y-%m-%d %H:%M"))
    (OUT / f"{probe}.json").write_text(json.dumps(table, indent=1))
    print(f"saved {probe}: max spread across samples {1e9*np.ptp(F, axis=0).max():.3f} nN", flush=True)
