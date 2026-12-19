"""First probe of the rewritten twin: reset params, tune, one AC force curve, one small held image."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afmac.client import SmartAFM

OUT = Path(__file__).resolve().parents[1] / "results" / "probe1"
OUT.mkdir(parents=True, exist_ok=True)
t = SmartAFM()
print(t._call("POST", "/api/settings/reset", {"part": "params"}).keys())
s = t.settings()
json.dump(s, open(OUT / "settings_after_reset.json", "w"), indent=1)
print("scan", s["scan"])
print("force", s["force"], "tune", s["tune"])
t.put_settings(scan={"mode": "AC Mode"})
t0 = time.time()
tu = t.tune(auto=True)
print(f"tune {time.time()-t0:.1f}s f0 {tu['f0']:.1f} Q {tu['q']:.1f} drive {tu['drive_freq']:.1f}",
      {k: tu['settings']['scan'][k] for k in ('drive_amp', 'drive_freq', 'setpoint_ac')})
i = int(np.argmin(abs(tu['frequency'] - tu['drive_freq'])))
print("amp at drive (V)", tu['amplitude'][i], "phase", tu['phase'][i])
st = t._call("GET", "/api/settings")
# force curve
t0 = time.time()
rid = t.start_force({"mode": "AC Mode", "force_dist": 1e-7, "velocity": 2e-7, "trig_ratio": 0.3})
print("force state", t.wait(rid)["status"], f"{time.time()-t0:.1f}s")
c = t.force_curve(rid)
print({k: (v.shape, float(np.nanmin(v)), float(np.nanmax(v))) for k, v in c.items()})
np.savez(OUT / "fc.npz", **c)
# held image, 16 lines x 128 points
scan = dict(points=128, lines=16, scan_rate=1.0, scan_size=1e-6)
t0 = time.time()
rid = t.start_image({**t.settings()["scan"], **scan}, hold=True)
chans = ["Height", "Amplitude", "Phase", "MaxForce", "MinForce", "NormMean", "Truth"]
lines = []
for d in t.lines(rid, channels=chans):
    lines.append(d)
    if d["number"] == 0:
        print("line keys", d.keys(), "metrics", d.get("metrics"), "setpoint", d.get("setpoint"))
    if d["number"] >= scan["lines"] - 1:
        break
    t.next(rid)
st = t.wait(rid)
print("image", st["status"], f"{time.time()-t0:.1f}s")
print("metrics", t.metrics(rid))
for ch in chans:
    a = np.array([d["data"][ch]["Trace"] for d in lines])
    print(ch, np.nanmin(a), np.nanmedian(a), np.nanmax(a))
np.savez(OUT / "img.npz", **{f"{ch}_{k}": np.array([d["data"][ch][k] for d in lines]) for ch in chans for k in ("Trace", "Retrace")})
json.dump([{k: v for k, v in d.items() if k != "data"} for d in lines], open(OUT / "line_meta.json", "w"), indent=1, default=str)
