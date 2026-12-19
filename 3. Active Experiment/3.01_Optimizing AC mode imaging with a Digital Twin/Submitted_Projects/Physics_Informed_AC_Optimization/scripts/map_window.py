"""Map peak force, phase and tracking against free amplitude A0 and setpoint ratio r in ONE
held image: each (A0, r) gets ``per`` lines.  Usage:
  python scripts/map_window.py [--probe AC240] [--params '{"profile":"lamellar"}'] [--tag name]
Sample params given here are for experiments only; the challenge algorithms never set them."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afmac.client import SmartAFM
from afmac import core

ap = argparse.ArgumentParser()
ap.add_argument("--probe", default="AC240")
ap.add_argument("--params", default="{}")
ap.add_argument("--A0", default="8,15,25,40,60")
ap.add_argument("--r", default="0.9,0.8,0.7,0.6,0.5,0.4")
ap.add_argument("--per", type=int, default=2)
ap.add_argument("--points", type=int, default=128)
ap.add_argument("--rate", type=float, default=1.0)
ap.add_argument("--gain", type=float, default=30)
ap.add_argument("--gains", default="")
ap.add_argument("--size", type=float, default=1e-6)
ap.add_argument("--tag", default="")
a = ap.parse_args()

twin = SmartAFM()
twin._call("POST", "/api/settings/reset", {"part": "params"})
twin.put_settings(params={"probe": a.probe, **json.loads(a.params)})
inst = core.prepare_ac(twin)
A0s = [float(v) * 1e-9 for v in a.A0.split(",")]
rs = [float(v) for v in a.r.split(",")]
gains = [float(g) for g in a.gains.split(",")] if a.gains else [a.gain]
combos = [(A0, r, g) for A0 in A0s for r in rs for g in gains]


class Blocks:
    name = "blocks"

    def __init__(self):
        self.i = 0

    def start(self, scan):
        return {**scan, **self.at(0)}

    def update(self, line):
        n = line["number"] + 1
        if n % a.per == 0 and n // a.per < len(combos):
            return self.at(n // a.per)
        return None

    def at(self, i):
        A0, r, g = combos[i]
        return {"gain": g, **inst.scan_for(A0, r)}

    def report(self):
        return {"combos": combos, "per": a.per}


scan = dict(points=a.points, lines=a.per * len(combos), scan_rate=a.rate, scan_size=a.size,
            aspect="1:1", gain=a.gain)
res = core.run_held(twin, scan, Blocks())
res["instrument"] = inst
out = Path(__file__).resolve().parents[1] / "results" / f"map_{a.probe}{('_' + a.tag) if a.tag else ''}.json"
core.save(res, out)
print(f"{len(res['lines'])} lines in {res['seconds']:.0f} s -> {out.name}")
print(" A0nm    r   gain   Fmax_nN  F99   fmed  touch  ph_med ph_min  amp_err  tr_rt_nm  fb_err_nm")
p = res["params"]
pixel = a.size / a.points
tip = core.tip_array(pixel, p["tip_radius"], p["half_angle"])
for i, (A0, r, g) in enumerate(combos):
    d = res["lines"][i * a.per + a.per - 1]
    s = core.line_stats(d, A_sp=r * A0)
    x = d["data"]
    fe = []
    for k in core.DIRS:
        f = x["Height"][k] - core.dilate(np.nan_to_num(x["Truth"][k]), pixel, tip)
        fe.append(f - np.nanmedian(f))
    fb = 1e9 * np.sqrt(np.nanmean(np.concatenate(fe) ** 2))
    print(f"{A0*1e9:5.0f} {r:5.2f} {g:5.0f} {s['fmax']*1e9:8.2f} {s['f99']*1e9:5.2f} {s['fmed']*1e9:5.2f} {s['touch']:5.2f}"
          f"  {s['phase_med']:6.1f} {s['phase_min']:6.1f}  {s['amp_err']:7.3f}  {s['tr_rt']*1e9:7.2f}  {fb:7.2f}")
