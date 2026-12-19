"""Run the angle grid of md_threshold.py for one case, skipping results that exist. Needs the theta = 0 result of the same
side (md_thr_<case>_<p|m>.json) for the lower bracket. Upper bracket = E_max(v = +2 v_rms) cos^2(theta): above it the beam
cannot deliver the energy, so a 'none' there means the direction is inactive.
Usage: [DEVICE=cuda] python md_angles.py <case> [sides, e.g. 1,-1] [thetas, e.g. 10,20,30] [phis, e.g. 0,90,180]"""
import sys, os, json, subprocess, numpy as np
from mf import emax
case = sys.argv[1]
sides = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,-1").split(",")]
thetas = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "10,20,30").split(",")]
phis = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,90,180").split(",")]
VRMS = np.sqrt(8.617e-5 * 300 * 1.602e-19 / (12.011 * 1.6605e-27)); EMAX = float(emax(1e5, 12.011, 2 * VRMS))
for s in sides:
    tag0 = f"md_thr_{case}_{'p' if s > 0 else 'm'}"
    if not os.path.exists(tag0 + ".json"): print("skip side", s, ": run theta = 0 first"); continue
    e0 = json.load(open(tag0 + ".json"))["threshold"][0]
    for t in thetas:
        for p in phis:
            f = f"{tag0}_t{t:g}_f{p:g}.json"
            if os.path.exists(f): continue
            hi = round(EMAX * np.cos(np.radians(t)) ** 2, 2); lo = round(min(max(8.0, e0 - 4.0), hi - 1.0), 2)
            print(f"=== {case} side {s:+d} theta {t:g} phi {p:g}: bracket {lo}-{hi} eV", flush=True)
            subprocess.run([sys.executable, "md_threshold.py", case, str(s), str(lo), str(hi)], check=True,
                           env={**os.environ, "THETA": str(t), "PHI": str(p)})
