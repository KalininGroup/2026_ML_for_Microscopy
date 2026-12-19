"""Offline: sensor geometry from collected overviews vs truth."""
import sys, json, glob, re
import numpy as np
sys.path.insert(0, "src")
from semhunt.scope import Frame
from semhunt.solvers import _soimems as so
D = "scratch/soi/col"
tag = sys.argv[1]
files = sorted(glob.glob(f"{D}/{tag}_s*.json"), key=lambda p: int(re.search(r"_s(\d+)\.json", p).group(1)))
for p in files:
    info = json.load(open(p)); s = info["seed"]; tp = info["params"]
    cx, tD, cz = info["points"]["sensor"]; PMx = tp["mass_x"] * 1e6; L = tp["finger_length"] * 1e6; nF = tp["finger_count"]; pit = tp["electrode_pitch"] * 1e6
    a = np.load(p.replace(".json", "_ov150.npy")); m = info["ov150"]
    f = Frame(a.astype(np.float32), m["sx"], m["sy"], m["pix"], m["mag"])
    r = so.find_sensor(f)
    if r is None:
        print(f"s{s:3d} NONE"); continue
    el, er = cx - PMx / 2, cx + PMx / 2
    print(f"s{s:3d} back {tp['backside']} edges err {r['edge'][0]-el:+.2f} {r['edge'][1]-er:+.2f}  L err {r['L'][0]-L:+.2f} {r['L'][1]-L:+.2f}  cz err {r['cz']-cz:+.2f} "
          f"half-z err {(r['z1']-r['z0']-16)/2 - nF*pit/2:+.2f} bars {r['bars']} mism {r['pair_mismatch']:.1f}")
