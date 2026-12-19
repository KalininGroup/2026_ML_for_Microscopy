"""Offline: pad + crack detection on collected frames. Usage: soi_off_pads.py tag view [seeds]"""
import sys, json, glob, re
import numpy as np
sys.path.insert(0, "src")
from semhunt.scope import Frame
from semhunt.solvers import _soimems as so
D = "scratch/soi/col"
tag = sys.argv[1]; views = sys.argv[2].split(",")
files = sorted(glob.glob(f"{D}/{tag}_s*.json"), key=lambda p: int(re.search(r"_s(\d+)\.json", p).group(1)))
for p in files:
    info = json.load(open(p)); s = info["seed"]
    tx, ty, tz = info["points"]["other"]; w = info["params"]["crack_w"] * 1e6
    best = []
    for view in views:
        a = np.load(p.replace(".json", f"_{view}.npy")); m = info[view]
        f = Frame(a.astype(np.float32), m["sx"], m["sy"], m["pix"], m["mag"])
        pads, lab, au, base = so.find_pads(f)
        c = so.find_crack_in_pads(f, pads, lab)
        if c:
            best.append((view, f, pads, c))
    allc = sorted([(cc["score"], view, f, cc) for view, f, pads, c in best for cc in c], key=lambda t: t[0])
    sc, view, f, c0 = allc[0]
    x, z = f.xz(c0["u"], c0["v"])
    pd = c0["pad"]; mpx = 1.0 / f.pix
    ext = so.crack_extent(f.img, f.pix, c0["u"], c0["v"], c0["along"], bounds=(pd["u0"] + mpx, pd["u1"] - mpx, pd["v0"] + mpx, pd["v1"] - mpx))
    xe, ze = f.xz(ext["u"], ext["v"]) if ext else (np.nan, np.nan)
    second = [t[0] for t in allc if abs(t[3]["pad"]["z"] - c0["pad"]["z"]) > 30][:1]
    npads = {view: len(pads) for view, f, pads, c in best}
    print(f"s{s:3d} w {w:.2f} truth ({tx:7.1f},{tz:7.1f}) best {view} score {sc:6.1f} 2nd-pad {second[0] if second else 0:6.1f} along {c0['along']} "
          f"at ({float(x):7.1f},{float(z):7.1f}) ext ({float(xe):7.1f},{float(ze):7.1f}) err {np.hypot(float(xe)-tx, float(ze)-tz):5.2f} len {ext and ext['len_px']*f.pix:.1f} npads {npads}")
