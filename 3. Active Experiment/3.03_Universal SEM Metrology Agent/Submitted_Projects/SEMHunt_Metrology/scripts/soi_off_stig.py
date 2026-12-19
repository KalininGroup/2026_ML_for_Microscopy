"""Offline: vision.astig_fit vs _soimems.astig_fit_fast on captured triples (residual |A0_true - A0_fit| and time)."""
import sys, glob, time
import numpy as np
sys.path.insert(0, "src")
from semhunt import vision as vi
from semhunt.solvers import _soimems as so
D = "scratch/soi/stigcap"
for p in sorted(glob.glob(f"{D}/*.npz")):
    z = np.load(p); imgs = [a.astype(np.float32) for a in z["imgs"]]; st = [tuple(s) for s in z["stigs"]]
    A0 = z["A0"]
    t = time.perf_counter(); r1 = vi.astig_fit(imgs, st, float(z["c_px"]), float(z["spot_px"])); t1 = time.perf_counter() - t
    t = time.perf_counter(); r2 = so.astig_fit_fast(imgs, st, float(z["c_px"]), float(z["spot_px"])); t2 = time.perf_counter() - t
    e1 = np.hypot(*(np.array(r1["A0"]) - A0)) if r1.get("ok") else np.nan
    e2 = np.hypot(*(np.array(r2["A0"]) - A0)) if r2.get("ok") else np.nan
    print(f"{p.split('/')[-1]:14s} |A0| {np.hypot(*A0):.2f} orig err {e1:.3f} ({t1:.1f}s)  fast err {e2:.3f} ({t2:.1f}s)")
