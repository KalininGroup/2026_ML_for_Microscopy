"""exp22: our Thon-ring fit on single images of twin seed 1 (offline check against reveal)."""
import sys, time; sys.path.insert(0, "align")
import numpy as np
from thon import Series
S = "C:/Users/pascu/AppData/Local/Temp/claude/s/834499747027/scratchpad/"
lam = 0.025079; dfS = -658.0; cs = (dfS / 1.2) ** 2 / lam
print("Cs mm", cs / 1e7)
for name, off in (("im_0_325", 0), ("im_-100_828", -1000), ("im_100_435", 1000)):
    s = Series(lam, cs); s.add(np.load(S + name + ".npy"), 0.8928571, off)
    t = time.time(); df, ax, ay, w, c = s.fit()
    print(name, f"df0 {df/10:.2f} nm  A1 {np.hypot(ax,ay)/10:.2f} nm @ {np.degrees(np.arctan2(ay,ax))/2%180:.1f}  w {w:.3f}  cost {c:.3f}  {time.time()-t:.1f}s")
print("truth: df0 -205.1, A1 33.5 @ 176.6")
