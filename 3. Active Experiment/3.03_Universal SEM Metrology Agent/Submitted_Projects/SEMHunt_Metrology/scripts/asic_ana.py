"""Quick numbers on saved look frames: the crack line's profile, dip depth vs noise."""
import sys, numpy as np
from scipy import ndimage as ndi
D = "scratch/asic/look/"
xc, zc, mag_of = 470.0, 20.0, {}
tx, tz = 470.15, 13.11808591708541
for tag in sys.argv[1:]:
    img = np.load(D + tag + ".npy").astype(float)
    mag = float(tag.split("etd")[-1].split("inl")[-1].split("bse")[-1].split("d")[0].split("s")[0])
    pix = 127000 / mag / 1024
    u0, v0 = (tx - xc) / pix + 511.5, (tz - zc) / pix + 383.5
    col = img.mean(0)
    # line around u0: half width
    w = 1.18 / pix
    a, b = int(round(u0 - 0.3 * w)), int(round(u0 + 0.3 * w)) + 1
    prof = img[:, a:b].mean(1)
    sp = img[:, int(round(u0 + 1.05 / pix)) - 1:int(round(u0 + 1.05 / pix)) + 2].mean(1)   # the space to the right
    med = np.median(prof); sig = 1.4826 * np.median(np.abs(prof - med))
    vv = int(round(v0))
    print(tag, f"pix {pix:.4f} line cols {a}-{b} med {med:.0f} sig {sig:.0f}  space med {np.median(sp):.0f}",
          "prof around v0:", (prof[vv - 6:vv + 7] - med).round(0).astype(int), "min z-score", ((prof - med) / sig).min().round(1), "at", int(np.argmin(prof)), "v0", round(v0, 1))
