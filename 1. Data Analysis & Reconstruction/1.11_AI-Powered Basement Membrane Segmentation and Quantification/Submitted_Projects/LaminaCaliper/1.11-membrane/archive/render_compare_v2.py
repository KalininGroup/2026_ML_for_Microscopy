"""Full-resolution slide figure: the doctor's line and the three line finders on TEM 38 (TRAIN).
Uses the app's own code; nothing is measured or fitted.

Usage: python render_compare_v2.py
Output: results/app_compare/three_lines_TEM38.png (the version without the doctor is _v1).
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import find_membrane as fm                                      # noqa: E402  (first: sklearn, torch)
import line_finders as lf                                       # noqa: E402
import app_logic as logic                                       # noqa: E402
import numpy as np                                              # noqa: E402
import matplotlib                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
from scipy import ndimage as ndi                                # noqa: E402
from profile_all import CASES, load                             # noqa: E402
from profile_check import OUT                                   # noqa: E402

plt.rcParams["lines.scale_dashes"] = False
annot, clean = [(a, c) for nm, a, c in CASES if nm == "TEM 38"][0]
mask, img, _, px = load(annot, clean)
doctor = logic.skeleton_lines(mask)
det, _ = fm.propose(img, px, "38")
pred = lf.ridge_pixels(img, px, "38")
hyb, _ = lf.hybrid(img, px, det, lf.native_points(pred, img.shape))
assert pred.shape == img.shape
C = {k: m["colour"] for k, m in logic.METHODS.items()}

fig = plt.figure(figsize=(10, 10.6), facecolor="#fcfcfb")
ax = fig.add_axes([0, 0, 1, 0.94])
ax.set_axis_off()
ax.imshow(img, cmap="gray", vmin=0, vmax=255)
layer = np.zeros(pred.shape + (4,))
layer[ndi.binary_dilation(pred, np.ones((3, 3)), 2)] = (1, 0.55, 0, 1)
ax.imshow(layer, interpolation="nearest")
for p in det:
    ax.plot(p[:, 0], p[:, 1], color=C["detector"], lw=4.5, solid_capstyle="round")
for p in hyb:
    ax.plot(p[:, 0], p[:, 1], color=C["hybrid"], lw=1.8)
for p in doctor:                                   # on top: dashed, thick, dark edge
    ax.plot(p[:, 0], p[:, 1], color="#0b0b0b", lw=5.5, dashes=(9, 6), dash_capstyle="butt")
    ax.plot(p[:, 0], p[:, 1], color=logic.DOCTOR_COLOUR, lw=3.2, dashes=(9, 6),
            dash_capstyle="butt")
handles = [
    plt.Line2D([], [], color=logic.DOCTOR_COLOUR, lw=3.2, dashes=(9, 6),
               label="Doctor's line: the reference (middle of the painted marking)"),
    plt.Line2D([], [], color=C["detector"], lw=4.5, label="Detector (neural network): F1 0.721"),
    plt.Line2D([], [], color=C["filter"], lw=2.5,
               label="Method (ridge filter, no training): F1 0.215"),
    plt.Line2D([], [], color=C["hybrid"], lw=1.8,
               label="Hybrid: not better than the detector (0 of 5)")]
ax.legend(handles=handles, loc="upper left", fontsize=11, framealpha=0.93, handlelength=3.2)
bar = 2000 / px
ax.plot([80, 80 + bar], [img.shape[0] - 80] * 2, color="white", lw=5)
ax.text(80 + bar / 2, img.shape[0] - 110, "2 µm", color="white", ha="center", fontsize=12)
fig.text(0.01, 0.975, "A fixed filter draws dark lines all over the image; the trained network stays "
         "far closer to the doctor (TEM 38)", fontsize=12.5, va="center")
out = OUT / "app_compare" / "three_lines_TEM38.png"
fig.savefig(out, dpi=170)
print(f"{datetime.now():%H:%M:%S} saved {out}; doctor pieces {len(doctor)}, detector {len(det)}, "
      f"hybrid {len(hyb)}")
