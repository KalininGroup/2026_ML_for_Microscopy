"""Figure: which detail in the Nanosurf silicon scans is real. Run from the repo root, isolated (untrusted data):
conda run -n microhack python -I results/track_q/repeat_figure.py <data folder> <repeat_pairs.json> <out.png>"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from copilot.quality import nhf
from copilot.quality.repeat import EDGES_NM, align, combine

INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
A, B = "Diana_B_5", "Diana_C_6"
data, pairs = Path(sys.argv[1]), json.load(open(sys.argv[2]))
a, b = (nhf.load_nhf(data / f"{n}.nhf") for n in (A, B))
F = a["height_trace"]
y, x = np.mgrid[:F.shape[0], :F.shape[1]]
G = np.c_[np.ones(F.size), x.ravel(), y.ravel()]
raw = F - (G @ np.linalg.lstsq(G, F.ravel(), rcond=None)[0]).reshape(F.shape)
ca, cb = combine(a["height_trace"], a["height_retrace"]), combine(b["height_trace"], b["height_retrace"])
cut, warp, _ = align(ca, cb, 2.0)
one, two, raw = cut(ca), warp(cb), cut(raw)


def band(im, hi, lo):
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None]) / 2.0
    return np.real(np.fft.ifft2(np.fft.fft2(im) * ((k >= 1 / hi) & (k < 1 / lo))))


plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
fig, ax = plt.subplots(2, 3, figsize=(13, 9.2), constrained_layout=True)
v = slice(190, 265)
panels = [(ax[0, 0], raw, f"Scan 1 as recorded (forward), {A}\n", 1.0),
          (ax[0, 1], one, "Scan 1 cleaned: lines levelled,\nlag undone, both passes combined", 0.6),
          (ax[0, 2], two, f"Scan 2, independent repeat of the spot,\nsame cleaning, {B}", 0.6),
          (ax[1, 0], band(one, 5.0, 4.2), "Scan 1, only the finest detail (4.2-5 nm):\nabout half of it is noise", 0.06),
          (ax[1, 1], band(two, 5.0, 4.2), "Scan 2, only the finest detail (4.2-5 nm)\n", 0.06)]
for p, im, title, lim in panels:
    z = im[v, v] - np.median(im[v, v])
    p.imshow(z, cmap="gray", vmin=-lim, vmax=lim, extent=(0, 150, 0, 150), origin="lower")
    p.set_title(title, loc="left", fontsize=10.5)
    p.set_xlabel(f"nm (grey scale -{lim:g} to +{lim:g} nm)")
p = ax[1, 2]
size = np.sqrt(np.array(EDGES_NM[:-1]) * np.array(EDGES_NM[1:]))
good = [q for q in pairs["pairs"] if q["res"] < 1]
m, q = (np.array([r[k] for r in good]) for k in ("meas", "pred"))
null = np.array(pairs["null"])
p.fill_between(size, null.min(0), null.max(0), color="#d9d9d9", lw=0)
p.fill_between(size, *np.percentile(m, [10, 90], axis=0), color=BLUE, alpha=0.18, lw=0)
p.plot(size, np.median(m, 0), color=BLUE, lw=2, marker="o", ms=5, label=f"measured, {len(good)} pairs (band 10-90 %)")
p.plot(size, np.median(q, 0), color=ORANGE, lw=2, ls="--", label="predicted from a single scan")
p.axhline(0.5, color=GREY, lw=0.8, ls=":")
p.text(120, 0.52, "half real, half noise", color=GREY, fontsize=9)
p.text(120, -0.14, f"grey: scans of different spots ({len(null)} pairs)", color=GREY, fontsize=9)
p.set(xscale="log", xlim=(130, 4.2), ylim=(-0.2, 1.05), xlabel="detail size, nm (finer to the right)", ylabel="agreement (1 = identical)")
p.set_xticks([100, 50, 20, 10, 5], ["100", "50", "20", "10", "5"])
p.minorticks_off()
p.spines[["top", "right"]].set_visible(False)
p.legend(loc="lower left", bbox_to_anchor=(0, 0.28), frameon=False, fontsize=9)
p.set_title("Agreement of two independent scans:\nwhat returns is not noise", loc="left", fontsize=10.5)
fig.savefig(sys.argv[3], dpi=130, bbox_inches="tight", pad_inches=0.15)