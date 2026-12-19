# The summary's method figure: (a, b) a Ronchigram from a point source and from a 2 A source, (c) the joint fit's
# phase error per gradient step on one random film, (d) one detector pixel's bright-field image at 0 and 2 A.
# Images are the demo's precomputed frames (demo/frames.json); (c) is exp48 run with FIG set (one draw, E0 0).
import base64, io, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

FR = {f["src"]: f for f in json.load(open("demo/frames.json"))}
img = lambda s: np.asarray(Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1]))).convert("L"), float)
Z = np.load("align/results/fig_method_film.npz")

fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.75), dpi=200, gridspec_kw=dict(width_ratios=[1, 1, 1.35, 1, 1]))
for a, s, t in ((ax[0], 0, "a  Ronchigram, point source"), (ax[1], 2, "b  same film, 2 Å source")):
    a.imshow(img(FR[s]["ronch"]), cmap="gray"); a.set_title(t, fontsize=7, loc="left")
E = Z["E"]
ax[2].plot(np.arange(len(E)) * 50, E, "-o", color="#f47230", ms=3, lw=1.5)
ax[2].set_title("c  joint fit, one random film", fontsize=7, loc="left")
ax[2].set_xlabel("gradient step", fontsize=6.5); ax[2].set_ylabel("phase error E", fontsize=6.5)
ax[2].tick_params(labelsize=6); ax[2].spines[["top", "right"]].set_visible(False)
ax[2].annotate(f"{E[0]:.2f} → {E[-1]:.2f}", (len(E) * 25, E[0] * 0.75), fontsize=6.5)
for a, s, t in ((ax[3], 0, "d  one pixel's image, 0 Å"), (ax[4], 2, "e  same pixel, 2 Å")):
    g = np.asarray(Image.open(io.BytesIO(base64.b64decode(FR[s]["pair"].split(",", 1)[1]))).convert("RGB"))[..., 1]
    a.imshow(g, cmap="gray"); a.set_title(t, fontsize=7, loc="left")
    for x, y in ((0.33, 0.36), (0.71, 0.72)):  # same two features in both panels: blurred, not moved
        a.plot(x * g.shape[1], y * g.shape[0], "+", color="w", ms=8, mew=1)
for a in (ax[0], ax[1], ax[3], ax[4]):
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig("packaging/fig_method.png")
