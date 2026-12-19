"""Figure and numbers of the runs that focus by the picture.

    python figure_image.py runs/image_seed11.json        # prints the table; writes result_image.png
"""
import json
import re
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = json.load(open(sys.argv[1]))
seed = re.search(r"seed(\d+)", sys.argv[1]).group(1)
rows += json.load(open("runs/rival_seed%s.json" % seed))       # the rival added later, from the same start commands
NAMES = {"picture": "by the picture", "picture, height not corrected": "by the picture,\nheight not corrected",
         "label": "by the printed\nnumber", "least contrast": "least contrast,\nthen a blind turn",
         "most contrast": "most contrast", "no action": "no action"}
for m in NAMES:
    s = [r for r in rows if r["method"] == m]
    lab = [r.get("label") for r in s]
    e = np.array([abs(v + 60) for v in lab if v is not None])
    print("%-30s ended within 20 nm %d, simulator passed %d of %d | off -60 nm: median %.1f, largest %.1f | labels %s | looks %s | median %s s | broke %d" % (
        m, int((e <= 20).sum()), sum(r["passed"] for r in s), len(s), np.median(e), e.max(), lab, [len(r.get("looks", [])) for r in s],
        np.median([r["seconds"] for r in s if "seconds" in r]), sum("error" in r for r in s)))
print("starts", [r.get("start_label") for r in rows if r["method"] == "picture"])
ok = [r for r in rows if r.get("seen_after") is not None and r.get("label") is not None and abs(r["label"]) <= 150]
px = np.median([r["nm_per_px"] for r in ok])
print("scale bar misread in:", [(r["start_no"], r["method"], round(r["nm_per_px"] / px, 1)) for r in rows if abs(r["nm_per_px"] / px - 1) > 0.03])
ok = [r for r in ok if abs(r["nm_per_px"] / px - 1) < 0.03]
d = np.array([r["seen_after"] - r["label"] for r in ok])
print("new pictures within 150 nm: picture - label = %.1f nm, sd %.1f, range %.1f to %.1f, n %d" % (d.mean(), d.std(ddof=1), d.min(), d.max(), len(d)))

fig = plt.figure(figsize=(12, 7.8))
gs = fig.add_gridspec(2, 12, height_ratios=[1, 1.15], hspace=0.22, wspace=0.6)
first = [r for r in rows if r["start_no"] == 0]
shown = [("no action", "no_action"), ("picture", "picture"), ("picture, height not corrected", "picture_raw"), ("most contrast", "most_contrast")]
title = {"no action": "start", "picture": "our program", "picture, height not corrected": "height not corrected", "most contrast": "most contrast"}
for i, (m, f) in enumerate(shown):
    ax = fig.add_subplot(gs[0, 3 * i:3 * i + 3])
    r = next(r for r in first if r["method"] == m)
    ax.imshow(cv2.imread("runs/final_%s_0_%s.png" % (seed, f))[:, :, ::-1])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("%s: \nlabel %+.0f nm, %s" % (title[m], r["label"], "inside the goal" if abs(r["label"] + 60) <= 20 else "outside the goal"), fontsize=10)

ax = fig.add_subplot(gs[1, :5])
sw = json.load(open("runs/sweeps.json"))
for (name, s), c, mk in zip([x for x in sw.items() if "far" not in x[0]], ("C0", "C1", "C2"), "osv"):
    a = np.array(s["rows"]); a = a[abs(a[:, 0]) <= 150]
    ax.plot(a[:, 0], a[:, 1], mk, color=c, ms=5, label=name)
x = np.array([-150, 150])
ax.plot(x, x - 24, "k-", lw=0.8, label="label - 24 nm (height of the particle)")
ax.plot(x, x, "k:", lw=0.8, label="equal")
ax.axvspan(-80, -40, color="C2", alpha=0.15)
ax.text(-60, 125, "accepted\nby the lab", ha="center", va="top", fontsize=8)
ax.set_xlabel("focus label of the simulator (nm)"); ax.set_ylabel("defocus judged from the picture (nm)")
ax.legend(fontsize=8, loc="lower right"); ax.set_title("Before the runs: the picture carries the focus", fontsize=10)

ax = fig.add_subplot(gs[1, 7:])
for i, m in enumerate(NAMES):
    for r in rows:
        if r["method"] == m and r.get("label") is not None:
            ax.plot(r["label"], -i + 0.05 * (r["start_no"] - 4.5), "o" if abs(r["label"] + 60) <= 20 else "x", color="C2" if abs(r["label"] + 60) <= 20 else "C3", ms=6)
ax.axvspan(-80, -40, color="C2", alpha=0.15)
ax.set_xscale("symlog", linthresh=100); ax.set_xticks([-500, -100, -60, 0, 100, 500]); ax.set_xticklabels(["-500", "-100", "-60", "0", "100", "500"])
ax.set_yticks([-i for i in range(len(NAMES))]); ax.set_yticklabels(NAMES.values(), fontsize=9)
ax.set_ylim(-len(NAMES) + 0.5, 0.5)
ax.set_xlabel("focus label at the end (nm)")
ax.set_title("%d new random starts. o ended inside, x outside" % len(first and {r["start_no"] for r in rows}), fontsize=10)
fig.savefig("result_image.png", dpi=110, bbox_inches="tight")
