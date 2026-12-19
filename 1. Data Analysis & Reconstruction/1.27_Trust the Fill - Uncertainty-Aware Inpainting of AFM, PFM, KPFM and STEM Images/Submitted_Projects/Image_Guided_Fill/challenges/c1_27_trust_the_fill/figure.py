"""The figure of the README. Rows 1-3: the first practice hole of that kind (not chosen by result). Rows 4-5 are failures: the first stopped
scan of topography, and the hole with the lowest coverage of all 756. Below: error and coverage of every method."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import *
from learn import Practice

ims = load(); p = Practice(ims); J = json.load(open(f"{OUT}/practice_rows.json"))
rows = [r for r in J["rows"] if r[0] in ("gp", "network")] + json.load(open(f"{OUT}/baselines_tuned.json")) + json.load(open(f"{OUT}/weighted_average.json"))
use = np.isin(p.host, ["lakes", "blobs", "random_lines"])
worst = min((r for r in rows if r[0] == "gp"), key=lambda r: r[4]["cov90"]); print("lowest coverage:", worst[1:4], round(worst[4]["cov90"], 3))
first = lambda d, k: np.flatnonzero(use & (p.set == d) & (p.kind == k))[0]
same = np.flatnonzero(use & (p.id == worst[3]) & (p.kind == worst[1]))
cov = dict(zip(np.flatnonzero(use), [r[4]["cov90"] for r in rows if r[0] == "gp"]))      # evaluate.py keeps the order of the holes
pick = [(first("pfm_amplitude", "scan_lines"), "PFM\nskipped lines"), (first("stem", "lakes"), "STEM\nlakes"), (first("topography", "lakes"), "topography\nlakes"),
        (first("topography", "cutoff"), "FAILS: the fill\ntopography\nstopped scan"), (min(same, key=cov.get), "FAILS: the std\nSTEM\nstopped scan")]
fig = plt.figure(figsize=(13, 15.5)); gs = fig.add_gridspec(6, 6, height_ratios=[1] * 5 + [1.25], hspace=.16, wspace=.05)
for r, (i, name) in enumerate(pick):
    mu, sd = p.gm[i], p.gs[i] * J["factor"][f"gp/{p.kind[i]}"]
    miss, x = p.miss[i], p.x[i]; t = (x - p.c[i]) / p.s[i]; tv = (total_variation(x, miss) - p.c[i]) / p.s[i]
    s = p.score[i]; lo, hi = np.nanpercentile(t, [1, 99]); top = np.percentile(np.abs(t - mu)[s], 99)
    for c, (im, title) in enumerate([(np.where(miss, np.nan, t), "given"), (t, "truth"), (np.where(miss, tv, t), "total variation"), (np.where(miss, mu, t), "Gaussian process"),
                                     (np.where(s, np.abs(t - mu), np.nan), "|error|"), (np.where(s, sd, np.nan), "stated std")]):
        a = fig.add_subplot(gs[r, c]); cm = plt.get_cmap("gray" if c < 4 else "magma").copy(); cm.set_bad("#2b8cbe" if c < 4 else "#e8e8e8")
        a.imshow(im, cmap=cm, vmin=lo if c < 4 else 0, vmax=hi if c < 4 else top, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(title, fontsize=13)
        if c == 0: a.set_ylabel(name, fontsize=12, color="#b5303c" if "FAILS" in name else "k")
        if c == 5: a.set_xlabel(f"{100 * cov[i]:.0f} % inside the 90 % interval", fontsize=10)
M = [("biharmonic, tuned", "#9a9a9a", "biharmonic, tuned"), ("total var., tuned", "#d08c2f", "total variation, tuned"), ("weighted average", "#5a9e6f", "distance-weighted average"), ("gp", "#3b7dbd", "Gaussian process (GP)"), ("network", "#b5303c", "network on GP")]
val = lambda n, k, q: np.mean([np.mean([x[4][q] for x in rows if x[0] == n and x[1] == k and x[2] == d]) for d in SETS])
label = ["skipped\nlines", "thin\nlines", "lakes", "small\nholes", "dropped\npixels", "stopped\nscan"]
for c, (q, name) in enumerate([("crps", "CRPS / data range (lower is better, log scale)"), ("cov90", "truth inside the 90 % interval")]):
    a = fig.add_subplot(gs[5, 3 * c:3 * c + 3]); b = a.get_position(); a.set_position([b.x0 + .03 * c, b.y0 - .02, b.width - .03, b.height - .02])
    for j, (n, col, lab) in enumerate(M): a.bar(np.arange(6) + .16 * j - .32, [val(n, k, q) for k in KINDS], .15, color=col, label=lab)
    a.set_xticks(range(6), label, fontsize=11); a.set_title(name, fontsize=13); a.spines[["top", "right"]].set_visible(False)
    if q == "crps": a.set_yscale("log"); a.legend(frameon=False, fontsize=10, loc="upper left")
    else:
        a.axhline(.9, color="k", lw=1, ls="--"); a.set_ylim(.4, 1)
        for j, k in enumerate(KINDS):      # spread of the single holes, Gaussian process only
            v = np.percentile([x[4][q] for x in rows if x[0] == "gp" and x[1] == k], [10, 90]); a.plot([j + .16] * 2, v, color="k", lw=1.5)
plt.savefig("fig.png", dpi=75, bbox_inches="tight", metadata={"Software": None})
