"""All 40 Nanosurf silicon scans (forward pass), one row per probe name, in time order, with Q."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, afmq
d = np.load("data/silicon.npz"); m = json.loads(str(d["meta"]))
def level(z):
    y, x = np.mgrid[:z.shape[0], :z.shape[1]]; A = np.c_[x.ravel(), y.ravel(), np.ones(z.size)]
    z = z - (A @ np.linalg.lstsq(A, z.ravel(), rcond=None)[0]).reshape(z.shape); return z - np.median(z, 1, keepdims=True)
rows = [("Albert", 0), ("Bob", 0), ("Bob", 8), ("Clara", 0), ("Diana", 0)]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "savefig.dpi": 160})
fig, ax = plt.subplots(5, 8, figsize=(16, 10.6)); fig.subplots_adjust(left=.07, right=.995, top=.9, bottom=.02, wspace=.06, hspace=.28)
for r, (p, o) in enumerate(rows):
    I = sorted([i for i in range(40) if m[i]["name"].startswith(p)], key=lambda i: m[i]["created"])[o:o + 8]
    for c, i in enumerate(I):
        z = level(d["topo_for"][i].astype(float)); q = afmq.score(d["topo_for"][i], d["topo_bac"][i], 1000)["Q"]; lo, hi = np.percentile(z, [1, 99])
        a = ax[r, c]; a.imshow(z, cmap="gray", vmin=lo, vmax=hi); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{m[i]['name']}   Q {q:.2f}", fontsize=10)
        if r == 0 and c == 0: a.plot([30, 230], [470, 470], "w-", lw=3); a.text(130, 450, "200 nm", color="w", ha="center", fontsize=9)
    ax[r, 0].set_ylabel(p if o == 0 else "Bob (cont.)", fontsize=13, fontweight="bold")
fig.suptitle("Nanosurf's dataset: 40 real silicon scans, forward pass, in the order they were measured", fontsize=15, fontweight="bold", y=.985)
fig.text(.5, .935, "Each 1 µm × 1 µm, 500 × 500 pixels, 2 lines/s, measured 7 to 14 Nov 2025. Names from the file names (one probe each). Grey scale per image, about 0.8 to 1 nm from dark to light.", ha="center", fontsize=11)
fig.savefig("figures/0_nanosurf_dataset.png")
print([round(float(np.subtract(*np.percentile(level(d['topo_for'][i].astype(float)), [99, 1]))), 2) for i in range(0, 40, 5)])
