# %% [markdown]
# # 1.25 Missing atoms in WSe2 from few pixels: when it works and when it fails
# Pixels are fixed in advance and are the same for every method. How many are needed, and must the image be rebuilt before looking for defects?
#
# This notebook runs on a fresh copy of the folder: the first cell downloads two test images (about 2 MB, EMSeek data set, Apache 2.0). It needs NumPy, SciPy, Pillow and Matplotlib, no graphics card, and takes about a minute.
# What the two networks reported is read from `results/found.npz`; the crystal fit, the linear filling and the aimed beam are run here.
# %%
import json, time, numpy as np, matplotlib.pyplot as plt
from crystal import fetch, load, mask, split, N
from direct import detect, match
from evaluate import PAR, fill, FULL
import scan, figure_fixed as ff
T = json.load(open("results/same_pixels.json")); Z = np.load("results/found.npz"); row = lambda k, f: next(r for r in T if r["method"] == k and r["pixels"] == f)
test = split()[2]; i = int(test[0]); worst = int(max(test, key=lambda k: len(Z[f"not_selenium/{k}"]))); fetch(i, worst); print("example: first test image,", i, "| failure: test image with most defects that are not selenium,", worst)
# %% [markdown]
# ## The answer, 30 test images
# Precision: share of the reports that are right. Recall: share of the marked defects that are found. F1 joins the two (1 is perfect).
# %%
print(f"{'pixels':>6s}  {'method':20s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'position':>9s} {'time':>8s}")
for f in (.02, .05, .1, .25, .35, .5, .7, 1.):
    for k in ff.STYLE:
        if f < 1 or k.startswith("direct"): r = row(k, f); print(f"{100*f:4.0f} %  {k:20s} {r['precision']:9.2f} {r['recall']:7.2f} {r['f1']:6.3f} {r['position_error_pm']:6.0f} pm {r['seconds']:6.1f} s")
# %% [markdown]
# ## Success and partial failure: the same image at 10, 25 and 50 %
# Green ring: right. Red ring: invented. Yellow cross: missed. The picture under the rings is the full image, smoothed, for the eye only. Window: centre of the image.
# %%
o = (N - ff.W) // 2; fig, ax = plt.subplots(2, 3, figsize=(15, 10.6))
for a, f in zip(ax.T, (.1, .25, .5)):
    for b, k in zip(a, ("direct, network", "rebuilt by network")): ff.show(b, i, k, f, o, o, f"{100*f:.0f} % of the pixels: {k}")
plt.tight_layout(); plt.show()
# %% [markdown]
# ## Run it here: crystal fit at 25 %, without and with linear filling
# The decision limits were chosen on 20 other images. The numbers must agree with those saved in `results/found.npz`.
# %%
I, marks = load(i); M = mask(i, .25)
for k, J, K in (("direct, crystal fit", I, M), ("rebuilt linearly", None, FULL)):
    t = time.time(); J = fill(I, M, "linear") if J is None else J; x, _, _, l, _ = detect(J, K, PAR); x = x[l >= row(k, .25)["limit"]]; hit = (match(x, marks) >= 0).sum(); s = Z[f"{k}/0.25/{i}"] / 8; print(f"{k:20s} {len(x)} reported, {hit} right, {len(marks) - hit} missed, {time.time() - t:.1f} s; saved run: {len(s)} reported, {(match(s, marks) >= 0).sum()} right")
# %% [markdown]
# ## Failure 1: missing atoms that are not selenium
# The crystal fit only asks "is one selenium missing?". About 3 % of the marked defects are not on selenium sites, mostly missing tungsten (squares). It cannot report them, even on the full image. Sometimes it reports a healthy selenium beside the hole instead.
# The network was trained on marks of both kinds and does find them when enough pixels are measured.
# %%
r0, c0, near = ff.window(worst); fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
for a, (k, f) in zip(ax, (("direct, crystal fit", 1.), ("direct, network", 1.), ("direct, network", .25))): ff.show(a, worst, k, f, r0, c0, f"{k}, {100*f:.0f} % of the pixels"); a.scatter(near[:, 1], near[:, 0], s=520, marker="s", fc="none", ec=ff.YELLOW, lw=1.6)
plt.tight_layout(); plt.show()
for k in ("direct, network", "direct, crystal fit"): print(f"{k:20s}", " | ".join(f"{100*f:.0f} %: {row(k, f)['not_selenium_found']} of {row(k, f)['not_selenium']}" for f in (.1, .25, .5, 1.)))
# %% [markdown]
# ## Failure 2: too few pixels
# Below about 10 % of the pixels most reports are wrong, for every method. At 2 %:
# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 5.6)); [ff.show(a, i, k, .02, o, o, f"2 %: {k}") for a, k in zip(ax, ("direct, network", "rebuilt by network"))]; plt.tight_layout(); plt.show()
# %% [markdown]
# ## A further step, not part of the question: the beam chooses its pixels
# 1 % random pixels give the lattice; then the beam visits only selenium sites, and leaves each as soon as the answer is clear. This is another experiment: it needs a microscope that can jump to any point, and it has only been simulated on stored images.
# The dose on the selenium is larger than the share of all electrons, and depends on the assumed width of the beam.
# %%
t = time.time(); r = scan.two_pass(I, 0); x = r["x"][r["l"] >= -5.8]; hit = (match(x, marks) >= 0).sum(); print(f"{100*r['share']:.1f} % of the electrons: {len(x)} reported, {hit} right, {len(marks) - hit} missed ({time.time() - t:.0f} s)")
for q in json.load(open("results/beam_width.json"))[:1]: print("dose on a selenium site, mean of 30 images, % of a full scan:", ", ".join(f"{100*v:.0f} % with a beam {w} pm wide" for w, v in q["dose_on_selenium"].items()))
