# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Cryo-ET: searching the image for lost vesicles (subject 1.8, prototype on CryoET042)
#
# **Question.** The wall score (`06_cryoet_wall_profile`) only looks along the rings a prediction has, so a vesicle that is
# lost entirely costs nothing. Can we find lost vesicles by searching the image for dark rings without a label?
#
# **Method.**
# 1. Compare every position of the image with a ring template: dark wall, lighter inside and outside, for radii of
#    8 to 20 voxels. The best positions are the **candidates**. This uses the image only.
# 2. Keep the candidates stronger than a cutoff, the same for every prediction.
# 3. For one prediction, count those with a label (**covered**) and those without (**uncovered**).
#    `vesicle recall` = covered / (covered + uncovered).
#
# **How we judge.** Ground truth (GT) is used only to check. The design comes from CryoET042; the other four GT
# tomograms are a check (section 4).
#
# **One change after the first run.** The cutoff was first set per prediction, from the strength of its own vesicles. It
# failed: predictions that lost nothing in CryoET042 got recalls from 0.35 to 0.67, only because their cutoffs differed.
# The shared cutoff replaced it after the results on all five tomograms had been seen. Its value (1.2) is where the
# background ends in CryoET042 (section 2), and section 4 shows that 1.1 and 1.3 give similar results.
#
# Run `06_cryoet_wall_profile` first: section 4 reads its table.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import fft
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from hack.common import io, paths

ROOT = paths.cryoet_root()
OUT = paths.results("lost_vesicles")
WALL_SCORES = paths.results("wall_profile", "wall_profile_scores.csv")
VOL = "CryoET042"
OTHERS = ["CryoET008", "CryoET020", "CryoET024", "CryoET030"]
RADII = np.arange(8, 21)     # template radii in voxels (13 to 32 nm)
SECTORS = 8                  # the template is cut into 8 sectors, to ask for wall all around
MIN_STRENGTH = 0.8           # weaker candidates are not kept
CUTOFF = 1.2                 # ring strength above which a candidate counts as a vesicle
COVERED = 0.2                # a candidate is covered if at least 20 % of its ring has a label
ANGLES = np.linspace(0, 2 * np.pi, 72, endpoint=False)
MUTED = "#666666"
KINDS = {"cut arcs": ("#257de0", "o"), "extra voxels": ("#f47230", "s"),
         "ragged": ("#00b894", "^"), "thinned or lost": (MUTED, "X")}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})


# %% [markdown]
# ## 1. Functions
#
# **Why sectors.** A straight cell membrane matches part of a ring very well. So each template is cut into 8 sectors and
# the ring strength is the average of the weaker ones (ranks 2 to 5 out of 8; the very weakest is dropped, because real
# rings often have one faint side). A strong value needs wall nearly all around.

# %%
def load(path, dtype=bool):
    return np.array(io.read_tiff(path), dtype=dtype)


def normalise(image, sigma=20):
    """Subtract the local mean and divide by the local spread, slice by slice (same as notebook 06)."""
    s = (0, sigma, sigma)
    mean = ndi.gaussian_filter(image, s)
    var = ndi.gaussian_filter(image ** 2, s) - mean ** 2
    return (image - mean) / np.sqrt(np.maximum(var, 1e-12))


def objects(mask, min_size=500):
    """Label the 26-connected components of min_size voxels or more."""
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= min_size
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab]


def ring_strength(z):
    """For every voxel: the strength of the best ring centred there, and its radius.

    Slices are first averaged along Z (sigma 2), because a vesicle keeps nearly the same ring over many slices.
    """
    smooth = ndi.gaussian_filter1d(z, 2, axis=0).astype(np.float32)
    h = 32
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    dist, angle = np.hypot(yy, xx), np.arctan2(yy, xx)
    shape = [fft.next_fast_len(n + 2 * h, real=True) for n in z.shape[1:]]
    spectrum = fft.rfft2(smooth, shape, workers=-1)
    best, radius = np.full(z.shape, -np.inf, np.float32), np.zeros(z.shape, np.float32)
    for r in RADII:
        sectors = []
        for a in range(SECTORS):
            here = np.abs(np.angle(np.exp(1j * (angle - 2 * np.pi * a / SECTORS)))) <= np.pi / SECTORS
            wall = here & (np.abs(dist - r) <= 1.5)
            inner = here & (dist < r - 3) & (dist >= r - 7)
            outer = here & (dist > r + 3) & (dist <= r + 6)
            kernel = (inner / inner.sum() + outer / outer.sum()) / 2 - wall / wall.sum()
            k = fft.rfft2(kernel[::-1, ::-1].astype(np.float32), shape)
            sectors.append(fft.irfft2(spectrum * k, shape, workers=-1)[:, h:h + z.shape[1], h:h + z.shape[2]])
        strength = np.sort(np.stack(sectors), axis=0)[1:5].mean(0)
        better = strength > best
        best[better], radius[better] = strength[better], r
    return best, radius


def find_candidates(z):
    """Local maxima of the ring strength, strongest first, keeping one per vesicle."""
    best, radius = ring_strength(z)
    k, y, x = np.nonzero((best == ndi.maximum_filter(best, (9, 15, 15))) & (best > MIN_STRENGTH))
    kept = []
    for j in np.argsort(-best[k, y, x]):
        c = (k[j], y[j], x[j], radius[k[j], y[j], x[j]], best[k[j], y[j], x[j]])
        if not any(np.hypot(c[1] - b[1], c[2] - b[2]) < 0.8 * max(c[3], b[3]) and abs(c[0] - b[0]) < 14 for b in kept):
            kept.append(c)
    return pd.DataFrame(kept, columns=["z", "y", "x", "radius", "strength"]).astype({"z": int, "y": int, "x": int})


def labelled_share(mask, candidates):
    """For each candidate, the share of its ring that has a label within 3 voxels (slice z and 2 slices around)."""
    share = []
    for c in candidates.itertuples():
        rr = c.radius + np.arange(-3, 4)[None]
        at = [c.y + rr * np.sin(ANGLES)[:, None], c.x + rr * np.cos(ANGLES)[:, None]]
        near = mask[max(c.z - 2, 0):c.z + 3].any(0)
        share.append(ndi.map_coordinates(near.astype(np.uint8), at, order=0).any(1).mean())
    return np.array(share)


def vesicle_recall(strength, covered, cutoff=CUTOFF):
    """Share of the strong rings that have a label."""
    strong = strength >= cutoff
    return (strong & covered).sum() / strong.sum()


def match_gt(gt_objects, candidates):
    """GT vesicle id of each candidate (0 = none): centres within 6 voxels in XY and 10 slices, one to one."""
    boxes = ndi.find_objects(gt_objects)
    centres = np.array([[(s.start + s.stop) / 2 for s in b] for b in boxes])
    ids = np.zeros(len(candidates), int)
    for j, c in enumerate(candidates.itertuples()):
        d = np.hypot(centres[:, 1] - c.y, centres[:, 2] - c.x)
        d[np.abs(centres[:, 0] - c.z) > 10] = np.inf
        if d.min() < 6 and d.argmin() + 1 not in ids:
            ids[j] = d.argmin() + 1
    return ids


def run(vol):
    """Table of the GT and the predictions of one tomogram, its candidates and the normalised image."""
    z = normalise(load(ROOT / "image" / f"{vol}.tiff", np.float32))
    cache = OUT / f"{vol}_rings.csv"      # the search takes about 2 minutes; delete this file to redo it
    if not cache.exists():
        find_candidates(z).to_csv(cache, index=False)
    candidates = pd.read_csv(cache)
    gt = load(ROOT / "sample_groundtruth" / f"{vol}_gt.tiff")
    gt_objects = objects(gt)
    size = np.bincount(gt_objects.ravel())
    candidates["gt id"] = match_gt(gt_objects, candidates)
    masks = {"GT": gt} | {f"{io.pred_id(p):03d}": load(p) for p in io.group_predictions(ROOT / "segmentations")[vol]}
    rows = []
    strength = candidates["strength"].to_numpy()
    for name, mask in masks.items():
        covered = labelled_share(mask, candidates) >= COVERED
        uncovered = (strength >= CUTOFF) & ~covered
        lost = np.bincount(gt_objects[mask], minlength=len(size)) / size < 0.1
        lost[0] = False
        is_lost = lost[candidates["gt id"]]
        candidates[f"uncovered {name}"], candidates[f"lost {name}"] = uncovered, is_lost
        rows.append({"volume": vol, "pred": name, "GT vesicles": len(size) - 1, "lost (GT)": int(lost.sum()),
                     "lost, in candidates": int(is_lost.sum()), "lost, flagged": int((uncovered & is_lost).sum()),
                     "covered": int(((strength >= CUTOFF) & covered).sum()), "uncovered": int(uncovered.sum()),
                     "vesicle recall": vesicle_recall(strength, covered),
                     "recall, cutoff 1.1": vesicle_recall(strength, covered, 1.1),
                     "recall, cutoff 1.3": vesicle_recall(strength, covered, 1.3)})
    candidates.to_csv(OUT / f"{vol}_candidates.csv", index=False)
    return pd.DataFrame(rows), candidates, z


table, candidates, z = run(VOL)
print(table.drop(columns="volume").round(2).to_string(index=False))

# %% [markdown]
# ## 2. Does the search find the vesicles?
#
# Most candidates are weak: noise and pieces of cell membrane, with a count that falls off quickly up to about 1.2. Most
# GT vesicles are stronger. The weak ones cannot be told apart from the background, so they are out of reach.

# %%
found = candidates[candidates["gt id"] > 0]
others = candidates[candidates["gt id"] == 0]
print(f"{len(candidates)} candidates; {len(found)} of {table['GT vesicles'][0]} GT vesicles among them")
lost = candidates[candidates["lost 296"]]
print("vesicles lost by pred 296: rank among all candidates", [int(i) + 1 for i in lost.index],
      "strength", lost["strength"].round(2).tolist())

fig, ax = plt.subplots(figsize=(9, 3.6))
bins = np.arange(0.8, 2.2, 0.05)
ax.hist(others["strength"], bins, color="#cfcfcf", label="no GT vesicle there")
ax.hist(found["strength"], bins, color="#257de0", label="GT vesicle", rwidth=0.85)
ax.axvline(CUTOFF, color="#191919", lw=1, ls="--")
ax.text(CUTOFF + 0.01, 60, "cutoff", color=MUTED)
ax.set(yscale="log", xlabel="ring strength", ylabel="candidates (log scale)", title=f"{VOL}: strength of the candidates")
ax.legend(frameon=False)
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_strength.png", dpi=90); plt.show()

# %% [markdown]
# ## 3. What is flagged for pred 296?
#
# Every strong ring without a label in pred 296, strongest first. "lost" means the GT has a vesicle there. The four
# lost vesicles are all here. The other four look like real closed membranes that the GT leaves out (it was filtered, see
# `docs/ORGANISER_ANSWERS.md`). They are uncovered in every prediction, so they do not change the ranking.

# %%
def gallery(z, flagged, name, path, columns=6, half=32):
    show = flagged.head(18)
    padded = np.pad(ndi.gaussian_filter(z, (2, 1, 1)), ((0, 0), (half, half), (half, half)))
    n_rows = -(-len(show) // columns)
    fig, axes = plt.subplots(n_rows, columns, figsize=(2 * columns, 2.3 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, c) in zip(axes.flat, show.iterrows()):
        ax.imshow(padded[c.z, c.y:c.y + 2 * half, c.x:c.x + 2 * half], cmap="gray", vmin=-1.2, vmax=1)
        ax.set_title(f"{'lost' if c[f'lost {name}'] else 'not in GT'}, {c.strength:.2f}, z{c.z}", fontsize=9)
    plt.tight_layout(); fig.savefig(path, dpi=90); plt.show()


gallery(z, candidates[candidates["uncovered 296"]], "296", OUT / f"{VOL}_296_flagged.png")

# %% [markdown]
# ## 4. The same search on the other four tomograms, and the effect on the ranking
#
# `wall` is the score of notebook 06, with its thickness rule. `wall x recall` multiplies it by the vesicle recall.

# %%
del z
tables = [table] + [run(vol)[0] for vol in OTHERS]
wall = pd.read_csv(WALL_SCORES, dtype={"pred": str})
everything = pd.concat(tables).merge(wall[["volume", "pred", "kind", "Dice", "object F1", "size", "score"]], on=["volume", "pred"])
everything = everything.rename(columns={"score": "wall"})
everything["wall x recall"] = everything["wall"] * everything["vesicle recall"]
for t in ("1.1", "1.3"):
    everything[f"wall x recall, {t}"] = everything["wall"] * everything[f"recall, cutoff {t}"]
everything.to_csv(OUT / "lost_vesicle_scores.csv", index=False)
print(everything.round(3).to_string(index=False))

# %%
preds = everything[everything.pred != "GT"]
MEASURES = ["wall", "vesicle recall", "wall x recall", "wall x recall, 1.1", "wall x recall, 1.3"]
summary = []
for vol, d in preds.groupby("volume", sort=False):
    gt_row = everything.query("volume == @vol and pred == 'GT'").iloc[0]
    for m in MEASURES:
        best = d.loc[d[m].idxmax()]
        summary.append({"measure": m, "volume": vol, "rho lost": spearmanr(d[m], d["lost (GT)"])[0],
                        "rho Dice": spearmanr(d[m], d["Dice"])[0], "rho F1": spearmanr(d[m], d["object F1"])[0],
                        "rho size": spearmanr(d[m], d["size"])[0],
                        "GT highest": gt_row[m] > d[m].max(),
                        "best by Dice": best["Dice"] == d["Dice"].max(), "best by F1": best["object F1"] == d["object F1"].max()})
summary = pd.DataFrame(summary)
for c in ["rho lost", "rho Dice", "rho F1"]:
    print(c); print(summary.pivot(index="volume", columns="measure", values=c)[MEASURES].round(2).to_string(), "\n")
print(summary.groupby("measure").agg({c: "mean" if c.startswith("rho") else "sum" for c in summary.columns[2:]}).round(2).to_string())
totals = preds[["lost (GT)", "lost, in candidates", "lost, flagged"]].sum()
print("\nlost vesicles, summed over the 40 predictions:", totals.to_dict())

# %% [markdown]
# ## 5. What we learn
#
# **The search works.** In CryoET042 all four vesicles lost by pred 296 are flagged, among only eight flags. The other
# four look like real rings that the GT leaves out. So the flags are also useful as a list for a person to review.
#
# **The recall measures what it should.** Its correlation with the true number of lost vesicles is -0.84 to -1.00 in all
# five tomograms, and cutoffs of 1.1 to 1.3 lead to similar rankings.
#
# **The effect on the ranking is small.** The mean correlation with Dice goes from 0.54 to 0.62, better in 4 of 5
# tomograms and worse in CryoET020. With object F1 it does not really change (0.40 to 0.42). The GT now scores highest
# in all five tomograms instead of four, but the best prediction is not picked more often.
#
# **Limits.**
# - Only 31 of the 74 lost vesicles are flagged. 18 give no candidate at all, and 25 are weaker than the cutoff. Many of
#   these are small or partial objects that do not stand out from the background.
# - Losing a strong vesicle costs too much. CryoET042 has only 15 strong GT vesicles out of 25, so losing four takes 27 %
#   off the score. Pred 296 drops near the bottom, although its Dice and object F1 are among the best.
# - The score now follows the size of the prediction more (0.61, it was 0.16). Size itself ranks badly (0.15 with
#   Dice), so it is not the source of the gain, but it is a warning for data where big predictions are bad.
# - The shared cutoff was chosen after seeing all five tomograms, and with 8 predictions each the correlations are noisy.
