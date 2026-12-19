"""1.8 lamella: pick the proofread segmentation among 4 candidates WITHOUT key.csv, then score against key.csv.
Heuristics are fixed up front; key.csv is read only in the scoring block at the end.
Usage: python -I lamella_baseline.py <dir with data.csv key.csv data/>"""
import sys, time, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
R = sys.argv[1].rstrip("/") + "/"
t0 = time.time()
d = pd.read_csv(R + "data.csv")
S = list("ABCD")

def boundary(lb):
    b = np.zeros(lb.shape, bool)
    b[:, 1:] |= lb[:, 1:] != lb[:, :-1]; b[1:, :] |= lb[1:, :] != lb[:-1, :]
    return b

def scores(img, labs):
    """Return {heuristic: {slot: score}}; the pick is always argmax."""
    g = ndi.gaussian_filter(img.astype(np.float32), 1.5)
    grad = np.hypot(ndi.sobel(g, 0), ndi.sobel(g, 1))
    out = {h: {} for h in H}
    for s, lb in labs.items():
        others = [o for t, o in labs.items() if t != s]
        agree = float(np.mean([(lb == o).mean() for o in others]))
        b = boundary(lb)
        ncomp = sum(ndi.label(lb == c)[1] for c in np.unique(lb) if c != 0)
        var = sum(float(img[lb == c].var()) * (lb == c).mean() for c in np.unique(lb))
        out["consensus_max"][s] = agree
        out["consensus_min"][s] = -agree
        out["edge_align_max"][s] = float(grad[b].mean()) if b.any() else 0.0
        out["fewest_components"][s] = -ncomp
        out["shortest_boundary"][s] = -int(b.sum())
        out["class_intensity_homog"][s] = -var
    return out

H = ["consensus_max", "consensus_min", "edge_align_max", "fewest_components", "shortest_boundary", "class_intensity_homog"]
picks = {h: [] for h in H}; nslots = []
for _, r in d.iterrows():
    img = tifffile.imread(R + r["image"])
    labs = {s: tifffile.imread(R + r["label_" + s]) for s in S if isinstance(r["label_" + s], str)}
    nslots.append(len(labs))
    sc = scores(img, labs)
    for h in H:
        picks[h].append(max(sorted(sc[h]), key=lambda s: sc[h][s]))
pd.DataFrame({"image_id": d.image_id, **picks}).to_csv(R + "../lamella_picks.csv", index=False)
t_pick = time.time() - t0

# ---- scoring: the only place key.csv is used ----
k = pd.read_csv(R + "key.csv").set_index("image_id").loc[d.image_id]
truth = k[S].apply(lambda row: [s for s in S if row[s] == "proofread"][0], axis=1).values
n = len(d); chance = float(np.mean([1 / m for m in nslots]))
print(f"images {n}  candidates/image {sorted(set(nslots))}  chance_rate {chance:.3f}")
correct = {h: np.array(picks[h]) == truth for h in H}
for h in H:
    a = correct[h].mean(); se = (a * (1 - a) / n) ** 0.5
    picked = pd.Series([k.iloc[i][p] for i, p in enumerate(picks[h])]).value_counts().to_dict()
    print(f"{h:24s} acc {a:.3f} ({int(correct[h].sum())}/{n})  95%CI +-{1.96*se:.3f}  picks {picked}")
# honest selection: choose best heuristic on one half, report it on the other half
idx = np.arange(n); folds = [idx % 2 == 0, idx % 2 == 1]
accs = []
for a, b in ((0, 1), (1, 0)):
    best = max(H, key=lambda h: correct[h][folds[a]].mean())
    accs.append(correct[best][folds[b]].mean()); print(f"select on fold {a} -> {best}; held-out fold {b} acc {accs[-1]:.3f} (n={int(folds[b].sum())})")
print(f"held-out selected-heuristic accuracy (mean of 2 folds) {np.mean(accs):.3f} vs chance {chance:.3f}")
print(f"wall_s pick {t_pick:.1f} total {time.time() - t0:.1f}")
