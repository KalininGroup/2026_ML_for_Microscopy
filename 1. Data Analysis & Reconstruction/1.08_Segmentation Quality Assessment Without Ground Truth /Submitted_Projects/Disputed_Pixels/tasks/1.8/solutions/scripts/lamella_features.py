"""1.8 lamella: label-free per-candidate features (key.csv is NEVER read here).
Writes <dir>/../lamella_features.csv with one row per (image_id, slot).
Usage: python -I lamella_features.py <dir with data.csv data/> [workers]"""
import sys, time, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
from scipy import ndimage as ndi

R = sys.argv[1].rstrip("/") + "/"
S = list("ABCD")
NC = 5


def boundary(lb):
    b = np.zeros(lb.shape, bool)
    b[:, 1:] |= lb[:, 1:] != lb[:, :-1]
    b[1:, :] |= lb[1:, :] != lb[:-1, :]
    return b


def norm_img(img):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def mode_filter(lb, size):
    """Majority label in a size x size window (one-hot box filter + argmax)."""
    acc = np.stack([ndi.uniform_filter((lb == c).astype(np.float32), size) for c in range(NC)])
    return acc.argmax(0).astype(lb.dtype)


def candidate_features(img, g, grad, lb, others, votes):
    f = {}
    # consensus with the other candidates
    ag = [(lb == o).mean() for o in others]
    f["agree_mean"], f["agree_max"], f["agree_min"] = np.mean(ag), np.max(ag), np.min(ag)
    others_same = np.all([others[0] == o for o in others[1:]], axis=0)
    dissent = others_same & (lb != others[0])
    f["unique_dissent_frac"] = dissent.mean()
    f["unique_dissent_ncomp"] = ndi.label(dissent)[1]
    own_votes = np.take_along_axis(votes, lb[None].astype(np.int64), 0)[0]  # how many of the 4 share my label
    f["vote_support_mean"] = own_votes.mean()
    f["minority_frac"] = (own_votes <= 2).mean()
    # topology
    ncomp = small = holes = 0
    for c in range(1, NC):
        m = lb == c
        if not m.any():
            continue
        lab, n = ndi.label(m)
        ncomp += n
        sizes = np.bincount(lab.ravel())[1:]
        small += int((sizes < 200).sum())
        filled = ndi.binary_fill_holes(m)
        holes += ndi.label(filled & ~m)[1]
    f["ncomp"], f["n_small_comp"], f["n_holes"] = ncomp, small, holes
    f["n_classes"] = len(np.unique(lb))
    # boundary geometry
    b = boundary(lb)
    blen = int(b.sum())
    f["boundary_len"] = blen
    for size in (5, 15):
        sm = mode_filter(lb, size)
        f[f"mode{size}_changed"] = (sm != lb).mean()
        f[f"rough{size}"] = blen / max(int(boundary(sm).sum()), 1)
    # image evidence
    var = 0.0
    means = {}
    for c in range(NC):
        m = lb == c
        if m.any():
            var += float(img[m].var()) * m.mean()
            means[c] = float(g[m].mean())
    f["class_var"] = var
    f["edge_grad_mean"] = float(grad[b].mean()) if blen else 0.0
    # contrast across each boundary: |mean inside - mean outside| in a 3-px band, weighted
    fisher = 0.0
    tot = 0
    for c in means:
        m = lb == c
        inner = m & ~ndi.binary_erosion(m, iterations=3)
        outer = ndi.binary_dilation(m, iterations=3) & ~m
        if inner.sum() > 20 and outer.sum() > 20:
            a, o = g[inner], g[outer]
            fisher += (a.mean() - o.mean()) ** 2 / (a.var() + o.var() + 1e-6) * inner.sum()
            tot += inner.sum()
    f["band_fisher"] = fisher / max(tot, 1)
    # edge alignment: mean distance from label boundary to nearest strong image edge
    strong = grad > np.percentile(grad, 90)
    dt = ndi.distance_transform_edt(~strong)
    f["edge_dist_mean"] = float(dt[b].mean()) if blen else 0.0
    # region-level grey variance on dissent pixels (do my unique pixels look like my class?)
    for c in range(NC):
        f[f"area_{c}"] = float((lb == c).mean())
    return f


def per_image(row):
    img = norm_img(tifffile.imread(R + row["image"]))
    g = ndi.gaussian_filter(img, 1.5)
    grad = np.hypot(ndi.sobel(g, 0), ndi.sobel(g, 1))
    labs = {s: tifffile.imread(R + row["label_" + s]) for s in S if isinstance(row["label_" + s], str)}
    votes = np.stack([sum((l == c).astype(np.uint8) for l in labs.values()) for c in range(NC)])
    out = []
    for s, lb in labs.items():
        others = [o for t, o in labs.items() if t != s]
        f = candidate_features(img, g, grad, lb, others, votes)
        out.append({"image_id": row["image_id"], "slot": s, "batch": row["image"].split("/")[2], **f})
    return out


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_csv(R + "data.csv")
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
        rows = [r for res in p.map(per_image, [r for _, r in d.iterrows()]) for r in res]
    pd.DataFrame(rows).to_csv(R + "../lamella_features.csv", index=False)
    print(f"rows {len(rows)} wall_s {time.time() - t0:.1f}")
