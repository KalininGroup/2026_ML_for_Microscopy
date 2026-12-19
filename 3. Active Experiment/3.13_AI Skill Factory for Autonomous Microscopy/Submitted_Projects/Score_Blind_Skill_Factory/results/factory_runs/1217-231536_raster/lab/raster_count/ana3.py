"""offline: per-tile truth matching with theta from tile 0; recall vs diameter, false alarm density vs threshold.
Provides tile_truth(seed) -> list of dict(tile image, truth in tile px (n,2), diam (n,)) for reuse."""
import sys, os, json
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
from ana1 import mod, load, NP, layout
from ana2 import find_transform


def R2(th):
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
    return np.array([[c, -s], [s, c]])


def best_offset(det, T, lo=-1500, hi=1500, step=2):
    dd = (T[None, :, :] - det[:, None, :]).reshape(-1, 2)
    H, ye, xe = np.histogram2d(dd[:, 0], dd[:, 1], bins=[np.arange(lo, hi + 1, step), np.arange(lo, hi + 1, step)])
    H = ndi.uniform_filter(H, 3)
    i, j = np.unravel_index(np.argmax(H), H.shape)
    return H[i, j], (ye[i] + step / 2, xe[j] + step / 2)


def tile_truth(seed, verbose=False):
    tiles, meta = load(seed)
    order, pos = layout(meta)
    px = meta["out"]["px_nm"]
    x0, y0, x1, y1 = meta["params"]["region_nm"]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    tvec = np.array([[(p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px] for p in meta["particles"]])
    diam = np.array([p["equivalent_diameter_nm"] for p in meta["particles"]])
    hp, valid = mod._prep(tiles[0])
    pd, pb = mod._detect(tiles[0], valid)
    det = pd[pd[:, 2] >= 5.0][:, :2] - NP / 2
    ok = (np.abs(tvec[:, 0]) < 1100) & (np.abs(tvec[:, 1]) < 1100)
    # fine theta search
    best = None
    for th in np.arange(4.0, 8.01, 0.25):
        sc, off = best_offset(det, tvec[ok] @ R2(th).T, step=2)
        if best is None or sc > best[0]:
            best = (sc, th, off)
    sc, th, off = best
    TT = tvec @ R2(th).T       # truth in tile-0 frame, centred at (0,0) = tile centre, up to offset
    # refine offset by matched pairs
    for _ in range(3):
        d = TT[None, :, :] - det[:, None, :] - np.array(off)
        mm = (np.abs(d) < 3).all(-1)
        if mm.sum():
            off = tuple(np.array(off) + d[mm].mean(0))
    if verbose:
        print("seed", seed, "theta %.2f offset (%.1f, %.1f) peak %.1f" % (th, off[0], off[1], sc))
    out = []
    for i, k in enumerate(order):
        # truth in tile-k pixel coords (row, col), 0..1023
        t = TT - np.array(off) + NP / 2 - np.array(pos[k])
        out.append(dict(a=tiles[i], t=t, d=diam, k=k))
    return out, th, off, px


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]]
    stats = {}
    for seed in seeds:
        tl, th, off, px = tile_truth(seed, verbose=True)
        for T in tl:
            hp, valid = mod._prep(T["a"])
            pd, pb = mod._detect(T["a"], valid)
            inside = (T["t"] > 40).all(1) & (T["t"] < NP - 40).all(1)
            tt = T["t"][inside]; dd = T["d"][inside]
            area = (NP - 80) ** 2 * (px * 1e-3) ** 2   # um^2
            for thr in (3.5, 4.0, 4.5, 5.0, 6.0):
                for name, arr in (("dark", pd), ("bright", pb)):
                    sel = arr[arr[:, 2] >= thr]
                    sel = sel[(sel[:, :2] > 40).all(1) & (sel[:, :2] < NP - 40).all(1)]
                    dist = np.hypot(sel[:, None, 0] - tt[None, :, 0], sel[:, None, 1] - tt[None, :, 1])
                    near = dist.min(1) < 2.5 if len(tt) and len(sel) else np.zeros(len(sel), bool)
                    hit = (dist < 2.5).any(0) if len(sel) else np.zeros(len(tt), bool)
                    s = stats.setdefault((name, thr), dict(n=0, fa=0, area=0.0, hit=[], d=[]))
                    s["n"] += len(sel); s["fa"] += int((~near).sum()); s["area"] += area
                    if name == "dark":
                        s["hit"] += list(hit); s["d"] += list(dd)
    print("per thr: dark FA density (/um2), bright density (/um2), recall by diameter bin [<6,6-8,8-10,>=10] and overall")
    for thr in (3.5, 4.0, 4.5, 5.0, 6.0):
        sd = stats[("dark", thr)]; sb = stats[("bright", thr)]
        hit = np.array(sd["hit"]); d = np.array(sd["d"])
        bins = [(0, 6), (6, 8), (8, 10), (10, 30)]
        br = ["%.2f(n=%d)" % (hit[(d >= a) & (d < b)].mean(), ((d >= a) & (d < b)).sum()) for a, b in bins]
        print(" thr %.1f  dark FA %.1f/um2  bright all %.1f/um2  recall %.2f  %s" % (thr, sd["fa"] / sd["area"], sb["n"] / sb["area"], hit.mean(), br))
