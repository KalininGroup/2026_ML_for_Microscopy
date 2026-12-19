"""Where does the AFM image lie inside the SEM image?

The AFM height is matched to the SUM of the quadrants (not to their differences, which are used later to predict the height).
A wide search over shifts, then many local matches and one affine map through them. Output: registration.json
"""
import json
import numpy as np
from skimage.feature import match_template
from skimage.measure import ransac
from skimage.transform import AffineTransform
from fsdata import FIELDS, OUT, band, level, load, ncc, warp


def coarse(d, ref, tgt, sign):
    """Best shift by normalised correlation over every position where at least 40 % of the AFM field overlaps."""
    sx, sy = d["afm_px"][0] / d["px"], d["afm_px"][1] / d["px"]
    step = 8
    best = []
    n = 500
    pad = int(n * sx * 0.6)
    H, W = ref.shape
    y, x = np.mgrid[:n:step, :n:step]
    t = tgt[::step, ::step]
    for ty in range(-pad, H - int(0.4 * n * sy), 8):
        for tx in range(-pad, W - int(0.4 * n * sx), 8):
            X = (sx * x + tx).astype(int); Y = (sy * y + ty).astype(int)
            m = (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
            if m.mean() < 0.4:
                continue
            best.append((sign * ncc(ref[Y[m], X[m]], t[m]), tx, ty))
    best.sort(reverse=True)
    # runner-up at a clearly different place
    second = next(b for b in best if np.hypot(b[1] - best[0][1], b[2] - best[0][2]) > 40)
    return best[0], second, (sx, sy)


def patches(T, ref, tgt, sign, reach, half=55, step=40):
    """Local shifts: each AFM patch is searched in the SEM image resampled by T. Returns AFM x, y, shift x, y, peak."""
    w, m = warp(ref, T)
    out = []
    for cy in range(half + 3, 500 - half - 2, step):
        for cx in range(half + 3, 500 - half - 2, step):
            y0, y1, x0, x1 = max(0, cy - half - reach), cy + half + reach + 1, max(0, cx - half - reach), cx + half + reach + 1
            if not m[y0:y1, x0:x1].all():
                continue
            t = sign * tgt[cy - half:cy + half + 1, cx - half:cx + half + 1]
            c = match_template(w[y0:y1, x0:x1], t)
            i, j = np.unravel_index(c.argmax(), c.shape)
            out.append((cx, cy, j + x0 + half - cx, i + y0 + half - cy, c.max()))
    return np.array(out)


def local_fit(T, ref, tgt, sign):
    """Affine map from many local matches, wrong matches removed. Gives the map and an honest error."""
    T = np.array(T, float)
    for reach in (24, 12, 8):
        P = patches(T, ref, tgt, sign, reach)
        P = P[P[:, 4] > np.percentile(P[:, 4], 30)]
        src = P[:, :2]; dst = src + P[:, 2:4]
        rng = np.random.default_rng(0)
        mod, ok = ransac((src, dst), AffineTransform, min_samples=4, residual_threshold=4 if reach > 8 else 2.5, max_trials=3000, rng=rng)
        A = np.vstack([T, [0, 0, 1]]) @ mod.params
        T = A[:2]
    # error: map from patches of one half of the field, checked on the patches of the other half
    err = []
    for axis in (0, 1):
        s = src[:, axis] < 250
        for a in (s, ~s):
            u, v = ok & a, ok & ~a
            if u.sum() > 5 and v.sum() > 5:
                sh = np.median(dst[u] - src[u], 0)
                err.append(np.hypot(*(np.median(dst[v] - src[v], 0) - sh)))
    res = np.hypot(*(mod(src) - dst).T)[ok]
    return T, dict(matches=int(len(src)), accepted=int(ok.sum()), residual_px=float(np.median(res)), shift_between_halves_px=float(np.median(err)) if err else None)


def images(d, name):
    """BSD sum, SE image and AFM height in two ranges of detail, bright and dark ends cut, and the expected sign of the match."""
    sign = 1 if name == "brass" else -1   # polymer: raised domains are darker, holes are brighter
    clip = lambda a: np.clip(a, *np.percentile(a, [2, 98]))
    k = d["afm_px"][0] / d["px"]
    mk = lambda a, f: [clip(band(a, u * f, v * f)) for u, v in ((3, 14), (1.2, 6))]
    return mk(d["q"].sum(0), k), mk(d["se"], k), mk(level(d["h"]), 1), sign


def place(d, name):
    """Position of the AFM image only."""
    ref, _, tgt, sign = images(d, name); b, _, (sx, sy) = coarse(d, ref[0], tgt[0], sign)
    return local_fit([[sx, 0, b[1]], [0, sy, b[2]]], ref[1], tgt[1], sign)[0]


def main():
    res = {}
    for name in FIELDS:
        d = load(name)
        ref, rse, tgt, sign = images(d, name)
        b1, b2, (sx, sy) = coarse(d, ref[0], tgt[0], sign)
        T, info = local_fit([[sx, 0, b1[1]], [0, sy, b1[2]]], ref[1], tgt[1], sign)
        Ts, infos = local_fit(T, rse[1], tgt[1], 1 if name == "brass" else -1)   # same, with the secondary-electron image
        pts = np.array([[x, y, 1] for x in (100, 250, 400) for y in (100, 250, 400)], float)
        ap = lambda T: pts @ np.asarray(T).T
        nom = np.array([[sx, 0, d["nominal"][0]], [0, sy, d["nominal"][1]]])
        w, m = warp(ref[1], T)
        um = d["afm_px"][0]
        res[name] = dict(T=T.tolist(), corr=sign * ncc(w, tgt[1], m), coarse_best=b1, coarse_second=b2,
                         bsd=info, se=infos, residual_um=info["residual_px"] * um,
                         bsd_vs_se_um=float(np.median(np.hypot(*(ap(T) - ap(Ts)).T)) * d["px"]),
                         scale_vs_stage=[float(np.hypot(*T[:, 0]) / sx), float(np.hypot(*T[:, 1]) / sy)],
                         offset_from_stage_um=((ap(T) - ap(nom)).mean(0) * d["px"]).tolist(), overlap=float(m.mean()))
        if name == "brass":   # alignment shipped with the data
            g = np.array([[1.725001850313507, 0, -123.00051808778193], [0, 1.7298843350945683, 148.90809654338022]])
            w, m = warp(ref[1], g)
            res[name]["package_alignment"] = dict(corr=ncc(w, tgt[1], m), error_um=float(np.hypot(*(ap(g) - ap(T)).T).mean() * d["px"]))
        print(name, json.dumps(res[name], indent=1), flush=True)
    json.dump(res, open(f"{OUT}/registration.json", "w"), indent=1)


if __name__ == "__main__":
    main()
