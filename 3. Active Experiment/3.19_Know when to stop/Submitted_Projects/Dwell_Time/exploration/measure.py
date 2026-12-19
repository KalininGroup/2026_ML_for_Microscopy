"""Day 1 measurement family: denoise -> threshold rule -> size cleanup -> carbide fraction.

All configurations are evaluated on every ROI/view once and cached; selection of a
configuration happens later, inside the training specimens of each fold.
"""
import itertools
import json
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu
from sklearn.mixture import GaussianMixture

DATA = "/home/claude/ext/michack3-reliable-sem/data/processed"
DENOISE = [("g", s) for s in (4, 8, 16, 24, 32, 48)] + [("m", k) for k in (5, 9, 15, 21)]
RULES = ["otsu", "gmm", "valley", "gmm_soft"]
CLEAN = [0, 400, 2000]          # min object/hole area in pixels at 1024^2


def load_u8(roi, view):
    im = np.load(f"{DATA}/images/{roi}__{view}.npy").astype(np.float32)
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)


def denoise(u8, kind, p):
    if kind == "g":
        return cv2.GaussianBlur(u8.astype(np.float32), (0, 0), p)
    return cv2.medianBlur(u8, p).astype(np.float32)


def gmm_fit(x, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.choice(x.ravel(), 30000, replace=False).reshape(-1, 1)
    g = GaussianMixture(2, random_state=seed).fit(s)
    dark = int(np.argmin(g.means_.ravel()))
    return g, dark


def threshold(x, rule):
    """Returns (binary carbide mask or None, soft fraction or None). Carbide = dark class."""
    if rule == "otsu":
        return x < threshold_otsu(x), None
    if rule in ("gmm", "gmm_soft"):
        g, dark = gmm_fit(x)
        if rule == "gmm_soft":
            s = np.random.default_rng(1).choice(x.ravel(), 200000, replace=False).reshape(-1, 1)
            return None, float(g.predict_proba(s)[:, dark].mean())
        grid = np.linspace(x.min(), x.max(), 512).reshape(-1, 1)
        post = g.predict_proba(grid)[:, dark]
        t = grid[np.argmax(post < 0.5), 0]
        return x < t, None
    if rule == "valley":
        h, e = np.histogram(x, 256)
        hs = ndi.gaussian_filter1d(h.astype(float), 4)
        pk, _ = find_peaks(hs, distance=20)
        if len(pk) < 2:
            return x < threshold_otsu(x), None
        a, b = sorted(pk[np.argsort(hs[pk])[-2:]])
        t = e[a + np.argmin(hs[a:b + 1])]
        return x < t, None
    raise ValueError(rule)


def clean(mask, amin):
    if amin == 0:
        return mask
    lab, n = ndi.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= amin
    keep[0] = False
    m = keep[lab]
    lab2, _ = ndi.label(~m)
    s2 = np.bincount(lab2.ravel())
    small_holes = (s2 < amin)
    small_holes[0] = False
    return m | small_holes[lab2]


def all_configs():
    return list(itertools.product(DENOISE, RULES, CLEAN))


def name(cfg):
    (k, p), rule, a = cfg
    return f"{k}{p}|{rule}|c{a}"


def run(views=("bse_low", "bse_high", "se_low")):
    idx = json.load(open(f"{DATA}/index.json"))
    out = {}
    for reg in idx["regions"]:
        roi = reg["roi"]
        out[roi] = {}
        for v in views:
            u8 = load_u8(roi, v)
            res = {}
            for (k, p) in DENOISE:
                x = denoise(u8, k, p)
                for rule in RULES:
                    m, soft = threshold(x, rule)
                    for a in CLEAN:
                        if soft is not None:
                            res[name(((k, p), rule, a))] = soft if a == 0 else None
                        else:
                            res[name(((k, p), rule, a))] = float(clean(m, a).mean())
            out[roi][v] = {k_: v_ for k_, v_ in res.items() if v_ is not None}
            print(roi, v, flush=True)
    json.dump(out, open("/home/claude/kws/measure_cache.json", "w"))


if __name__ == "__main__":
    run()
