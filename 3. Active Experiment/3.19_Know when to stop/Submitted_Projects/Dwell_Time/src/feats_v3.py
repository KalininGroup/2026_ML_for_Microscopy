"""Round-2 features, added to the existing per-unit JSON (multi_<split>.json -> v3_<split>.json).

Per view (low, high), at blur 0.45 um and at each sigma in SIG:
  f2, f3, width = f2 - f3            (phase-count bracket)
  D2   = |mu_dark - mu_bright| / pooled SD on the blurred image (2-class separation)
  eta  = pixel noise SD / |mu_dark - mu_bright| on the unblurred image (noise-normalised; review item 22)
  sep  = Otsu between-class variance / total variance
No labels are used.
"""
import json, sys
import numpy as np, cv2
from skimage.filters import threshold_otsu, threshold_multiotsu

PX = {"Detail": 0.0192308, "Overview": 0.104167}
SIG = [0.3, 0.45, 0.65, 1.0]
PATHS = {"starter": "../michack3-reliable-sem/data/processed",
         "dev": "extra/dev/processed", "lockbox": "extra/lockbox/processed"}


def norm(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def extra(im, p):
    out = {}
    noise = float((im - cv2.blur(im, (3, 3))).std() * 3 / np.sqrt(8))   # approx per-pixel SD from 3x3 residual
    for s in SIG:
        sm = cv2.GaussianBlur(im, (0, 0), s / p)
        t = threshold_otsu(sm); dark = sm < t
        a, b = sm[dark], sm[~dark]
        gap = abs(b.mean() - a.mean()) + 1e-6
        out[f"D2_{s}"] = float(gap / np.sqrt((a.var() + b.var()) / 2 + 1e-12))
        out[f"sep_{s}"] = float(dark.mean() * (1 - dark.mean()) * gap ** 2 / (sm.var() + 1e-12))
        ra, rb = im[dark], im[~dark]
        out[f"eta_{s}"] = float(noise / (abs(rb.mean() - ra.mean()) + 1e-6))
    return out


def main(split):
    U = json.load(open(f"multi_{split}.json"))
    for u in U:
        p = PX[u["kind"]]
        for view, key in (("bse_low", "low"), ("bse_high", "high")):
            im = norm(np.load(f"{PATHS[split]}/images/{u['src']}__{view}.npy"))
            u[key].update(extra(im, p))
        print(u["roi"], flush=True)
    json.dump(U, open(f"v3_{split}.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
