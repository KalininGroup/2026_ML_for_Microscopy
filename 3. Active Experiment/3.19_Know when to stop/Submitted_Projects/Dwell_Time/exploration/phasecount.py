"""Label-free phase-count measurement (rule declared before evaluation).

For an image blurred at sigma (micrometres):
  f2  = carbide fraction from a 2-class Otsu split (dark class)
  f3  = fraction of the darkest class of a 3-class multi-Otsu split
  surv = share of the darkest-of-3 class that survives a morphological opening of radius 0.3 um
  Decision:
    THREE if f3 >= 0.05 and surv >= 0.5 -> estimate f3
    TWO otherwise                       -> estimate f2
  Ambiguous if |f2 - f3| > 2*TOL and 0.3 <= surv <= 0.7
"""
import json
import numpy as np
import cv2
from skimage.filters import threshold_otsu, threshold_multiotsu
from physscale import load_f, pixel_sizes, DATA

SIGMAS = [0.3, 0.45, 0.65, 1.0]
VIEWS = ["bse_low", "bse_high"]
R_OPEN = 0.3
MIN_FRAC, SURV_THREE, GREY = 0.05, 0.5, (0.3, 0.7)


def measure(im, p, s):
    sm = cv2.GaussianBlur(im, (0, 0), s / p)
    f2 = float((sm < threshold_otsu(sm)).mean())
    t = threshold_multiotsu(sm, 3)
    d3 = (sm < t[0]).astype(np.uint8)
    f3 = float(d3.mean())
    k = max(int(round(R_OPEN / p)), 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    opened = cv2.morphologyEx(d3, cv2.MORPH_OPEN, ker)
    surv = float(opened.sum() / max(d3.sum(), 1))
    return dict(f2=f2, f3=f3, surv=surv)


def decide(m, tol=0.05):
    three = m["f3"] >= MIN_FRAC and m["surv"] >= SURV_THREE
    est = m["f3"] if three else m["f2"]
    ambiguous = abs(m["f2"] - m["f3"]) > 2 * tol and GREY[0] <= m["surv"] <= GREY[1]
    return est, three, ambiguous


def main():
    px = pixel_sizes()
    idx = json.load(open(f"{DATA}/index.json"))
    out = {}
    for reg in idx["regions"]:
        roi = reg["roi"]
        out[roi] = {}
        for v in VIEWS:
            im = load_f(roi, v)
            out[roi][v] = {str(s): measure(im, px[(roi, v)], s) for s in SIGMAS}
        print(roi, flush=True)
    json.dump(out, open("/home/claude/kws/phasecount_cache.json", "w"), indent=1)


if __name__ == "__main__":
    main()
