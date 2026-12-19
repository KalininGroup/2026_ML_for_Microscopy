"""C3 part B baseline: spot radii -> specimen (au/si/sto) + cubic a.  python c3_analysis/diff_baseline.py
Spots: radial-background-subtracted local maxima, subpixel centroid about the central beam.
Match: allowed |g| = sqrt(h2+k2+l2)/a for each candidate lattice; score = F1-like (obs explained, predicted seen).
"""
import csv, itertools, os
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "tem-view-hackathon-2026", "challenges", "03-analysis-ground-truth", "data")
NOMINAL = {"au": 4.078, "si": 5.431, "sto": 3.905}


def allowed(spec, hmax=6):
    out = {}
    for h, k, l in itertools.product(range(-hmax, hmax + 1), repeat=3):
        if (h, k, l) == (0, 0, 0):
            continue
        hk = (h % 2, k % 2, l % 2)
        if spec == "au" and len(set(hk)) != 1:
            continue  # fcc: all even or all odd
        if spec == "si":
            if len(set(hk)) != 1:
                continue
            if hk == (0, 0, 0) and (h + k + l) % 4 != 0:
                continue  # diamond: all even needs h+k+l = 4n
        out[h * h + k * k + l * l] = 1
    return np.sqrt(np.array(sorted(out)))


ALLOWED = {s: allowed(s) for s in NOMINAL}


def spots(img, minr=10):
    n = img.shape[0]
    cy, cx = n // 2, n // 2
    y, x = np.indices(img.shape)
    r = np.hypot(y - cy, x - cx)
    im = gaussian_filter(img.astype(float), 1.0)
    bg = np.array([np.median(im[(r >= i) & (r < i + 1)]) if ((r >= i) & (r < i + 1)).any() else 0 for i in range(int(r.max()) + 2)])
    s = im - bg[r.astype(int)]
    # local noise: radial MAD of the smoothed residual, floored by the global one
    ri = r.astype(int)
    mad = np.array([1.4826 * np.median(np.abs(s[ri == i] - np.median(s[ri == i]))) if (ri == i).any() else 1 for i in range(ri.max() + 1)])
    mad = np.maximum(gaussian_filter(mad, 3), 0.3 * np.median(mad) + 1e-9)
    z = s / mad[ri]
    pk = (z == maximum_filter(z, size=9)) & (z > 12) & (r > minr) & (r < n / 2 - 3)
    ys, xs = np.nonzero(pk)
    keep = np.argsort(z[ys, xs])[::-1][:40]
    pk = np.zeros_like(pk); pk[ys[keep], xs[keep]] = True
    pts = []
    for yy, xx in zip(*np.nonzero(pk)):
        w = img[yy - 2:yy + 3, xx - 2:xx + 3].astype(float)
        w = np.clip(w - np.median(w), 0, None)
        if w.sum() <= 0:
            continue
        gy, gx = np.indices(w.shape)
        pts.append((yy + (gy * w).sum() / w.sum() - 2 - cy, xx + (gx * w).sum() / w.sum() - 2 - cx, s[yy, xx]))
    return np.array(pts)


def match(radii_invA, tol=0.015):
    best = None
    for spec, a0 in NOMINAL.items():
        g = ALLOWED[spec]
        for a in np.arange(a0 * 0.9, a0 * 1.1, 0.0005):
            gg = g / a
            gg = gg[gg <= radii_invA.max() * 1.05]
            if gg.size == 0:
                continue
            d = np.abs(radii_invA[:, None] - gg[None, :]) / radii_invA[:, None]
            rec = (d.min(1) < tol).mean()
            prec = (d.min(0) < tol).mean() if gg.size else 0
            sc = 2 * rec * prec / (rec + prec + 1e-9) - 0.3 * np.mean(d.min(1))
            if best is None or sc > best[0]:
                best = (sc, spec, a)
    return best


def main():
    out = []
    for r in csv.DictReader(open(os.path.join(D, "cases.csv"))):
        if r["part"] != "diffraction":
            continue
        img = np.load(os.path.join(D, r["file"]))["pattern"]
        sp = spots(img)
        if len(sp) < 2:
            out.append(dict(case=r["case"], specimen="au", a_A=4.078, n=len(sp), score=0)); print(out[-1]); continue
        rad = np.hypot(sp[:, 0], sp[:, 1]) * float(r["k_per_px_invA"])
        sc, spec, a = match(rad)
        out.append(dict(case=r["case"], specimen=spec, a_A=round(a, 4), n=len(sp), score=round(sc, 2)))
        print(out[-1], r["camera_length_mm"], r["counts_per_px"], flush=True)
    with open(os.path.join(ROOT, "c3_analysis", "predictions_diff_baseline.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["case", "specimen", "a_A", "n", "score"]); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
