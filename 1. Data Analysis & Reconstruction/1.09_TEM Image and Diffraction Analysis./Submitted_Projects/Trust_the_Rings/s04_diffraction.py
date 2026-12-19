import sys
import csv
import numpy as np
from scipy import ndimage as ndi

# --- settings ---
ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/diff_challenge.csv"
NOMINAL = {"au": 4.078, "si": 5.431, "sto": 3.905}
LATTICE = {"au": "fcc", "si": "diamond", "sto": "sc"}
A_SPAN = 0.015         # search a within +-1.5 % of the nominal value
A_STEP = 0.0005        # A
BG_SIGMA = 6.0         # px, background removed before spot finding
PEAK_SIZE = 7          # px, local-maximum window
N_CAND = 200           # strongest local maxima kept as spot candidates
N_KEEP = 40            # strongest Friedel-paired spots used for the fit
CENTER_R = 6           # px, central-beam exclusion radius
CENTROID_R = 2         # px, centroid half-window
TOL_PX = 1.0           # px, matching tolerance for a spot radius
HKL_MAX = 6
SD_MEAS = 0.015        # A, spread of the measured a on the synthetic set
SD_PRIOR = 0.005       # A, assumed spread of the true a around the reference value
FIT_ELLIP = True       # fit the projector ellipticity together with a

# --- allowed reflection magnitudes sqrt(h^2+k^2+l^2) per lattice ---
NSQ = {}
for lat in ["fcc", "diamond", "sc"]:
    vals = set()
    for h in range(HKL_MAX + 1):
        for k in range(HKL_MAX + 1):
            for l in range(HKL_MAX + 1):
                s = h * h + k * k + l * l
                if s == 0:
                    continue
                mixed = len({h % 2, k % 2, l % 2}) > 1
                if lat != "sc" and mixed:
                    continue
                allodd = h % 2 == 1 and k % 2 == 1 and l % 2 == 1
                if lat == "diamond" and not allodd and (h + k + l) % 4 != 0:
                    continue
                vals.add(s)
    NSQ[lat] = np.sqrt(np.array(sorted(vals), float))

# --- cases ---
rows = [r for r in csv.DictReader(open(ROOT + "/cases.csv")) if r["case"].startswith("diff")]
out = []
for r in rows:
    img = np.load(ROOT + "/" + r["file"])["pattern"].astype(float)
    kpp = float(r["k_per_px_invA"])
    n = img.shape[0]

    # --- spot finding on a log, background-flattened image ---
    lg = np.log1p(img)
    flat = lg - ndi.gaussian_filter(lg, BG_SIGMA)
    noise = 1.4826 * np.median(np.abs(flat - np.median(flat)))
    mx = ndi.maximum_filter(flat, PEAK_SIZE)
    # spot strength in raw counts above the local background
    strength = ndi.gaussian_filter(img, 1.0) - ndi.gaussian_filter(img, BG_SIGMA)
    yy, xx = np.nonzero((flat == mx) & (flat > 2 * noise))
    order = np.argsort(-flat[yy, xx])[:N_CAND]
    yy = yy[order]
    xx = xx[order]

    # --- center from the central beam ---
    c0 = np.unravel_index(np.argmax(ndi.gaussian_filter(img, 1.5)), img.shape)
    win = img[c0[0] - 3:c0[0] + 4, c0[1] - 3:c0[1] + 4]
    gy, gx = np.mgrid[-3:4, -3:4]
    cy = c0[0] + (win * gy).sum() / win.sum()
    cx = c0[1] + (win * gx).sum() / win.sum()

    # --- sub-pixel centroids ---
    pts = []
    for y, x in zip(yy, xx):
        if np.hypot(y - cy, x - cx) < CENTER_R:
            continue
        if min(y, x) < CENTROID_R + 1 or max(y, x) > n - CENTROID_R - 2:
            continue
        w = flat[y - CENTROID_R:y + CENTROID_R + 1, x - CENTROID_R:x + CENTROID_R + 1]
        w = np.clip(w - np.median(flat), 0, None)
        oy, ox = np.mgrid[-CENTROID_R:CENTROID_R + 1, -CENTROID_R:CENTROID_R + 1]
        pts.append((y + (w * oy).sum() / w.sum(), x + (w * ox).sum() / w.sum(), max(strength[y, x], 0.0)))
    pts = np.array(pts) if pts else np.zeros((0, 3))

    # --- radii: use Friedel pairs (g, -g) where present, to cancel center error ---
    rad = []
    wts = []
    phis = []
    for i in range(len(pts)):
        p = pts[i, :2]
        mate = 2 * np.array([cy, cx]) - p
        d = np.hypot(pts[:, 0] - mate[0], pts[:, 1] - mate[1])
        j = int(np.argmin(d))
        if d[j] < 2.0 and j != i:
            rad.append(0.5 * np.hypot(*(p - pts[j, :2])))
            wts.append(0.5 * (pts[i, 2] + pts[j, 2]))
            phis.append(np.arctan2(p[0] - cy, p[1] - cx))
    g = np.array(rad) * kpp
    if len(g) > N_KEEP:
        g = g[:N_KEEP]
        wts = wts[:N_KEEP]
        phis = phis[:N_KEEP]
    wts = np.array(wts)
    phis = np.array(phis)

    # --- score each specimen over a grid of a ---
    best = (-1.0, "au", NOMINAL["au"])
    for sp in NOMINAL:
        nsq = NSQ[LATTICE[sp]]
        for a in np.arange(NOMINAL[sp] * (1 - A_SPAN), NOMINAL[sp] * (1 + A_SPAN), A_STEP):
            if len(g) == 0:
                continue
            gr = nsq / a
            err = np.min(np.abs(g[:, None] - gr[None, :]), axis=1) / kpp
            sc = (wts * np.exp(-(err / TOL_PX) ** 2)).sum() / wts.sum()
            if sc > best[0]:
                best = (sc, sp, a)
    sc, sp, a = best

    # --- refine a by least squares on matched spots ---
    nsq = NSQ[LATTICE[sp]]
    idx = np.argmin(np.abs(g[:, None] - (nsq / a)[None, :]), axis=1) if len(g) else []
    ok = np.abs(g - nsq[idx] / a) / kpp < 2 * TOL_PX if len(g) else []
    if np.sum(ok) >= 2:
        nn = nsq[idx][ok]
        w2 = wts[ok] ** 2      # strong Bragg spots dominate the speckle
        inv_a = (w2 * g[ok] * nn).sum() / (w2 * nn * nn).sum()
        a = 1.0 / inv_a
        # projector ellipticity: g = (n / a) (1 + (e/2) cos 2(phi - phi0)), linear in 3 terms
        ph = phis[ok]
        if FIT_ELLIP and len(np.unique(np.round(np.mod(ph, np.pi), 1))) >= 3:
            M = np.stack([nn, nn * np.cos(2 * ph), nn * np.sin(2 * ph)], axis=1)
            sw = np.sqrt(w2)
            coef = np.linalg.lstsq(M * sw[:, None], g[ok] * sw, rcond=None)[0]
            a = 1.0 / coef[0]
    # --- posterior mean: measurement combined with the reference value of the specimen ---
    wm = 1.0 / SD_MEAS ** 2
    wp = 1.0 / SD_PRIOR ** 2
    a_post = (wm * a + wp * NOMINAL[sp]) / (wm + wp)
    out.append({"case": r["case"], "specimen": sp, "a_A": round(float(a_post), 4),
                "a_measured_A": round(float(a), 4),
                "match": round(float(sc), 3), "n_spots": len(g)})
    print(r["case"], sp, round(float(a), 4), round(float(a_post), 4), round(float(sc), 3))

# --- save ---
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("wrote", OUT, len(out), "cases")
