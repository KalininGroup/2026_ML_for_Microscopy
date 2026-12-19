"""Track B step 2-3a: Si pattern -> centre, zone axis, direct fit of camLCal, ellip, ellipAng.

Run from the repo root: python c1_trackB/si_fit.py
Model (TEM-view convention, see common.py): p_px = c + (camLCal / k_nom) * M(e, ang) * R(theta) * g2d.
theta (in-plane crystal rotation) and c (centre) are nuisance parameters.
Uncertainty: bootstrap over matched spots (seeded), frame 1 vs frame 2, and a centre held fixed vs free.
Writes c1_trackB/si_direct.json.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from common import load, detect, friedel_centre, M, rot, si_zone_reflections, si_allowed, fcc_allowed

ZONES = [(0, 0, 1), (0, 1, 1), (1, 1, 1), (0, 1, 2), (1, 1, 2), (0, 1, 3), (1, 2, 2), (1, 1, 3), (1, 2, 3), (1, 1, 4), (2, 3, 3)]
TOL = 2.0  # px, match tolerance


def predict(par, g2d, k_nom):
    cx, cy, s, e, ang, th = par
    return np.array([cx, cy]) + (s / k_nom) * (M(e, ang) @ rot(th) @ g2d.T).T


def match(xy, pred):
    d = np.hypot(*(xy[:, None, :] - pred[None, :, :]).transpose(2, 0, 1))
    j = d.argmin(1)
    return j, d[np.arange(len(xy)), j]


def index_zone(xy, c, k_nom, gmax, I=None, ntop=30):
    """Coarse scan of zones, camLCal and rotation on the ntop strongest spots within gmax;
    score = spots within 3 px of an fcc-lattice position (fcc so double-diffraction spots also count)."""
    r = np.hypot(*(xy - c).T) * k_nom
    keep = r < gmax * 0.95
    if I is not None:
        keep &= I >= np.sort(I[keep])[-min(ntop, keep.sum())]
    xs = xy[keep]
    res = []
    for z in ZONES:
        refl = si_zone_reflections(z, gmax, rule=fcc_allowed)
        if len(refl) < 4:
            continue
        g2d = np.array([g for _, g in refl])
        best = (0, None)
        for s in np.arange(0.90, 1.10, 0.005):
            for th in np.arange(0, 180, 1.0):
                p = predict((c[0], c[1], s, 0, 0, th), g2d, k_nom)
                _, d = match(xs, p)
                n = (d < 3.0).sum()
                if n > best[0]:
                    best = (n, (c[0], c[1], s, 0.0, 0.0, th))
        res.append((best[0], z, best[1]))
    res.sort(key=lambda r: -r[0])
    return res


def fit(xy, w, g2d, k_nom, p0, free_centre=True):
    def f(p):
        q = p if free_centre else np.r_[p0[:2], p[2:]]
        return ((predict(q, g2d, k_nom) - xy) * np.sqrt(w)[:, None]).ravel()
    r = least_squares(f, np.asarray(p0, float), loss="soft_l1", f_scale=0.5)
    p = r.x if free_centre else np.r_[p0[:2], r.x[2:]]
    # canonical ellipse: e >= 0, ang in (-90, 90]
    if p[3] < 0:
        p[3], p[4] = -p[3], p[4] + 90
    p[4] = (p[4] + 90) % 180 - 90
    resid = np.hypot(*(predict(p, g2d, k_nom) - xy).T)
    return p, resid


def run_frame(img, k_nom, gmax=1.4, zone=None, verbose=True):
    sp, c0, noise = detect(img)
    xy, I = sp[:, :2], sp[:, 2]
    c, npair = friedel_centre(xy, c0)
    idx = index_zone(xy, c, k_nom, 0.7, I)
    if zone is None:
        z, p0 = tuple(idx[0][1]), idx[0][2]
    else:
        z = tuple(zone); p0 = [r for r in idx if tuple(r[1]) == z][0][2]
    refl = si_zone_reflections(z, gmax, rule=fcc_allowed)
    hkl = [h for h, _ in refl]; g2d = np.array([g for _, g in refl])
    p = np.array(p0, float)
    for _ in range(3):
        j, d = match(xy, predict(p, g2d, k_nom))
        ok = d < TOL
        p, _ = fit(xy[ok], np.ones(ok.sum()), g2d[j[ok]], k_nom, p)
    j, d = match(xy, predict(p, g2d, k_nom)); ok = d < TOL
    out = dict(zone=z, centre_friedel=c.tolist(), friedel_pairs=npair, n_spots=len(xy), n_matched=int(ok.sum()),
               par=p.tolist(), rms_px=float(np.sqrt(np.mean(d[ok] ** 2))), noise=float(noise),
               matched=[dict(hkl=hkl[jj], x=float(xy[i, 0]), y=float(xy[i, 1]), I=float(I[i]), d_px=float(d[i]),
                             si_allowed=bool(si_allowed(*hkl[jj]))) for i, jj in enumerate(j) if ok[i]],
               unmatched=[dict(x=float(xy[i, 0]), y=float(xy[i, 1]), I=float(I[i])) for i in range(len(xy)) if not ok[i]])
    if verbose and zone is None:
        print("zone ranking (matched spots):", [(r[1], r[0]) for r in idx[:5]])
    return out, xy[ok], g2d[j[ok]]


if __name__ == "__main__":
    D = load("si")
    k_nom = float(D["k_per_px_invA"])
    fr = D["frames"]
    A, xy, gm = run_frame(fr[0], k_nom)
    p = np.array(A["par"])
    print(f"zone {A['zone']}  spots {A['n_spots']} matched {A['n_matched']}  Friedel pairs {A['friedel_pairs']}  rms {A['rms_px']:.3f} px")
    print(f"frame0: camLCal {p[2]:.5f}  ellip {p[3]:.5f}  ellipAng {p[4]:.2f} deg  theta {p[5]:.2f}  centre ({p[0]:.2f}, {p[1]:.2f})")
    # bootstrap over matched spots
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(300):
        i = rng.integers(0, len(xy), len(xy))
        q, _ = fit(xy[i], np.ones(len(i)), gm[i], k_nom, p)
        bs.append(q[2:5])
    bs = np.array(bs)
    # ellipAng is circular mod 180: unwrap around the frame-0 value
    bs[:, 2] = (bs[:, 2] - p[4] + 90) % 180 - 90 + p[4]
    sd = bs.std(0)
    print(f"bootstrap sd: camLCal {sd[0]:.5f}  ellip {sd[1]:.5f}  ellipAng {sd[2]:.2f} deg")
    B, _, _ = run_frame(fr[1], k_nom, zone=A["zone"], verbose=False)
    q = np.array(B["par"])
    print(f"frame1: camLCal {q[2]:.5f}  ellip {q[3]:.5f}  ellipAng {q[4]:.2f}  rms {B['rms_px']:.3f} px  matched {B['n_matched']}")
    # centre held at the Friedel estimate instead of free
    pc, rc = fit(xy, np.ones(len(xy)), gm, k_nom, np.r_[A["centre_friedel"], p[2:]], free_centre=False)
    print(f"centre fixed at Friedel estimate: camLCal {pc[2]:.5f} ellip {pc[3]:.5f} ellipAng {pc[4]:.2f}  rms {np.sqrt(np.mean(rc**2)):.3f} px")
    nf = [m for m in A["matched"] if not m["si_allowed"]]
    print(f"diamond-forbidden reflections present (double diffraction candidates): {len(nf)} of {A['n_matched']}:",
          sorted({tuple(sorted(map(abs, m['hkl']))) for m in nf}))
    A["frame1"] = {k: B[k] for k in ("par", "rms_px", "n_matched")}
    A["bootstrap_sd"] = dict(camLCal=sd[0], ellip=sd[1], ellipAng=sd[2])
    A["centre_fixed_fit"] = pc.tolist()
    json.dump(A, open("c1_trackB/si_direct.json", "w"), indent=1, default=float)
