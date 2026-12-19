"""2.2: reconcile the nominal pixel scale (16 nm / 512 px = 0.3125 A/px) with the carbon pair distances.
Three independent measurements of the scale, frame by frame:
  1. coordinates: 1st / 2nd / 3rd C-C neighbour peaks (graphene 1.42 / 2.46 / 2.84 A; ratios sqrt3 and 2 check that
     the extracted positions form an undistorted lattice);
  2. raw video, independently of the coordinate extraction: radius of the graphene {10-10} (d = 2.130 A) and {11-20}
     (d = 1.230 A) reflections in the frame's power spectrum;
  3. direction dependence of the nearest-neighbour distance (scan distortion: x vs y scale, shear).
Run: python pixel_scale.py   -> scale.json and printed summary"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
D = HERE.parent / "repo" / "2. Physics Discovery" / "2.2 Graphen Force-Field Discovery" / "data"
A_CC, A_LAT = 1.42, 2.46                       # graphene C-C bond and lattice constant, A
D100, D110 = A_LAT * np.sqrt(3) / 2, A_LAT / 2   # 2.130 A and 1.230 A
NOMINAL = 160.0 / 512


def peak(v, lo, hi, bins=200):
    """centre of the strongest histogram peak in [lo, hi], refined by a local mean"""
    v = v[(v > lo) & (v < hi)]
    h, e = np.histogram(v, bins=bins, range=(lo, hi)); m = 0.5 * (e[1:] + e[:-1])
    c = m[h.argmax()]; w = (hi - lo) / 20
    return float(np.median(v[np.abs(v - c) < w]))


def coord_scale(xy):
    t = cKDTree(xy); d, j = t.query(xy, k=13)
    d1 = peak(d[:, 1:4].ravel(), 5.0, 12.0)                        # 1st neighbours, px (shells seen at ~8.5 / ~15.5 px)
    allp = d[:, 1:].ravel()
    d2 = peak(allp, 1.55 * d1, 1.85 * d1); d3 = peak(allp, 1.9 * d1, 2.15 * d1)
    coord = float(np.median((d[:, 1:] < 1.3 * d1).sum(1)))         # 3 = honeycomb (atoms), 6 = triangular (hexagon centres)
    v = xy[j[:, 1:4]] - xy[:, None, :]; r = np.linalg.norm(v, axis=-1)   # direction dependence of 1st neighbours
    ok = np.abs(r - d1) < 0.25 * d1; ang = np.arctan2(v[..., 1], v[..., 0])[ok] % np.pi; rr = r[ok]
    A = np.c_[np.ones_like(ang), np.cos(2 * ang), np.sin(2 * ang)]; c, *_ = np.linalg.lstsq(A, rr, rcond=None)
    aniso = float(np.hypot(c[1], c[2]) / c[0]); axis = float(np.degrees(0.5 * np.arctan2(c[2], c[1])))
    return d1, d2, d3, aniso, axis, coord


def fft_scale(img):
    """radius (px^-1) of the two graphene reflection rings, from the azimuthally strongest spots"""
    im = img - img.mean(); n = im.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fftshift(np.fft.fft2(im * w))) ** 2
    y, x = np.indices(P.shape) - n // 2; q = np.hypot(x, y) / n             # cycles per px
    out = []
    q100 = None
    for lo, hi in ((0.04, 0.12), (None, None)):                             # {10-10}: any period 8-25 px
        if lo is None:
            lo, hi = 0.95 * np.sqrt(3) * q100, 1.05 * np.sqrt(3) * q100      # {11-20} sits at sqrt(3) x {10-10}
        band = (q > lo) & (q < hi)
        thr = np.percentile(P[band], 99.8); sel = band & (P >= thr)          # the 6 spots of the ring
        qq = float(np.average(q[sel], weights=P[sel])); out.append(qq)
        if q100 is None: q100 = qq
    return out


if __name__ == "__main__":
    C = np.load(D / "3DStack13-1-coord.npy", allow_pickle=True).item()
    E = np.load(D / "3DStack13-1-exp.npy")[..., 0]
    rows = []
    for f in sorted(C):
        a = np.asarray(C[f], float); xy = a[a[:, 2] == 0, :2]
        d1, d2, d3, an, ax, co = coord_scale(xy)
        q100, q110 = fft_scale(E[f])
        rows.append(dict(frame=int(f), n_C=int(len(xy)), d1_px=d1, d2_px=d2, d3_px=d3, r21=d2 / d1, r31=d3 / d1,
                         aniso=an, aniso_axis_deg=ax, coordination=co, scale_nn=A_CC / d1, scale_2nd=A_LAT / d2, scale_3rd=2 * A_CC / d3,
                         scale_fft100=D100 * q100, scale_fft110=D110 * q110))
    json.dump(rows, open(HERE / "scale.json", "w"), indent=0)
    k = lambda key: np.array([r[key] for r in rows])
    print("nominal scale %.4f A/px" % NOMINAL)
    for key in ("scale_nn", "scale_2nd", "scale_3rd", "scale_fft100", "scale_fft110"):
        v = k(key); print("%-13s median %.4f A/px  (frames %.4f-%.4f, sd %.4f)  -> %+.1f %% vs nominal" % (key, np.median(v), v.min(), v.max(), v.std(), 100 * (np.median(v) / NOMINAL - 1)))
    print("ratios d2/d1 %.4f (sqrt3 %.4f), d3/d1 %.4f (2)" % (np.median(k("r21")), np.sqrt(3), np.median(k("r31"))))
    print("1st-neighbour anisotropy %.2f %% (axis %.0f deg, frames %.2f-%.2f %%)" % (100 * np.median(k("aniso")), np.median(k("aniso_axis_deg")), 100 * k("aniso").min(), 100 * k("aniso").max()))
    print("coordination (neighbours within 1.3 d1): median %.1f" % np.median(k("coordination")))
    sf = np.median(k("scale_fft110"))
    print("nn peak %.3f px -> C-C %.3f A at the nominal scale, %.3f A at the FFT scale (graphene 1.42)" % (np.median(k("d1_px")), np.median(k("d1_px")) * NOMINAL, np.median(k("d1_px")) * sf))
    print("2nd-shell peak %.3f px -> %.3f A at the FFT scale (graphene 2.46)" % (np.median(k("d2_px")), np.median(k("d2_px")) * sf))
    v = k("scale_fft100"); print("trend over frames (fft100): first 10 %.4f, last 10 %.4f" % (np.median(v[:10]), np.median(v[-10:])))
