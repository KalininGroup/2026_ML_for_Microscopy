"""TEM-view's side of track B: the same measurements, made the same way, on TEM-view's own Si-doped graphene at the real settings.

A honeycomb sheet (a = 2.46 Å) with a few substitutional Si atoms is loaded into TEM-view and imaged in HAADF with the pixel size of
the real data. TEM-view only offers 80, 200 and 300 kV, not the real 100 kV, so we use 80 kV and scale the convergence and the inner
detector angle by the ratio of the wavelengths (1.128), which keeps the probe and the detector the same size in reciprocal space:
33.9 mrad and 90 mrad instead of 30 and 80. For each trial source size we measure what
calib37.trackb measures on the real frames: the Si/C peak ratio (as a Z exponent) and the width of the mean carbon column.

    python -m calib37.trackb_twin        # -> results/trackb_twin.json (needs results/trackb.json for the pixel size)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import trackb as B
from . import twin as T

RES = B.RES


def sheet(nx=16, ny=10, si_every=37):
    """Graphene with substitutional Si: positions in Å, and labels 0 = C, 1 = Si."""
    a = 2.46
    a1, a2 = np.array([a, 0.0]), np.array([a / 2, a * math.sqrt(3) / 2])
    basis = [np.zeros(2), (a1 + a2) / 3]
    pts = [i * a1 + j * a2 + b for i in range(nx) for j in range(ny) for b in basis]
    pts = np.array(pts)
    pts -= pts.mean(0)
    lab = np.zeros(len(pts), int)
    centre = np.argsort(np.hypot(*pts.T))
    lab[centre[3::si_every][:6]] = 1  # a few Si, away from the edges
    return pts, lab


def mean_column(img, atoms_px, px, r_max=0.75):
    """The mean image of the columns at the given (row, col) positions, each window shifted by its sub-pixel offset first,
    and the FWHM of an isotropic Gaussian plus a constant fitted within r_max of the centre (the next atom is 1.42 Å away)."""
    from scipy import optimize
    R = int(math.ceil(1.2 / px)) + 2
    H, W = img.shape
    acc, n = np.zeros((2 * R + 1, 2 * R + 1)), 0
    for row, col in atoms_px:
        y0, x0 = int(math.floor(row)), int(math.floor(col))
        if y0 - R - 1 < 0 or x0 - R - 1 < 0 or y0 + R + 2 >= W or x0 + R + 2 >= H:
            continue
        win = img[y0 - R - 1:y0 + R + 2, x0 - R - 1:x0 + R + 2]
        win = ndimage.shift(win, (-(row - y0), -(col - x0)), order=1, mode="nearest")[1:-1, 1:-1]
        acc += win
        n += 1
    m = acc / max(n, 1)
    yy, xx = (np.mgrid[:2 * R + 1, :2 * R + 1] - R) * px
    rr = np.hypot(yy, xx)
    sel = rr <= r_max
    f = lambda q: (q[0] + q[1] * np.exp(-0.5 * rr[sel] ** 2 / q[2] ** 2)) - m[sel]
    sol = optimize.least_squares(f, [m[sel].min(), m.max() - m[sel].min(), 0.3])
    return float(2.3548 * abs(sol.x[2])), n


def real_side(stack, coords, px_frames):
    out = []
    for img, atoms, px in zip(stack, coords, px_frames):
        out.append(mean_column(img, atoms[atoms[:, 2] == 0][:, :2], px)[0])
    return np.array(out)


def twin_atoms(img, box):
    """Columns of the twin's graphene inside a clean monolayer box (rows r0:r1, columns c0:c1): local maxima at least 5 px apart;
    the dopant is the one far brighter than the rest."""
    sm = ndimage.gaussian_filter(img, 0.5)
    r0, r1, c0, c1 = box
    peaks = (sm == ndimage.maximum_filter(sm, size=5)) & (sm > np.percentile(sm[r0:r1, c0:c1], 60))
    ys, xs = np.nonzero(peaks)
    keep = (ys >= r0) & (ys < r1) & (xs >= c0) & (xs < c1)
    ys, xs = ys[keep], xs[keep]
    h = sm[ys, xs]
    lab = (h > 2.0 * np.median(h)).astype(int)
    # sub-pixel centres, as the real coordinates are: a parabola through the peak and its neighbours on each axis
    fy = np.array([0.5 * (sm[y - 1, x] - sm[y + 1, x]) / (sm[y - 1, x] - 2 * sm[y, x] + sm[y + 1, x]) for y, x in zip(ys, xs)])
    fx = np.array([0.5 * (sm[y, x - 1] - sm[y, x + 1]) / (sm[y, x - 1] - 2 * sm[y, x] + sm[y, x + 1]) for y, x in zip(ys, xs)])
    return np.column_stack([ys + np.clip(fy, -0.5, 0.5), xs + np.clip(fx, -0.5, 0.5), lab]).astype(float)


def main():
    tb = json.loads((RES / "trackb.json").read_text())
    stack, coords = B.load()
    px_frames = [B.PX_NOM * f["magCal"] for f in tb["per_frame"]]
    px = float(np.median(px_frames))
    real_fwhm = real_side(stack, coords, px_frames)
    t = T.tem()
    fov_nm = 224 * px / 10
    lam = lambda kV: 12.2643 / math.sqrt(kV * 1e3 * (1 + 0.97845e-6 * kV * 1e3))
    scale = lam(80) / lam(100)
    conv = 30 * scale
    box = (4, 100, 60, 185)  # monolayer, clear of the hole and the bilayer edge in TEM-view's graphene at this field
    # two stand-ins bracket the real optics: the probe matched in reciprocal space (the detector then starts at 101 mrad,
    # three times the convergence), or the detector matched (90 mrad, so a 30.1 mrad probe)
    stand_ins = {"probe matched": 30 * scale, "detector matched": 80 * scale / 3}
    rows = []
    for name, conv in stand_ins.items():
        for s in [0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
            t.set_profile({**T.base_profile(), "sourceSize": s, "corrector": True})
            t.set(mode="stem", specimen="gr", kV=80, corrector=True, realistic=False, detector="haadf", fov_nm=fov_nm, defocus_nm=0,
                  convergence_mrad=conv)
            a = t.acquire()
            img = np.array(a.arrays["image"], float)
            p_tw = a.calibration["pixel_A"]
            atoms = twin_atoms(img, box)
            z = B.zcontrast(img, atoms, p_tw)
            fw, _ = mean_column(img, atoms[atoms[:, 2] == 0][:, :2], p_tw)
            rows.append(dict(stand_in=name, convergence_mrad=conv, detector_mrad=t.state()["detector_mrad"], sourceSize=s, pixel_A=p_tw,
                             fwhm_A=fw, z_exponent=z["exponent"] if z else None, z_exponent_integrated=z["exponent_integrated"] if z else None,
                             si_c_ratio=z["ratio"] if z else None, n_si=z["n_si"] if z else 0, n_c=int((atoms[:, 2] == 0).sum())))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    res = dict(pixel_A_real=px, stand_in=dict(kV=80, versions=stand_ins,
                                              why="TEM-view offers 80, 200 or 300 kV and sets the HAADF inner angle to three times the "
                                                  "convergence angle; the real data are at 100 kV, 30 mrad, inner angle 80 mrad"),
               real_fwhm_A=dict(mean=float(np.nanmean(real_fwhm)), sd=float(np.nanstd(real_fwhm, ddof=1)), per_frame=[float(x) for x in real_fwhm]),
               real_z_exponent=tb["z_exponent"], real_z_exponent_integrated=tb["z_exponent_integrated"], twin=rows)
    target = res["real_fwhm_A"]["mean"]
    res["sharpest_twin_fwhm_A"] = {n: min(r["fwhm_A"] for r in rows if r["stand_in"] == n) for n in stand_ins}
    res["twin_can_match_sharpness"] = any(v <= target for v in res["sharpest_twin_fwhm_A"].values())
    (RES / "trackb_twin.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("twin", "real_fwhm_A")}, indent=1)[:2000])
    print("real column FWHM", round(target, 3), "+-", round(res["real_fwhm_A"]["sd"], 3))


if __name__ == "__main__":
    main()
