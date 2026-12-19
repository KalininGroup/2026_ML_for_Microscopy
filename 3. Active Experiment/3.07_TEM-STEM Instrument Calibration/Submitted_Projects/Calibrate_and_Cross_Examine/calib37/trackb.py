"""Track B on real data: the organisers' own HAADF-STEM video of Si-doped graphene.

Data: 50 frames of Si-doped graphene, Nion UltraSTEM 200 at 100 kV, nominal convergence semi-angle 30 mrad, HAADF inner angle
80 mrad, about 33.5 s per frame, 512 x 512 pixels, with the atom positions and C/Si labels extracted by the authors. The challenge
notebook gives a 16 nm field of view (0.3125 Å per pixel), which is taken as the nominal scale here; the graphene lattice says
otherwise (see the report). Kalinin, Dyck, Jesse and Ziatdinov, Science Advances 7, eabd5084 (2021), arXiv:2006.10267; mirrored
for challenge 2.2 of this hackathon. `scripts/get_graphene.sh` fetches it.

Three questions, each answered on every frame so that the spread between frames is the honest uncertainty:
1. Scan geometry: the magnification, scan aspect and shear that turn the image's C-C bonds into graphene's 1.42 Å bonds at 60°.
2. Z-contrast: the HAADF brightness of a Si atom over a C atom, as an exponent n in Z^n, against TEM-view's own.
3. Sharpness: how large a source size TEM-view needs to reproduce the real image's fall-off of Bragg-peak amplitudes.

    python -m calib37.trackb            # -> results/trackb.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "external" / "graphene"
PX_NOM = 160.0 / 512  # Å
BOND = 2.46 / math.sqrt(3)  # graphene C-C bond, Å (a = 2.46 Å)
Z_SI, Z_C = 14, 6


def load(folder=DATA):
    stack = np.load(folder / "3DStack13-1-exp.npy")[..., 0].astype(float)
    coords = np.load(folder / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    return stack, [coords[k] for k in sorted(coords)]


# ----------------------------------------------------------------------------------------------- 1. scan geometry
def approx_pixel(img):
    """A first look at the scale: the radius of the six strongest Fourier peaks is graphene's {100} spacing, 2.13 Å."""
    a = img - img.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])))))
    c = a.shape[0] // 2
    yy, xx = np.indices(F.shape)
    k = np.hypot(yy - c, xx - c)
    F[k < 12] = 0
    top = np.argsort(F.ravel())[::-1][:6]
    period = a.shape[0] / np.median(k.ravel()[top])
    return (2.46 * math.sqrt(3) / 2) / period  # Å per pixel


def bonds(atoms, px0):
    """C-C bond vectors (dx, dy) in image pixels: neighbours within 25 % of 1.42 Å at the first-look scale."""
    c = atoms[atoms[:, 2] == 0][:, :2]
    tree = cKDTree(c)
    L0 = BOND / px0
    pairs = np.array(sorted(tree.query_pairs(1.25 * L0)))
    d = c[pairs[:, 1]] - c[pairs[:, 0]]
    L = np.hypot(d[:, 0], d[:, 1])
    d = d[L > 0.75 * L0]
    return np.stack([d[:, 1], d[:, 0]], 1)  # (dx = column, dy = row), as TEM-view's scan convention


def fit_geometry(vec, mag0=1.0, bound=0.3):
    """magCal, scanAspect a, shear γ (deg), rotation θ: the specimen vector of an image vector d is
    p·magCal·(dx + tanγ·dy, a·dy), and each bond must be 1.42 Å long at θ + k·60°."""
    def spec(q, v):
        mag, a, g, th = q
        t = math.tan(math.radians(g))
        return PX_NOM * mag * np.stack([v[:, 0] + t * v[:, 1], a * v[:, 1]], 1)

    def res(q):
        s = spec(q, vec)
        ang = np.arctan2(s[:, 1], s[:, 0])
        k = np.round((ang - q[3]) / (math.pi / 3))
        tgt = BOND * np.stack([np.cos(q[3] + k * math.pi / 3), np.sin(q[3] + k * math.pi / 3)], 1)
        return (s - tgt).ravel()
    best = None
    for th0 in np.radians(np.arange(0, 60, 7.5)):
        sol = optimize.least_squares(res, [mag0, 1.0, 0.0, th0], loss="soft_l1", f_scale=0.05, x_scale=[0.01, 0.01, 0.5, 0.05],
                                     bounds=([mag0 * (1 - bound), 0.8, -10, -1], [mag0 * (1 + bound), 1.2, 10, 2.1]))
        if best is None or sol.cost < best.cost:
            best = sol
    mag, a, g, th = best.x
    r = best.fun.reshape(-1, 2)
    return dict(magCal=float(mag), scanAspect=float(a), scanShear=float(g), rotation_deg=float(math.degrees(th) % 60),
                bond_rms_A=float(np.sqrt(np.median(np.sum(r ** 2, 1)))), n_bonds=int(len(vec)))


# ----------------------------------------------------------------------------------------------- 2. Z-contrast
def zcontrast(img, atoms, px):
    """Peak brightness above the local background for each atom. The background is the darkest point of the smoothed
    image 0.9 to 1.6 Å from the atom, where the hollow sites of the hexagons are."""
    sm = ndimage.gaussian_filter(img, 1.0)
    H, W = img.shape
    rin, rout, rpk = 0.9 / px, 1.6 / px, 0.45 / px
    out = []
    yy, xx = np.mgrid[-int(rout) - 1:int(rout) + 2, -int(rout) - 1:int(rout) + 2]
    rr = np.hypot(yy, xx)
    ring, core = (rr >= rin) & (rr <= rout), rr <= rpk
    for row, col, cls in atoms:
        y, x = int(round(row)), int(round(col))
        if y - rout - 1 < 0 or x - rout - 1 < 0 or y + rout + 2 > H or x + rout + 2 > W:
            continue
        win = sm[y + yy.min():y + yy.max() + 1, x + xx.min():x + xx.max() + 1]
        raw = img[y + yy.min():y + yy.max() + 1, x + xx.min():x + xx.max() + 1]
        disk = rr <= 0.7 / px
        bg = win[ring].min()
        out.append((int(cls), float(win[core].max() - bg), float((raw[disk] - bg).sum())))
    a = np.array(out).reshape(-1, 3)
    si, c = a[a[:, 0] == 1], a[a[:, 0] == 0]
    if len(si) == 0 or len(c) == 0:
        return None
    ratio = float(np.median(si[:, 1]) / np.median(c[:, 1]))
    ratio_int = float(np.median(si[:, 2]) / np.median(c[:, 2]))
    lz = math.log(Z_SI / Z_C)
    return dict(n_si=int(len(si)), n_c=int(len(c)), ratio=ratio, exponent=float(math.log(ratio) / lz),
                ratio_integrated=ratio_int, exponent_integrated=float(math.log(max(ratio_int, 1e-9)) / lz))


# ----------------------------------------------------------------------------------------------- 3. sharpness
GRAPHENE_G = {1: 1 / (2.46 * math.sqrt(3) / 2), 2: 1 / (2.46 / 2), 3: 1 / (2.46 * math.sqrt(3) / 4)}  # |g| of {100}, {110}, {200}, 1/Å


def bragg_orders(img, px, pad=2):
    """Mean amplitude of the six Bragg peaks of each order, found near the expected radius."""
    a = img - img.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    N = a.shape[0] * pad
    F = np.abs(np.fft.fftshift(np.fft.fft2(a * w, s=(N, N))))
    c = N // 2
    yy, xx = np.indices(F.shape)
    k = np.hypot(yy - c, xx - c) / (N * px)  # 1/Å, for the pixel size given
    loc = F == ndimage.maximum_filter(F, size=2 * pad + 1)
    out = {}
    for order, g in GRAPHENE_G.items():
        sel = loc & (np.abs(k - g) < 0.06 * g)
        vals = np.sort(F[sel])[::-1][:6]
        out[order] = float(vals.mean()) if len(vals) == 6 else float("nan")
    return out


def twin_orders(source_size, kV=100, conv=30.0, profile=None, root=None):
    """The same Bragg-peak orders from TEM-view's own graphene at the real settings, for one source size."""
    from . import twin as T
    t = T.tem()
    pr = {**(profile or T.base_profile()), "sourceSize": float(source_size), "corrector": True}
    t.set_profile(pr)
    t.set(mode="stem", specimen="gr", kV=kV, corrector=True, fov_nm=7.0, detector="haadf", convergence_mrad=conv, defocus_nm=0)
    img = np.array(t.acquire().arrays["image"], float)
    return bragg_orders(img, 70.0 / img.shape[0]), img


def main():
    stack, coords = load()
    rows = []
    px0 = float(np.median([approx_pixel(img) for img in stack]))  # one first-look scale for all frames
    print(f"first look: {px0:.4f} Å per pixel from the graphene lattice, against {PX_NOM:.4f} for a 16 nm field")
    for i, (img, atoms) in enumerate(zip(stack, coords)):
        g = fit_geometry(bonds(atoms, px0), mag0=px0 / PX_NOM)
        g["fov_nm"] = PX_NOM * g["magCal"] * img.shape[1] / 10
        px = PX_NOM * g["magCal"]
        z = zcontrast(img, atoms, px)
        b = bragg_orders(img, px)
        rows.append(dict(frame=i, **g, z=z, bragg=b, ratio_110_100=b[2] / b[1], ratio_200_100=b[3] / b[1]))
        print(f"frame {i:2d}: px {PX_NOM * g['magCal']:.4f} Å fov {g['fov_nm']:.2f} nm aspect {g['scanAspect']:.4f} shear {g['scanShear']:+.3f} rot {g['rotation_deg']:.2f} "
              f"bonds {g['n_bonds']} rms {g['bond_rms_A']:.3f} Å | Si/C {z['ratio'] if z else float('nan'):.2f} n {z['exponent'] if z else float('nan'):.2f} "
              f"| A110/A100 {rows[-1]['ratio_110_100']:.3f}", flush=True)
    good = [r for r in rows if r["bond_rms_A"] < 0.2]
    stat = lambda k, rs=None: (lambda v: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), min=float(np.min(v)), max=float(np.max(v)),
                                             n=len(v)))([r[k] for r in (rs if rs is not None else good)])
    zs = [r["z"]["exponent"] for r in rows if r["z"]]
    zi = [r["z"]["exponent_integrated"] for r in rows if r["z"]]
    out = dict(source="Kalinin, Dyck, Jesse and Ziatdinov, Sci. Adv. 7, eabd5084 (2021); Nion UltraSTEM 200, 100 kV, 30 mrad, HAADF from 80 mrad",
               frames=len(rows), geometry={k: stat(k) for k in ("magCal", "fov_nm", "scanAspect", "scanShear", "rotation_deg", "bond_rms_A")},
               z_exponent=dict(mean=float(np.mean(zs)), sd=float(np.std(zs, ddof=1)), n_frames=len(zs),
                               n_si=int(sum(r["z"]["n_si"] for r in rows if r["z"]))),
               z_exponent_integrated=dict(mean=float(np.mean(zi)), sd=float(np.std(zi, ddof=1))),
               ratio_110_100=stat("ratio_110_100", rows), ratio_200_100=stat("ratio_200_100", rows),
               first_look_px=px0, geometry_frames_used=len(good), geometry_frames_excluded=[r["frame"] for r in rows if r["bond_rms_A"] >= 0.2],
               per_frame=rows)
    RES.mkdir(exist_ok=True)
    (RES / "trackb.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_frame"}, indent=1))


if __name__ == "__main__":
    main()
