"""Start structure for beam_md.py taken from the first frame of the movie ("same start as the film").

A 640-atom periodic graphene cell (2 x 2 copies of models/pristine.extxyz, 39.5 x 42.8 A) is laid over a region of
frame 1. An affine map film -> cell is fitted so that the film's atoms fall on the ideal lattice sites; then every site
takes what the film shows there: Si where the finder has Si, C where it has C, a vacancy where it has nothing and the
image is dark (holes). Sites without a found atom but with a bright image (contamination, finder misses) are filled
with C. Only the occupancy pattern comes from the film; positions are the ideal lattice (the relaxation in beam_md.py
follows). The cell is periodic, so the pattern is cut at the cell edge.

  python film_start.py [row col]      centre of the region in px (default 215 161)
-> models/film_start.extxyz, film_start.json (map film px -> cell A, counts), film_start.png
"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from ase.io import read, write
from common import load, PX

RC, CC = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (215.0, 161.0)
S, F = load(); f = F[0]; rng = np.random.default_rng(0)
a = read("models/pristine.extxyz").repeat((2, 2, 1)); L = a.cell.diagonal()[:2]; P = a.positions[:, :2] % L
site = cKDTree(P, boxsize=L)
film = np.c_[f[:, 1], -f[:, 0]] * PX; c0 = np.array([CC, -RC]) * PX  # x = column, y = -row (y up, as in the cell)

def bond_angle(p):  # bond direction modulo 60 degrees
    d, i = cKDTree(p).query(p, k=4); ok = (d[:, 1:] > 1.1) & (d[:, 1:] < 1.75); v = (p[i[:, 1:]] - p[:, None])[ok]
    z = np.exp(1j * 6 * np.arctan2(v[:, 1], v[:, 0])).mean(); return np.degrees(np.angle(z)) / 6
th = np.radians(bond_angle(P) - bond_angle(film[np.linalg.norm(film - c0, axis=1) < 25])); c, s = np.cos(th), np.sin(th)
A = np.array([[c, -s], [s, c]])

def resid(q):  # min-image vector from each mapped point to its nearest site, and the site index
    d, j = site.query(q % L); v = (P[j] - q % L + L / 2) % L - L / 2; return v, j, d
near = film[np.linalg.norm(film - c0, axis=1) < 12]; best = (-1, None)
for tx in np.arange(0, 2.5, 0.1):  # translation by a grid search near the centre
    for ty in np.arange(0, 4.3, 0.1):
        b = L / 2 + (tx, ty); n = np.sum(resid((near - c0) @ A.T + b)[2] < 0.3)
        if n > best[0]: best = (n, b)
b = best[1]
for _ in range(4):  # affine refinement near the centre
    m = np.linalg.norm(film - c0, axis=1) < 12; q = (film[m] - c0) @ A.T + b; v, j, d = resid(q); ok = d < 0.45
    X = np.c_[film[m][ok] - c0, np.ones(ok.sum())]; sol = np.linalg.lstsq(X, (q + v)[ok], rcond=None)[0]; A, b = sol[:2].T, sol[2]
# The film lattice is distorted over 40 A (scan distortion), so one affine map is not enough: grow outwards from the
# centre, placing every atom with an affine map fitted to the already placed atoms within 6 A of it.
ftree = cKDTree(film); order = np.argsort(np.linalg.norm(film - c0, axis=1)); tgt = np.full(film.shape, np.nan); d = np.full(len(film), np.inf)
def local_map(p, src, dst):  # weighted affine from the given pairs, evaluated at p
    w = np.exp(-0.5 * (np.linalg.norm(src - p, axis=1) / 3.5) ** 2)[:, None]
    sol = np.linalg.lstsq(np.c_[src - p, np.ones(len(src))] * w, dst * w, rcond=None)[0]; return sol[2], sol[:2].T
order = [k for k in order if np.linalg.norm(film[k] - c0) < 36]
for it in range(30):  # repeated passes: atoms behind a hole are reached once their surroundings are placed
    new = 0
    for k in order:
        if np.isfinite(tgt[k, 0]): continue
        nb = [n for n in ftree.query_ball_point(film[k], 6.0) if np.isfinite(tgt[n, 0])]
        q = (film[k] - c0) @ A.T + b if (it == 0 and np.linalg.norm(film[k] - c0) < 10) else (local_map(film[k], film[nb], tgt[nb])[0] if len(nb) >= 6 else None)
        if q is None: continue
        v, _, dk = resid(q[None]); d[k] = dk[0]
        if dk[0] < (1.3 if f[k, 2] == 1 else 0.6): tgt[k] = q + v[0]; new += 1  # Si at hole edges sit off the sites
    if new == 0: break
placed = np.isfinite(tgt[:, 0]); q = np.where(placed[:, None], tgt, np.nan)
inside = placed & np.all((np.nan_to_num(q, nan=-1) >= 0) & (np.nan_to_num(q, nan=-1) < L), axis=1); j = np.zeros(len(film), int)
j[placed] = site.query(tgt[placed] % L)[1]; sv = np.linalg.svd(A, compute_uv=False)
ttree = cKDTree(tgt[placed]); fp = film[placed]; tp = tgt[placed]
def to_film(p):  # cell -> film with the local map of the 16 nearest placed atoms
    n = ttree.query(p, k=16)[1]; return local_map(p, tp[n], fp[n])[0]
corners = np.array([to_film(np.array(x, float)) for x in ([0, 0], [L[0], 0], L, [0, L[1]])]); cpx = np.c_[-corners[:, 1], corners[:, 0]] / PX
assert cpx.min() > 0 and cpx.max() < S.shape[1] - 1, f"cell leaves the image: {cpx.round(0)}"

# occupancy: nearest film atom per site (placed within 0.6 A of it, Si within 1.3 A)
kind = np.zeros(len(P), int); dist = np.full(len(P), np.inf)  # 0 nothing found, 1 C, 2 Si
for k in np.where(inside)[0][np.argsort(d[inside])[::-1]]:
    isSi = f[k, 2] == 1
    if not (kind[j[k]] == 2 and not isSi): kind[j[k]] = 2 if isSi else 1; dist[j[k]] = d[k]
# image level at each site: bright -> atom or contamination, dark -> hole
pf = np.array([to_film(p) for p in P]); rc = np.array([-pf[:, 1], pf[:, 0]]) / PX
lev = map_coordinates(gaussian_filter(S[0].astype(float), 0.45 / PX), rc, order=1, mode="nearest")
wide = map_coordinates(gaussian_filter(S[0].astype(float), 2.5 / PX), rc, order=1, mode="nearest")
tree = cKDTree(P, boxsize=L); nbs = [[n for n in tree.query_ball_point(p, 1.6) if n != i] for i, p in enumerate(P)]
full = np.array([all(kind[n] > 0 for n in nb) for nb in nbs]); muC = np.median(lev[(kind == 1) & full])
hole = np.percentile(wide, 2); thr = 0.5 * (muC + np.percentile(lev[kind == 0], 10)) if (kind == 0).any() else 0
fill = (kind == 0) & ((lev > thr) | (wide > np.median(wide[kind == 1]) * 1.3))
vac = (kind == 0) & ~fill
while True:  # atoms left with fewer than 2 neighbours (stray finds inside a hole) are removed
    lone = ~vac & (np.array([sum(not vac[n] for n in nb) for nb in nbs]) < 2)
    if not lone.any(): break
    vac |= lone; kind[lone] = 0

sym = np.array(["C"] * len(a), dtype=object); sym[kind == 2] = "Si"; a.set_chemical_symbols(list(sym))
z0 = np.median(a.positions[:, 2]); a.positions[kind == 2, 2] = z0 + rng.choice([-0.9, 0.9], int((kind == 2).sum()))
del a[np.where(vac)[0]]; a.info = dict(source="film frame 1"); write("models/film_start.extxyz", a)
out = dict(centre_row_col=[RC, CC], A=A.tolist(), b=b.tolist(), c0=c0.tolist(), strain_singular_values=sv.tolist(),
           rotation_deg=float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))), film_atoms_on_a_site_in_cell=int(inside.sum()),
           rms_to_site_A=float(np.sqrt(np.mean(d[inside] ** 2))), film_atoms_not_on_a_site=int(np.sum(np.isfinite(d) & (d >= 0.6))),
           cell_corners_row_col=cpx.round(1).tolist(), sites=len(P), n_C=int((sym[~vac] == "C").sum()),
           n_Si=int((kind == 2).sum()), si_site_distance_A=np.round(dist[kind == 2], 2).tolist(), vacancies=int(vac.sum()),
           filled_without_found_atom=int(fill.sum()), atoms=len(a))
json.dump(out, open("film_start.json", "w"), indent=1); print(out)

# check picture: film region with the cell outline and the found atoms; the start structure
fig, ax = plt.subplots(1, 2, figsize=(13, 6.6), dpi=120); lo, hi = np.percentile(S[0], [1, 99.7])
ax[0].imshow(S[0], cmap="gray", vmin=lo, vmax=hi); box = np.vstack([corners, corners[:1]])
ax[0].plot(box[:, 0] / PX, -box[:, 1] / PX, color="#2a9df4", lw=1.5)
ax[0].scatter(pf[kind == 2, 0] / PX, -pf[kind == 2, 1] / PX, s=120, facecolors="none", edgecolors="#f2a600", linewidths=1.4)
ax[0].scatter(pf[vac, 0] / PX, -pf[vac, 1] / PX, s=6, c="#e03131"); ax[0].scatter(pf[fill, 0] / PX, -pf[fill, 1] / PX, s=6, c="#40c057")
ax[0].set_title("film frame 1: cell outline, Si (orange), vacancies (red), filled sites (green)", fontsize=10)
keep = ~vac; ax[1].scatter(P[keep & (kind != 2), 0], P[keep & (kind != 2), 1], s=8, c="#3c4043")
ax[1].scatter(P[kind == 2, 0], P[kind == 2, 1], s=80, c="#f2a600", edgecolors="k"); ax[1].set_aspect("equal")
ax[1].set_xlim(0, L[0]); ax[1].set_ylim(0, L[1]); ax[1].set_title(f"start structure: {len(a)} atoms, {out['n_Si']} Si, {out['vacancies']} vacant sites", fontsize=10)
for x in ax: x.set_xticks([]); x.set_yticks([])
fig.tight_layout(); fig.savefig("film_start.png")
if len(sys.argv) > 3:  # diagnostic: placed (cyan) and unplaced (magenta) film atoms
    fig, ax = plt.subplots(figsize=(11, 11), dpi=110); ax.imshow(S[0], cmap="gray", vmin=lo, vmax=hi)
    reach = np.isfinite(d); ax.scatter(film[placed, 0] / PX, -film[placed, 1] / PX, s=7, c="c")
    un = ~placed & (np.linalg.norm(film - c0, axis=1) < 36); ax.scatter(film[un, 0] / PX, -film[un, 1] / PX, s=14, c="m")
    si_f = f[:, 2] == 1; ax.scatter(f[si_f, 1], f[si_f, 0], s=150, facecolors="none", edgecolors="#f2a600")
    ax.plot(box[:, 0] / PX, -box[:, 1] / PX, color="#2a9df4"); ax.set_xlim(0, 340); ax.set_ylim(420, 40); fig.tight_layout(); fig.savefig(sys.argv[3])

# map for the movie figure (beam_md_viz.py): film frame-1 position (row, col in A) of every display pixel of the cell
gx, gy = np.arange(0, L[0] + 1.0, 1.0), np.arange(0, L[1] + 1.0, 1.0)
G = np.array([[to_film(np.array([x, y])) for x in gx] for y in gy])  # (ny, nx, 2) film x, y
nx, ny = int(L[0] / PX), int(L[1] / PX); ix, iy = (np.arange(nx) + 0.5) * PX, (np.arange(ny) + 0.5) * PX
cc = np.meshgrid(iy, ix, indexing="ij"); fx = map_coordinates(G[..., 0], cc, order=1); fy = map_coordinates(G[..., 1], cc, order=1)
np.savez_compressed("film_start_map.npz", row_A=-fy, col_A=fx, L=L)
