"""Are the pristine-region atoms that vanish in patches (rejected by pristine_sputter.py) real holes or finder misses?

Motivation: in Susi et al. 2016 (figshare c.3311946, 12C 100 kV, ~3 s frames) a knock-on vacancy in clean graphene
mostly grows into a dark multi-atom hole within 1-2 frames. Our frames last 33.5 s, so a real knock-on would show as a
patch of missing atoms, which the isolation filter of pristine_sputter.py removes.
Test: image intensity at each lost atom's position in frames t+1 and t+2 (Gaussian-smoothed, sigma 2 px), normalised
between vacuum (1st percentile of the frame) and the median at detected C positions: ~0 = hole, ~1 = atom still there.
Lost atoms are grouped into clusters (same t, single linkage 3 Å). A cluster counts as a hole if its median
normalised intensity is < HOLE_THR in both frames.
Output hole_check.json, hole_check.png (crops of the hole clusters). Usage (from ff22/): python hole_check.py"""
import json, numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from common import load

R_BOND, R_SI, R_EDGE, R_MATCH, MARGIN, HOLE_THR = 1.75, 5.0, 4.0, 0.7, 3.0, 0.35
S, F = load(); z = np.load("track.npz", allow_pickle=True); R, cls, to0, PX = list(z["R"]), list(z["cls"]), z["to0"], float(z["PX"])
T = len(R); Sm = [gaussian_filter(s.astype(float), 2) for s in S]


def to_raw(t, pts):  # frame-0 registered coords (Å) -> raw pixel (row, col) of frame t
    M = to0[t]; return ((pts - M[2]) @ np.linalg.inv(M[:2])) / PX


def norm_int(t, pts):
    im = Sm[t]; vac = np.percentile(im, 1)
    atom = np.median(map_coordinates(im, (F[t][F[t][:, 2] == 0][:, :2]).T, order=1))
    return (map_coordinates(im, to_raw(t, pts).T, order=1) - vac) / (atom - vac)


def inside(t, pts):
    r = to_raw(t, pts) * PX; L = 512 * PX; return np.all((r > MARGIN) & (r < L - MARGIN), axis=1)


lost = []
for t in range(T - 2):
    x, c = R[t], cls[t]; tr = cKDTree(x)
    nb = [[j for j in l if j != i] for i, l in enumerate(tr.query_ball_point(x, R_BOND))]
    deg = np.array([len(l) for l in nb]); is_c = c == 0
    ok3 = is_c & (deg == 3) & np.array([all(is_c[j] for j in l) for l in nb])
    good = ok3 & np.array([all(ok3[j] for j in l) for l in nb])
    si = x[c == 1]; edge = x[deg < 3]
    if len(si): good &= cKDTree(si).query(x)[0] > R_SI
    if len(edge): good &= cKDTree(edge).query(x)[0] > R_EDGE
    good &= inside(t + 1, x) & inside(t + 2, x)
    d1 = cKDTree(R[t + 1]).query(x)[0]; d2 = cKDTree(R[t + 2]).query(x)[0]
    idx = np.where(good & (d1 > R_MATCH) & (d2 > R_MATCH))[0]
    if not len(idx): continue
    p = x[idx]; i1, i2 = norm_int(t + 1, p), norm_int(t + 2, p)
    # later persistence: still no atom within R_MATCH in frames t+3.. (as long as inside the field)
    later = []
    for k, pk in enumerate(p):
        n_ok = 0; n_in = 0
        for u in range(t + 3, T):
            if not inside(u, pk[None])[0]: continue
            n_in += 1; n_ok += cKDTree(R[u]).query(pk)[0] > R_MATCH
        later.append((n_ok, n_in))
    for k in range(len(idx)): lost.append(dict(t=t, x=p[k].tolist(), i1=float(i1[k]), i2=float(i2[k]), later=later[k]))

clusters = []
for t in sorted({l["t"] for l in lost}):
    L = [l for l in lost if l["t"] == t]; P = np.array([l["x"] for l in L])
    pairs = cKDTree(P).query_pairs(3.0, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))) if len(pairs) else coo_matrix((len(P), len(P)))
    nc, lab = connected_components(g, directed=False)
    for k in range(nc):
        m = [L[i] for i in np.where(lab == k)[0]]
        i1 = float(np.median([a["i1"] for a in m])); i2 = float(np.median([a["i2"] for a in m]))
        pers = [a["later"][0] / a["later"][1] for a in m if a["later"][1]]
        clusters.append(dict(t=t, n=len(m), center=np.mean([a["x"] for a in m], 0).round(1).tolist(), i1=i1, i2=i2,
                             persist_later=float(np.mean(pers)) if pers else None, hole=bool(i1 < HOLE_THR and i2 < HOLE_THR)))
holes = [c for c in clusters if c["hole"]]
print(f"lost pristine atoms {len(lost)} in {len(clusters)} clusters; intensity i1 median {np.median([l['i1'] for l in lost]):.2f}")
print(f"hole clusters (both frames < {HOLE_THR}): {len(holes)}, atoms in them {sum(c['n'] for c in holes)}")
for c in sorted(clusters, key=lambda c: (c["t"], -c["n"])):
    print(f"t {c['t']:2d} n {c['n']:3d} at {c['center']}  I(t+1) {c['i1']:.2f} I(t+2) {c['i2']:.2f}  "
          f"later empty {c['persist_later'] if c['persist_later'] is None else round(c['persist_later'], 2)}  {'HOLE' if c['hole'] else ''}")
json.dump(dict(params=dict(HOLE_THR=HOLE_THR, R_MATCH=R_MATCH), n_lost=len(lost), clusters=clusters), open("hole_check.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
show = sorted(clusters, key=lambda c: c["i1"])[:8] + sorted(clusters, key=lambda c: -c["i1"])[:4]
fig, ax = plt.subplots(3, len(show), figsize=(1.6 * len(show), 5))
for j, c in enumerate(show):
    for i, u in enumerate((c["t"], c["t"] + 1, c["t"] + 2)):
        rc = to_raw(u, np.array([c["center"]]))[0].astype(int); h = 40
        r0, c0 = np.clip(rc - h, 0, 512 - 2 * h)
        ax[i, j].imshow(Sm[u][r0:r0 + 2 * h, c0:c0 + 2 * h], cmap="gray", vmin=np.percentile(Sm[u], 1), vmax=np.percentile(Sm[u], 99.5))
        ax[i, j].plot(rc[1] - c0, rc[0] - r0, "r+", ms=8); ax[i, j].axis("off")
    ax[0, j].set_title(f"t{c['t']} n{c['n']}\nI {c['i1']:.2f}", fontsize=7)
fig.tight_layout(); fig.savefig("hole_check.png", dpi=110)
