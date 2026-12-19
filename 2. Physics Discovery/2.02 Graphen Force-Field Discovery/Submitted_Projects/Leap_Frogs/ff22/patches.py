"""Aligned, averaged experimental patches around embedded 3-fold Si and around lattice C (far from Si).
Patch frame: centre atom at origin, one neighbour along +u (3-fold symmetric sites, so the 120° ambiguity is harmless).
Embedded = Si with 3 C within 1.9 Å, each of those C has 2 further C, and >= 9 C within 3.2 Å of Si (full second shell)."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from common import load, PX
H, STEP = 6.0, 0.08  # half-width Å, grid step Å
U = np.arange(-H, H + 1e-9, STEP); UU, VV = np.meshgrid(U, U, indexing="ij")

def sample(img, c, phi):
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    P = c[:, None, None] + np.einsum("ij,jab->iab", R, np.stack([UU, VV]))
    return map_coordinates(img, P / PX, order=3, mode="nearest")

def orientation(xy, k, nb):
    th = np.arctan2(*(xy[nb] - xy[k]).T[::-1]) if False else np.arctan2((xy[nb] - xy[k])[:, 1], (xy[nb] - xy[k])[:, 0])
    return np.angle(np.exp(3j * th).mean()) / 3

def collect(frames, max_lattice=4000, seed=0, min_shell2=9, rb=1.9):
    S, F = load(); rng = np.random.default_rng(seed)
    si_p, si_meta, c_p = [], [], []
    for t in frames:
        xy = F[t][:, :2] * PX; cl = F[t][:, 2].astype(int); tr = cKDTree(xy); img = S[t]
        Ccoord = np.array([sum(1 for n in tr.query_ball_point(p, 1.9) if cl[n] == 0) - (cl[i] == 0) for i, p in enumerate(xy)])
        si = np.where(cl == 1)[0]; dsi = cKDTree(xy[si]).query(xy)[0] if len(si) else np.full(len(xy), 99)
        edge = (xy.min(1) < H + 1) | (xy.max(1) > 512 * PX - H - 1)
        for k in si:
            if edge[k]: continue
            nb = [n for n in tr.query_ball_point(xy[k], rb) if n != k]
            if len(nb) != 3 or any(cl[n] != 0 for n in nb) or any(Ccoord[n] < 2 for n in nb): continue
            if len(tr.query_ball_point(xy[k], 3.2)) - 1 < min_shell2: continue
            si_p.append(sample(img, xy[k], orientation(xy, k, nb))); si_meta.append((t, k))
        cand = np.where((cl == 0) & (dsi > 8) & (Ccoord == 3) & ~edge)[0]
        for k in rng.choice(cand, min(len(cand), max_lattice // len(frames) + 1), replace=False):
            nb = [n for n in tr.query_ball_point(xy[k], 1.9) if n != k]
            if len(tr.query_ball_point(xy[k], 3.2)) - 1 < 9: continue
            c_p.append(sample(img, xy[k], orientation(xy, k, nb)))
    return np.array(si_p), np.array(si_meta), np.array(c_p)

if __name__ == "__main__":
    import sys
    tag, ms, rb = (sys.argv[1], int(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else ("", 9, 1.9)
    si, meta, cc = collect(range(50), min_shell2=ms, rb=rb)
    print(tag, "3-fold Si instances:", len(si), "in", len(set(meta[:, 0])), "frames; lattice C patches:", len(cc))
    np.savez_compressed(f"exp_patches{tag}.npz", si=si, meta=meta, c=cc, U=U)
