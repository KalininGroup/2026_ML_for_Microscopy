"""Fill gaps of the RoMa cloud with fitted spheres: vote for sphere centres with the cloud normals, least-squares fit,
add visible sphere / substrate surface only where the cloud has no points.  usage: python fill.py roma.npy out.ply [gap_um]"""
import sys, os
from pathlib import Path
import numpy as np, open3d as o3d
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); os.environ.setdefault("EDMORE", str(HERE.parents[1] / "EDMORE"))
from cams import STAGE_R_SIGN

P = np.load(sys.argv[1]); gap = float(sys.argv[3]) if len(sys.argv) > 3 else 0.025
h, e = np.histogram(P[:, 2], bins=np.arange(-0.15, 0.15, 0.004)); z0 = e[h.argmax()] + 0.002          # substrate
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[P[:, 2] > z0 + 0.04])).voxel_down_sample(0.02)
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=60))
pc.orient_normals_towards_camera_location(np.array([0.0, 0.0, 50.0]))
Q, N = np.asarray(pc.points), np.asarray(pc.normals)
free = np.ones(len(Q), bool); sph = []
radii = np.arange(0.14, 0.50, 0.015)
for it in range(150):
    idx = np.where(free)[0]
    if len(idx) < 80:
        break
    V = np.concatenate([Q[idx] - r * N[idx] for r in radii])
    R = np.repeat(radii, len(idx))
    key = np.column_stack([np.floor(V / 0.04), np.round(R / 0.015)]).astype(np.int64)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    best = None
    for k in np.argsort(-cnt / (u[:, 3] * 0.015))[:30]:                    # votes per radius: area-fair
        m = inv.ravel() == k
        c, r = V[m].mean(0), R[m].mean()
        for win in (0.06, 0.045, 0.035, 0.03):                             # refit on the supporting points
            d = np.linalg.norm(Q - c, axis=1) - r
            s = free & (np.abs(d) < win)
            if s.sum() < 60:
                break
            A = np.column_stack([2 * Q[s], np.ones(s.sum())]); b = (Q[s] ** 2).sum(1)
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            c, r = x[:3], np.sqrt(max(x[3] + x[:3] @ x[:3], 1e-6))
        d = np.linalg.norm(Q - c, axis=1) - r
        s = free & (np.abs(d) < 0.03)
        cover = s.sum() * 0.02 ** 2 / (4 * np.pi * r * r)                  # share of the sphere with data
        if 0.14 < r < 0.5 and c[2] - r > z0 - 0.14 and cover > 0.12 and (best is None or s.sum() > best[0]):
            best = (s.sum(), c, r)
    if best is None:
        break
    _, c, r = best
    sph.append([*c, r])
    free &= np.linalg.norm(Q - c, axis=1) > r + 0.035
sph = np.array(sph)
print("spheres from the cloud:", len(sph), "| radius median %.3f um | substrate z %.3f" % (np.median(sph[:, 3]), z0))

step = 0.008; S = []
for x, y, z, r in sph:
    n = int(4 * np.pi * r * r / step ** 2); i = np.arange(n) + 0.5; w = 1 - 2 * i / n; ph = i * np.pi * (3 - np.sqrt(5))
    S.append(np.array([x, y, z]) + r * np.stack([np.sqrt(1 - w * w) * np.cos(ph), np.sqrt(1 - w * w) * np.sin(ph), w], 1))
g = np.arange(-1.6, 1.6, step); gx, gy = np.meshgrid(g, g)
S.append(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z0)]))
S = np.concatenate(S)
keep = S[:, 2] >= z0 - 1e-4
for x, y, z, r in sph:
    keep &= np.linalg.norm(S - [x, y, z], axis=1) > r - 0.004
S = S[keep]
A = np.concatenate([S, P]); seen = np.zeros(len(S), bool)
for tilt in (0, 30, 60):
    for rot in range(0, 360, 45):
        t, a = np.radians(tilt), np.radians(STAGE_R_SIGN * rot)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        q = A @ (Rx @ Rz).T
        ij = np.floor(q[:, :2] / 0.01).astype(np.int64); ij -= ij.min(0)
        key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
        top = np.full(key.max() + 1, -1e9); np.maximum.at(top, key, q[:, 2])
        seen |= q[:len(S), 2] >= top[key[:len(S)]] - 0.025
half = 1.5
S = S[seen & (np.abs(S[:, 0]) <= half) & (np.abs(S[:, 1]) <= half)]
S = S[cKDTree(P).query(S, workers=-1)[0] > gap]
out = np.concatenate([P, S])
np.save(Path(sys.argv[2]).with_name("spheres_xyzr.npy"), sph)
print("cloud %d + fill %d points" % (len(P), len(S)))
from plyio import save_ply
save_ply(sys.argv[2], out); np.save(Path(sys.argv[2]).with_suffix(".npy"), out)
