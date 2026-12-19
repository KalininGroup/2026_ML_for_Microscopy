"""Triangulate the RoMa matches of every pair with the known cameras and keep points that independent pairs agree on.
usage: python fuse_roma.py DATA out.ply [reproj_px] [min_cert] [min_votes] [vote_vox_um]"""
import sys, os, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("EDMORE", str(Path(__file__).resolve().parents[2] / "EDMORE"))
from cams import load_series
from sparse import triangulate
DATA = Path(__file__).parent / "data" / sys.argv[1]; out = sys.argv[2]
rp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
mc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
mv = int(sys.argv[5]) if len(sys.argv) > 5 else 2
vv = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
meta, cams, imgs = load_series(DATA); idx = {c.name: c for c in cams}; half = meta["roi_size_um"] / 2 * 1.02
zs = meta["roi_size_um"] / 25.0   # height limits scale with the region (25 um: S3-b)
P, pid, dirs = [], [], []
import os
_files = sorted((DATA / "roma").glob("*.npz")) if os.environ.get("NOINLENS", "0") != "1" else []
for _e in [x for x in os.environ.get("EXTRA", "").split(",") if x]:
    _files += sorted((DATA.parent / _e / "roma").glob("*.npz"))
for k, f in enumerate(_files):
    a, b = f.stem.split("__"); d = np.load(f)
    import os
    if abs(int(a[1:3]) - int(b[1:3])) < int(os.environ.get("MINDT", "0")): continue
    if abs(int(a[1:3]) - int(b[1:3])) > int(os.environ.get("MAXDT", "90")): continue
    X, e = triangulate(idx[a], idx[b], d["pA"].astype(np.float64), d["pB"].astype(np.float64))
    ok = (e < rp) & (d["c"] > mc) & (np.abs(X[:, 0]) < half) & (np.abs(X[:, 1]) < half) & (X[:, 2] > float(os.environ.get("ZMIN", -0.4 * zs))) & (X[:, 2] < float(os.environ.get("ZMAX", 9.4 * zs)))
    P.append(X[ok]); pid.append(np.full(ok.sum(), k)); dirs.append(np.tile((idx[a].dir / np.linalg.norm(idx[a].dir) + idx[b].dir / np.linalg.norm(idx[b].dir)) / 2, (ok.sum(), 1)))
P = np.concatenate(P); pid = np.concatenate(pid); Dr = np.concatenate(dirs)
print(len(P), "triangulated points from", pid.max() + 1, "pairs")
key = np.floor(P / vv).astype(np.int64)
_, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
pair_key = inv.astype(np.int64) * 1000 + pid
uk = np.unique(pair_key); votes = np.bincount((uk // 1000).astype(np.int64), minlength=inv.max() + 1)
keep = votes[inv] >= mv
P, Dr = P[keep], Dr[keep]
import os
cv = float(os.environ.get("CELL", "0.05"))
k2 = np.floor(P / cv).astype(np.int64); _, u, inv2 = np.unique(k2, axis=0, return_index=True, return_inverse=True); inv2 = inv2.ravel()
if os.environ.get("AVG", "1") == "1":
    cnt = np.bincount(inv2); P = np.stack([np.bincount(inv2, weights=P[:, i]) / cnt for i in range(3)], 1)
else:
    P = P[u]
print(len(P), "points after %d-pair agreement" % mv)
from plyio import save_ply
save_ply(out, P); np.save(Path(out).with_suffix(".npy"), P)
