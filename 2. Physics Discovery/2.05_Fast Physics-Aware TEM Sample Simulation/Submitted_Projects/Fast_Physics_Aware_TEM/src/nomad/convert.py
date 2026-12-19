"""NOMAD patches -> training files of unet/train.py: convert.py NOMAD OUT OUT_RES (array index = share). The set has no
reference exit wave, so there is no y; 8 of the 16 patches of a frame, those with more contrast preferred."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unet")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as Q, nnfeat as N, resbase
from mlm3 import hrtem_nxs as nx
root, out, res = (Path(v) for v in sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)
F = Q.frames(root, False); count = {}; jobs = []
for k in sorted(F):
    s = k.rsplit("_s", 1)[0]; c = count[s] = count.get(s, -1) + 1; jobs.append((k, s, c))
np.random.default_rng(2).shuffle(jobs)
t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
for k, s, c in jobs[t::n]:
    c = int(c); f = out / ("%s_N_%04d.npz" % (s, c)); g = res / f.name
    if f.exists() and g.exists(): continue
    try:
        t0 = time.time(); P = [nx.read_patch(q) for q in F[k]]; w = np.array([p["atomic"].std() for p in P]) + 1e-3
        pick = np.random.default_rng([7, c]).choice(len(P), min(8, len(P)), replace=False, p=w / w.sum())
        d = Q.description(P[0]); q = resbase.Field(d); X, M, I, B, pos = [], [], [], [], []
        for a in pick:
            p = P[a]; i, j = p["patch"]["i0"], p["patch"]["j0"]; x, m = N.features(d, i, j); psi, inc = q.wave(i, j); assert psi.shape == (864, 864)
            X.append(x.astype(np.float16)); M.append((255 * m).astype(np.uint8)); I.append(p["atomic"].astype(np.float32)); B.append(np.stack([psi.real, psi.imag, inc]).astype(np.float32)); pos.append((i, j))
        for path, kw in ((g, dict(b=np.stack(B))), (f, dict(x=np.stack(X), mask=np.stack(M), img=np.stack(I), pos=pos, df=d["optics"]["defocus_nm"], meta=json.dumps(dict(sample=s, frame=k))))):
            tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **kw); tmp.rename(path)
        e = ""
        if c % 10 == 0:
            import hkphys as H
            h = [H.camera(q.lens.image(b[0] + 1j * b[1], 0.04, b[2]), 0.04, 256, 89.5404 / 1024) for b in B]
            e = "physics against NOMAD, rms / signal: " + " ".join("%.3f" % ((u - v).std() / v.std()) for u, v in zip(h, I))
        print(f.stem, k, "%.1f s" % (time.time() - t0), e, flush=True)
    except Exception: print("FAILED", k, traceback.format_exc(), flush=True)
