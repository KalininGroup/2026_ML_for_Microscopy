"""Network inputs for the held-out NOMAD realisation, 8 patches per frame chosen by the rule of nomad/convert.py:
test_inputs.py NOMAD OUT (array index = share)."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "unet"), str(W / "nomad")]
import common as Q, nnfeat as N, resbase
from mlm3 import hrtem_nxs as nx
root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
F = Q.frames(root, True); t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
for c, k in list(enumerate(sorted(F)))[t::n]:
    f = out / (k + ".npz")
    if f.exists(): continue
    try:
        t0 = time.time(); P = [nx.read_patch(q) for q in F[k]]; w = np.array([p["atomic"].std() for p in P]) + 1e-3
        pick = np.random.default_rng([7, c]).choice(len(P), min(8, len(P)), replace=False, p=w / w.sum())
        d = Q.description(P[0]); q = resbase.Field(d); X, B, I, M, pos = [], [], [], [], []
        for a in pick:
            p = P[a]; i, j = p["patch"]["i0"], p["patch"]["j0"]; x, _ = N.features(d, i, j); psi, inc = q.wave(i, j)
            X.append(x.astype(np.float16)); B.append(np.stack([psi.real, psi.imag, inc]).astype(np.float32)); pos.append((i, j))
            I.append(p["atomic"].astype(np.float32)); M.append(np.asarray(p["meso_image"], np.float32))
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, x=np.stack(X), b=np.stack(B), img=np.stack(I), meso=np.stack(M), pos=pos, df=d["optics"]["defocus_nm"]); tmp.rename(f)
        print(k, "%.1f s" % (time.time() - t0), flush=True)
    except Exception: print("FAILED", k, traceback.format_exc(), flush=True)
