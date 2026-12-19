"""Physics waves with the exact film model for the converted NOMAD patches: rebase.py NOMAD TRAIN OUT (array index = share)"""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unet")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as Q, resbase
from mlm3 import hrtem_nxs as nx
resbase.G.FILM = "exact"
root, src, out = (Path(v) for v in sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True); F = Q.frames(root, False); J = sorted(src.glob("*_N_????.npz"))
t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
for f in J[t::n]:
    g = out / f.name
    if g.exists(): continue
    try:
        t0 = time.time(); z = np.load(f); d = Q.description(nx.read_patch(F[json.loads(str(z["meta"]))["frame"]][0])); q = resbase.Field(d); B = []
        for i, j in z["pos"]: psi, inc = q.wave(int(i), int(j)); B.append(np.stack([psi.real, psi.imag, inc]).astype(np.float32))
        tmp = g.with_suffix(".tmp.npz"); np.savez(tmp, b=np.stack(B)); tmp.rename(g); print(f.stem, "%.1f s" % (time.time() - t0), flush=True)
    except Exception: print("FAILED", f.stem, traceback.format_exc(), flush=True)
