"""Physics exit waves for the existing training patches of particles and films: python gen_res.py TRAIN OUT (SLURM array)."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from mlm3 import hrtem_desc as hd
import resbase
resbase.G.FILM = os.environ.get("HK_FILM", "old")                          # "exact": film texture with its sampling undone
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
SKIP = ("Si_wedge", "SrTiO3", "Si_bicrystal", "HEA", "steel", "Si3N4")
files = [f for f in sorted(src.glob("*.npz")) if not f.name.startswith(SKIP)]
np.random.default_rng(1).shuffle(files)
t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
check = len(sys.argv) > 3
for f in files[:int(sys.argv[3])] if check else files[t::n]:
    g = out / f.name
    if g.exists() and not check: continue
    try:
        t0 = time.time(); z = np.load(f); m = json.loads(str(z["meta"]))
        d = hd.frame_description(m["sample"], m["x"], m["y"], specimen_seed=m["seed"], defocus_nm=float(z["df"]))
        q = resbase.Field(d); B = []
        for i0, j0 in z["pos"]:
            psi, inc = q.wave(int(i0), int(j0)); assert psi.shape == (864, 864), psi.shape
            B.append(np.stack([psi.real, psi.imag, inc]).astype(np.float32))
        if check:
            import torch, hkphys as P; from model import ResLens
            L = ResLens(); b = torch.from_numpy(np.stack(B)); df = torch.full((len(B),), float(z["df"]))
            a = L(torch.zeros(len(B), 3, 608, 608), b, df).numpy()
            h = np.stack([P.camera(q.lens.image(x[0] + 1j * x[1], 0.04, x[2]), 0.04, 256, hd.PX_NM) for x in B]); y = z["img"]
            rel = lambda u, v: [round(float((s - r).std() / r.std()), 4) for s, r in zip(u, v)]
            print(f.stem, "torch against numpy lens", rel(a, h), "physics against reference", rel(h, y), "wave", rel(L.down(b).numpy()[:, :2], z["y"].astype(np.float32)[:, :2]), flush=True)
        else:
            tmp = g.with_suffix(".tmp.npz"); np.savez(tmp, b=np.stack(B)); tmp.rename(g)
        print(f.stem, "%.1f s" % (time.time() - t0), flush=True)
    except Exception: print("FAILED", f.stem, traceback.format_exc(), flush=True)
