"""Training patches: python gen.py OUT; SLURM array tasks share the frames. One .npz per frame: x (P, 11, 608, 608) f16,
mask (P, 608, 608) u8, y (P, 3, 608, 608) f16: reference exit wave (Re, Im) and incoherent intensity, img (P, 256, 256) f32."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import nnfeat as N
from mlm3 import hrtem_desc as hd
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PART = ["Au_on_holey_carbon", "MgO_cubes_on_lacey", "MgO_small_cubes", "FeOx_core_shell", "Ag_nanoprisms", "MgO_Au_ZnO_powder"]
CRY = ["Si_wedge_dislocations", "SrTiO3_ion_milled", "Si_bicrystal_glued"]
plan = {s: (160, 5) if s in PART else (320, 3) if s in CRY else (64, 4) for s in hd.SAMPLES}
scale = float(os.environ.get("SCALE", 1))
jobs = [(s, k, p) for s, (f, p) in plan.items() for k in range(max(1, int(f * scale)))]
t, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
np.random.default_rng(0).shuffle(order := np.arange(len(jobs)))
if os.environ.get("ONLY") == "waves": order = np.array([q for q in order if jobs[q][0] in PART or jobs[q][0].startswith(("aSiN", "aC", "metallic", "nanotubes", "needles"))])   # what train.py uses
for q in order[t::n]:
    s, k, np_ = jobs[q]; f = out / ("%s_%04d.npz" % (s, k))
    if f.exists(): continue
    try:
        t0 = time.time(); rng = np.random.default_rng([20261215, hd.SAMPLES.index(s), k]); ss = 20000 + 1000 * hd.SAMPLES.index(s) + k
        x, y = hd.find_position(s, rng, ss); d = hd.frame_description(s, x, y, specimen_seed=ss, defocus_nm=float(hd.ms.scherzer_nm(300, hd.CS_MM) + rng.uniform(-25, 25)))
        ps = d["objects"].get("particles") or []; X, M, Y, I, P = [], [], [], [], []
        for a in range(np_):
            if s in PART and a < np_ - 1 and ps:                            # around a point near a particle's centre
                p = ps[int(rng.integers(len(ps)))]; r = 0.3 * min(p["equivalent_diameter_nm"], 60) + 4
                cx, cy = p["x_nm"] - x + rng.uniform(-r, r), p["y_nm"] - y + rng.uniform(-r, r)
                j0, i0 = int(round(cx / hd.PX_NM + 512 - 128)), int(round(512 - 128 - cy / hd.PX_NM))
            else: i0, j0 = (int(v) for v in rng.integers(0, 769, 2))
            F, m = N.features(d, i0, j0); c = hd.patch_centre(d, i0, j0, 256); tem = hd._tem_for(d); tem.move_to(*c)
            img = tem.image(n=256, field_nm=256 * hd.PX_NM, lod="atomic", truth=False)["image"]
            w = next(v[0] for v in reversed(list(tem.engine._waves.values())) if v[1] is tem.engine.last["ctx"]); assert w["psi"].shape[0] == N.NT, w["psi"].shape
            pt = N.to_d0(w["psi"]); it = np.zeros((N.NW, N.NW)) if w["inc"] is None else N.to_d0(w["inc"]).real
            X.append(F.astype(np.float16)); M.append((255 * m).astype(np.uint8)); Y.append(np.stack([pt.real, pt.imag, it]).astype(np.float16)); I.append(img.astype(np.float32)); P.append((i0, j0))
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, x=np.stack(X), mask=np.stack(M), y=np.stack(Y), img=np.stack(I), pos=P, df=d["optics"]["defocus_nm"], meta=json.dumps(dict(sample=s, x=x, y=y, seed=ss))); tmp.rename(f)
        print(f.stem, "%.1f s" % (time.time() - t0), flush=True)
    except Exception: print("FAILED", s, k, traceback.format_exc(), flush=True)
