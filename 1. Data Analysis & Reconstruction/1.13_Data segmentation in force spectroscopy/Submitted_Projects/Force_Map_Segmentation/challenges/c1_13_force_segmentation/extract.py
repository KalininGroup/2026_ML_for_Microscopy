"""Per-pixel features for every map and both scan directions -> outputs/1.13-15/feat_<file>_<seg>.npz (512x512 arrays).
Run calibrate.py first: it writes calib.json (amplitude factor and phase of the free wave, estimated on the stiffest pixels)."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forcelib'))
from fio import *; import feat, calib
os.makedirs(OUT, exist_ok=True); t0 = time.time()
for fi, f in enumerate(files()):
    cal = calib.load(OUT, fi)
    for seg in (0, 1):
        m = Map(f, seg); acc = {}
        for r in range(0, 512, 16):
            F = feat.features(m.rows(r, r + 16).reshape(-1, NPTS), m, cal)
            for k, v in F.items(): acc.setdefault(k, []).append(v.reshape(16, 512))
        acc = {k: np.concatenate(v, 0).astype(np.float32) for k, v in acc.items()}
        s = m.h['group_0000/subgroup_%04d' % seg]
        acc['topo'] = s['dataset_0022'][:].reshape(512, 512).astype(np.float32); acc['bl20'] = s['dataset_0020'][:].reshape(512, 512).astype(np.float32)
        acc['zpos'] = s['dataset_0006'][:].reshape(512, 512).astype(np.float32)
        np.savez(OUT + '/feat_%d_%d.npz' % (fi, seg), **acc)
        print(fi, seg, short(f), 'cal a %.3f phi %.2f deg' % (cal['a'], cal['phi']), 'done', round(time.time() - t0), 's', flush=True)
