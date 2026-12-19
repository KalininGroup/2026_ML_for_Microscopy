"""Independent test of the tool on open data: Roccapriore, "Silicon in graphene - electron beam position dependent
statistics", Zenodo 2024, doi:10.5281/zenodo.10626248 (CC BY 4.0). Download greedyratesv5.zip from the record, then

    python validate_zenodo.py greedyratesv5.zip OUTDIR

Each Exp-*-ADF-stack is run through g22pipe.analyze; the Si found is compared with the Si marker (green, RGB 0,255,0)
in the matching Exp-*-Label-stack supplied with the data. Writes OUTDIR/zenodo_validation.json.
"""
import io, json, os, sys, zipfile
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g22pipe import analyze

zpath, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
Z = zipfile.ZipFile(zpath)
def nd(name):
    inner = zipfile.ZipFile(io.BytesIO(Z.read(name)))
    return np.load(io.BytesIO(inner.read('data.npy')), allow_pickle=False), json.loads(inner.read('metadata.json'))
dist, agree, nj = [], [], [0, 0]; per = {}
for name in sorted(n for n in Z.namelist() if n.endswith('ADF-stack.ndata1')):
    e = name.split('-')[1]; A, md = nd(name); Lb, _ = nd(name.replace('ADF-stack', 'Label-stack'))
    keep = np.nonzero(A.reshape(len(A), -1).std(1) > 0)[0]                 # blank frames are skipped
    rep, frames = analyze(A[keep].astype(float)); a = rep['a_cc_px']; per[e] = rep
    ours, ref = [], []
    for k, f in enumerate(keep):
        m = np.all(np.abs(Lb[f, ..., :3].astype(int) - np.array((0, 255, 0))) < 40, -1)
        c = np.array(ndi.center_of_mass(m)) * A.shape[1] / Lb.shape[1] if m.sum() else None
        p = frames[k]; si = p[p[:, 2] == 1, :2]; ref.append(c)
        if c is None or not len(si): ours.append(None); continue
        j = np.argmin(np.linalg.norm(si - c, axis=1)); ours.append(si[j]); dist.append(np.linalg.norm(si[j] - c) / a)
    for i in range(len(keep) - 1):
        if any(v is None for v in (ours[i], ours[i + 1], ref[i], ref[i + 1])): continue
        ju = np.linalg.norm(ours[i + 1] - ours[i]) > 0.6 * a; jr = np.linalg.norm(ref[i + 1] - ref[i]) > 0.6 * a
        agree.append(ju == jr); nj[0] += ju; nj[1] += jr
dist = np.array(dist); nfr = sum(r['n_frames'] for r in per.values())
res = dict(n_frames=nfr, si_found_frac=len(dist) / nfr, median_offset_cc=float(np.median(dist)), frac_within_0p3cc=float(np.mean(dist < 0.3)),
           jump_agreement=float(np.mean(agree)), n_steps=len(agree), jumps_ours=int(nj[0]), jumps_ref=int(nj[1]), per_stack=per)
json.dump(res, open(os.path.join(out, 'zenodo_validation.json'), 'w'), indent=1, default=float)
print({k: v for k, v in res.items() if k != 'per_stack'})
