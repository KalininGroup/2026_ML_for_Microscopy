"""Re-rank every measured field with the flat library PLUS out-of-library molecules (stand-in test).
    python -P rescore_decoys.py <copy of ResolveFusion already holding the flat library> <decoy dir with decoys.json and .npy> <out json>
Appends the decoys to catalog.json in the COPY, then uses the team's fusion_data.features unchanged."""
import json, os, sys, shutil
from pathlib import Path
import numpy as np
rf, src, outp = [Path(a).resolve() for a in sys.argv[1:4]]
os.chdir(rf); sys.path.insert(0, str(rf))
cat = json.loads(Path('catalog.json').read_text()); D = json.loads((src / 'decoys.json').read_text())['items']; n0 = len(cat)
if not any(g.get('decoy') for g in cat):
    for d in D:
        if (src / (d['id'] + '.npy')).exists(): shutil.copy(src / (d['id'] + '.npy'), 'library/' + d['id'] + '.npy'); cat.append(d)
    Path('catalog.json').write_text(json.dumps(cat))
print('library', n0, '->', len(cat), flush=True)
import fusion_data as fd
ids = fd.IDS; fam = list(fd.FAM); decoy = np.array([bool(g.get('decoy')) for g in fd.CAT]); out = {}; groups = {}
for p in sorted(list(Path('maps').glob('*.npz')) + list(Path('repeat_maps').glob('*.npz'))):
    groups.setdefault('repeat' if p.parent.name == 'repeat_maps' else p.stem.rsplit('_', 1)[0], []).append(p)
rng = np.random.default_rng(1)
for name, files in groups.items():
    qs = []
    for f in files:
        with np.load(f, allow_pickle=False) as q: qs.append({k: q[k] for k in ['Hz', 'pitch', 'valid', 'center_yx']})
    free, aligned, angles = fd.features(qs); s = free.mean(0); o = np.argsort(-s); t = o[0]; other = next(k for k in o if fam[k] != fam[t]); n = len(free)
    r = dict(scans=n, top=ids[t], top_is_decoy=bool(decoy[t]), top_score=float(s[t]), lead=float(s[t] - s[o[1]]), family_lead=float(s[t] - s[other]), next_family=ids[other],
             top10=[(ids[k], round(float(s[k]), 4), bool(decoy[k])) for k in o[:10]], best_original=ids[next(k for k in o if not decoy[k])], rank_of_best_original=int(next(i for i, k in enumerate(o) if not decoy[k])) + 1)
    if n >= 4:
        ag = np.zeros(2)
        for _ in range(500):
            p = rng.permutation(n); i, j = int(free[p[:n // 2]].mean(0).argmax()), int(free[p[n // 2:2 * (n // 2)]].mean(0).argmax()); ag += [i == j, fam[i] == fam[j]]
        i, j = int(free[0::2].mean(0).argmax()), int(free[1::2].mean(0).argmax())
        r.update(same_molecule_pct=round(100 * ag[0] / 500), same_core_pct=round(100 * ag[1] / 500), odd=ids[i], even=ids[j])
    r['scores'] = [round(float(x), 5) for x in s]; out[name] = r; print(name, n, r['top'], 'decoy' if r['top_is_decoy'] else 'original', round(r['top_score'], 3), 'famlead', round(r['family_lead'], 4), 'lead', round(r['lead'], 4), '| best original', r['best_original'], 'at rank', r['rank_of_best_original'], '| halves', r.get('same_molecule_pct'), r.get('same_core_pct'), flush=True)
outp.write_text(json.dumps(dict(n_library=len(ids), n_decoys=int(decoy.sum()), ids=ids, fields=out)))
