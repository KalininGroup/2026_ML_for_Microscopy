"""Re-rank every measured field with ALL non-flat library models replaced by their flat-core versions.
    python -P rescore_all.py <copy of ResolveFusion> <dir with <id>.npy and flat_all.json> <H2Pc_mmff.npy> <flat_info.json> <out json>
Works in a COPY of ResolveFusion. Saves, per field, the full Independent score vector before (from fusion_results/ranks.csv)
and after."""
import json, os, sys, shutil
from pathlib import Path
import numpy as np
rf, src, h2, h2info, outp = [Path(a).resolve() for a in sys.argv[1:6]]
os.chdir(rf); sys.path.insert(0, str(rf))
cat = json.loads(Path('catalog.json').read_text()); F = json.loads((src / 'flat_all.json').read_text()); I = json.loads(h2info.read_text()); n = 0
for g in cat:
    if g['id'] in F and 'coords' in F[g['id']]:
        shutil.copy(src / (g['id'] + '.npy'), 'library/' + g['id'] + '.npy'); g['coords'] = F[g['id']]['coords']; n += 1
    if g['id'] == 'H2Pc_ref':
        shutil.copy(h2, 'library/H2Pc_ref.npy'); g['coords'] = I['mmff_coords_centered']; n += 1
Path('catalog.json').write_text(json.dumps(cat)); print('replaced', n, flush=True)
import fusion_data as fd, pandas as pd
ids = fd.IDS; fam = list(fd.FAM); old = pd.read_csv('fusion_results/ranks.csv', dtype={'field': str}); out = {}; groups = {}
for p in sorted(list(Path('maps').glob('*.npz')) + list(Path('repeat_maps').glob('*.npz'))):
    groups.setdefault('repeat' if p.parent.name == 'repeat_maps' else p.stem.rsplit('_', 1)[0], []).append(p)
def summ(s):
    o = np.argsort(-s); t = o[0]; other = next(k for k in o if fam[k] != fam[t])
    return dict(top=ids[t], top_score=float(s[t]), lead=float(s[t] - s[o[1]]), family_lead=float(s[t] - s[other]), next_family=ids[other], top5=[ids[k] for k in o[:5]])
for name, files in groups.items():
    qs = []
    for f in files:
        with np.load(f, allow_pickle=False) as q: qs.append({k: q[k] for k in ['Hz', 'pitch', 'valid', 'center_yx']})
    free, aligned, angles = fd.features(qs); s = free.mean(0)
    g = old[old.field == name].set_index('candidate').Independent; s0 = np.array([g[i] for i in ids])
    np.save(outp.with_name('free_after_' + name + '.npy'), free)
    out[name] = dict(scans=len(files), before=summ(s0), after=summ(s), scores_after=s.tolist(), scores_before=s0.tolist(), per_scan_top_after=[ids[int(k)] for k in free.argmax(1)])
    print(name, len(files), '| before', out[name]['before']['top'], round(out[name]['before']['top_score'], 3), round(out[name]['before']['family_lead'], 4), '| after', out[name]['after']['top'], round(out[name]['after']['top_score'], 3), round(out[name]['after']['family_lead'], 4), flush=True)
outp.write_text(json.dumps(dict(replaced=n, ids=ids, fields=out)))
