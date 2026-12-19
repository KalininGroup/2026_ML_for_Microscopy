"""Re-rank the measured control fields with a replaced H2Pc library entry.
    python -P rescore.py <copy of ResolveFusion> <variant .npy> <coords json key> <flat_info.json> <label>
Works in a COPY of ResolveFusion (never the team's folder): swaps library/H2Pc_ref.npy and the catalog coordinates,
then recomputes the per-scan scores for every measured field with the team's own fusion_data.features and ranks by
the Independent stage (mean over scans of each scan's best score)."""
import json, os, sys, shutil
from pathlib import Path
import numpy as np
rf, var, key, info, label = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], Path(sys.argv[4]).resolve(), sys.argv[5]
os.chdir(rf); sys.path.insert(0, str(rf))
cat = json.loads(Path('catalog.json').read_text()); I = json.loads(info.read_text())
if key != 'none':
    shutil.copy(var, 'library/H2Pc_ref.npy')
    for g in cat:
        if g['id'] == 'H2Pc_ref':
            assert g['elements'] == I['elements']; g['coords'] = I[key]
    Path('catalog.json').write_text(json.dumps(cat))
import fusion_data as fd
ids = fd.IDS; out = {}
groups = {}
for p in sorted(list(Path('maps').glob('*.npz')) + list(Path('repeat_maps').glob('*.npz'))):
    name = 'repeat' if p.parent.name == 'repeat_maps' else p.stem.rsplit('_', 1)[0]; groups.setdefault(name, []).append(p)
for name, files in groups.items():
    qs = []
    for f in files:
        with np.load(f, allow_pickle=False) as q: qs.append({k: q[k] for k in ['Hz', 'pitch', 'valid', 'center_yx']})
    try: free, aligned, angles = fd.features(qs)
    except Exception as e: out[name] = dict(error=repr(e), scans=len(files)); continue
    s = free.mean(0); order = np.argsort(-s); j = ids.index('H2Pc_ref')
    out[name] = dict(scans=len(files), top=ids[order[0]], top_score=float(s[order[0]]), second=ids[order[1]], lead=float(s[order[0]] - s[order[1]]), h2pc_rank=int(np.where(order == j)[0][0]) + 1, h2pc_score=float(s[j]), top5=[ids[k] for k in order[:5]])
    print(label, name, out[name], flush=True)
Path(f'rescore_{label}.json').write_text(json.dumps(out, indent=1))
