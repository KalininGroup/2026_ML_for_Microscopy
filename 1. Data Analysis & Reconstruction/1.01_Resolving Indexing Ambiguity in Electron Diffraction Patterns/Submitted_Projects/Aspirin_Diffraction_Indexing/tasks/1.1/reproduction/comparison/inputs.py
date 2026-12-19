import os, pickle, csv, hashlib, json
from pathlib import Path
import numpy as np
from asprec import pipeline as P, geometry as G, ambiguity as A, merging as M

orig = Path(__file__).resolve().parents[1]
replay = Path(os.environ['INTEGRATION'])
export = replay / 'export'

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def csvout(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def inputs():
    integ = pickle.loads((replay / 'integ.pkl').read_bytes())
    rows = P.frame_table(integ)
    ids, obs = P.observations(integ, rows)
    frozen = list(csv.DictReader((export/'frames.csv').open()))
    assert [r['frame'] for r in rows] == [r['frame'] for r in frozen]
    assert len(ids) == 507
    frames = [frozen[i] for i in ids]
    fixed = np.array([r['status']=='merged' for r in frames])
    assert fixed.sum() == 275
    return [integ[i] for i in ids], frames, fixed, {k:v[obs['sel']] for k,v in obs.items()}

def gauge(sw):
    return ~sw if np.count_nonzero(sw)>len(sw)/2 else sw.copy()
