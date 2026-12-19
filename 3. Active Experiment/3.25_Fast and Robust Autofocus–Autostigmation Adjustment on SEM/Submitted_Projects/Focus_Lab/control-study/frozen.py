"""Input validation for controller studies. Re-extraction may change ZIP timestamps, so hash array contents."""
import sys,json,hashlib,os
from pathlib import Path
import numpy as np
base=Path(__file__).parent.resolve()
repo=Path(os.environ.get('TRAVEL_ROOT',base.parent)).resolve()
ds=Path(os.environ.get('SEM_DATA','sem_fastgym_v1')).resolve()
pilot=repo/'benchmark/screen'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def manifest():
    files={f:sha(base/f) for f in ['optics.py','controls.py','learn.py','walls.py','benchmark.py','frozen.py','Protocol.md']}
    features={}
    for i in range(1,41):
        name='vol_%02d'%i
        with np.load(base/'features'/(name+'.npz'),allow_pickle=False) as dat:
            features[name]=hashlib.sha256(b''.join(dat[k].tobytes() for k in ['xyz','keys','x'])).hexdigest()
        with np.load(base/'fit'/(name+'.npz'),allow_pickle=False) as dat:
            features['cal-'+name]=hashlib.sha256(b''.join(dat[k].tobytes() for k in ['m','y','o'])).hexdigest()
    other=[pilot/'screen.py',*(pilot/'evidence/upstream').rglob('*.py'),*(pilot/'evidence/upstream').rglob('*.onnx'),*(pilot/'evidence/upstream').rglob('*.json'),*(pilot/'pilot-run').glob('vol_*/clamp-*.jsonl')]
    return dict(code=files,features=features,metadata=sha(ds/'volumes.csv'),other={p.relative_to(repo).as_posix():sha(p) for p in other})
def validate():
    if not __debug__ or manifest()!=json.loads((base/'Lock.json').read_bytes())['inputs']:raise RuntimeError('See input checks')
