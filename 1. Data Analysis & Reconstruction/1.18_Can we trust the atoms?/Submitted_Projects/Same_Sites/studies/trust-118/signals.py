"""Writes signals for every cohort from images only. Opens no reference file. Usage: python -E -B signals.py"""
import json,hashlib
from pathlib import Path
import numpy as np
import trust118 as T
here=Path(__file__).resolve().parent;inp=here.parent/'identity'/'inputs';out=here/'signals';out.mkdir(exist_ok=True)
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
for ds in('dev','synthetic','experimental','wei','blur','bfo'):
    im=rd(inp/ds/'images.npz');sv=rd(inp/ds/'starter.npz');idx=json.loads((inp/ds/'index.json').read_text());E=[];L=[];X=[];LEN=[];IMG=[];NR=[]
    for i,shape in enumerate(im['shape']):
        x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float);det=T.detect(x)
        assert np.array_equal(det['raw'],sv['raw'][sv['r'][i]:sv['r'][i+1],:2]),(ds,i)   # same sites as the archived study
        s=T.signals(det);n=len(s['e']);E.append(s['e']);L.append(s['link'][s['e']] if n else np.empty((0,2),int));X.append(s['X']);LEN.append(s['length']);IMG.append(np.full(n,i));NR.append(len(det['raw']))
    np.savez_compressed(out/(ds+'.npz'),e=np.concatenate(E),link=np.concatenate(L),X=np.concatenate(X),length=np.concatenate(LEN),image=np.concatenate(IMG),nraw=np.array(NR),
        group=np.array([r['group_id'] for r in idx]),nm=np.array([str(r.get('nm','')) for r in idx]))
    c=(np.concatenate(L)<0).any(1);print(ds,'images',len(NR),'raw pairs',len(c),'candidates',int(c.sum()),flush=True)
(here/'signals.sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.npz'))},indent=1))
