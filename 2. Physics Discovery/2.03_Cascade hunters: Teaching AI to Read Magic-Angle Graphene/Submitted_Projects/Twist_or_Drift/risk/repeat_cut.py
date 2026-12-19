"""One locked decision rule based on the earlier calibration pairs."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from calibrate import sha
import json,argparse

def repeat_cut(root):
    path=root/'test/scores.csv.gz'
    legacy=json.loads((root/'locked.json').read_text())
    d=np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf-8')
    assert len(d)==49152 and set(d['render'])=={0,1}
    d=d[d['render']==0]
    groups=defaultdict(list)
    for s in d:
        groups[tuple(s[i] for i in ['source','target','code','drift'])].append(s['score'])
    x=np.array([(k[-2],k[-1],float(q),float(j)) for k,ls in groups.items()
                for i,q in enumerate(ls) for l,j in enumerate(ls) if i!=l])
    assert len(x)==138976
    threshold=4.
    v=np.where(abs(x[:,2])<=threshold,.5*(x[:,2]+x[:,3]),x[:,2])
    cuts={f'{c}_{h}':float(np.quantile(v[(x[:,0]==c)&(x[:,1]==h)],.96,method='higher'))
          for c in [0,2,4,6] for h in range(4)}
    return dict(pairs=len(x),cells=cuts,cut=max(cuts.values()),trigger=threshold,single=legacy['cuts']['safer'],
                weights=legacy['weights'],calibration=sha(path),prior=sha(root/'locked.json'),
                plan=sha(Path(__file__).with_name('REPEAT.md')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    q=repeat_cut(a.root)
    if a.dest.exists():assert q==json.loads(a.dest.read_text())
    else:
        a.dest.parent.mkdir(exist_ok=True,parents=True)
        a.dest.write_text(json.dumps(q,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(q['cut'],q['trigger'])
