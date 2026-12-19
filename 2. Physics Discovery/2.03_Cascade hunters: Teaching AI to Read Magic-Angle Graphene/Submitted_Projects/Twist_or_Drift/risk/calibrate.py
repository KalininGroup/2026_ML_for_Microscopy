"""Pick one cut on the *previous* test set, keeping its published results intact."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def calibration(stats):
    old=stats/'locked.json'
    material=stats/'test/estimates.csv.gz'
    t=json.loads(old.read_text())
    d=np.genfromtxt(material,delimiter=',',names=True)
    assert len(d)==18432 and np.all(d['c_mixed']==t['cuts']['mixed'])
    q={}
    for render in range(2):
        for background in (0,2,4,6):
            z=d['s_mixed'][(d['render']==render)&(d['code']==background)]
            assert len(z)==1152
            q[str(render)+'_'+str(background)]=float(np.quantile(z,.96,method='higher'))
    weights={k:v for k,v in t['weights'].items() if k.startswith('mixed_')}
    assert len(weights)==8
    return dict(cuts=dict(legacy=t['cuts']['mixed'],natural=0.,safer=max(q.values())),
                percentiles=q,weights=weights,calibration_sha256=sha(material),old_lock=sha(old),
                plan=sha(Path(__file__).with_name('PLAN.md')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stats',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=calibration(a.stats)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():assert d==json.loads(a.out.read_text())
    else:a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(d['cuts'],sha(a.out))
