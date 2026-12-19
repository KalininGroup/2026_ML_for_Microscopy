"""Recount severe changes without estimating an uncertainty from overlapping views."""
import argparse,json
from pathlib import Path
import numpy as np

def counts(values,base,label):
    v=np.rint(100*np.asarray(values)).astype(int)
    a=int(round(100*base))
    ref=int(label[-3:]) if label[-3:].isdigit() else 105
    return dict(n=v.size,reference=ref,survey=a,changed=int((v!=a).sum()),two_steps=int((abs(v-a)>=4).sum()),
        outside=int((abs(v-ref)>2).sum()),hist={str(int(k)):int((v==k).sum()) for k in np.unique(v)})

def summarize(folder,verify):
    spec=json.loads((folder/'design.json').read_text())
    theta=np.array(spec['material'])[:,0]
    result={}
    for mode in ('profiled','known'):
        base=np.load(folder/'survey.npz',allow_pickle=False)[mode][:,0,:]
        d=result[mode]={}
        for idx,name in enumerate(spec['labels']):
            tag=d[name]={}
            ref=theta[base[idx].argmin()]
            for u in range(2):
                block=np.stack([np.load(folder/('b%d_%d.npz'%(u,j)),allow_pickle=False)[mode][idx] for j in range(4)])
                for v in range(2):
                    losses=block[:,v*4:v*4+4]
                    chosen=theta[losses.argmin(-1)]
                    z=counts(chosen,ref,name)
                    z['angle']=chosen.tolist()
                    tag[str(u)+str(v)]=z
    result.update(checks=sum(p['checks'] for p in spec['panels']),max_error=max(p['max_cpu_error'] for p in spec['panels']))
    assert result['checks']==1040 and result['max_error']<1e-9
    path=folder/'summary.json'
    if verify:assert result==json.loads(path.read_text())
    else:path.write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n')
    for key in ('profiled','known'):
        for name,x in result[key].items():
            print(key,name,'change',x['00']['changed'],'outside nominal', [b['outside'] for b in x.values()])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    summarize(a.folder,a.verify)
