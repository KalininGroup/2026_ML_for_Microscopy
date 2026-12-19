"""Check which sensitivities a single threshold could possibly attain on each recorded score vector.

Uses integer counts with a common denominator for material families.
The assessment uses test labels. It is an upper bound on this sample,
not a method of calibrating for use on an unknown sample.
"""
from pathlib import Path
import math,json,argparse
import numpy as np

def certify(x,group,claimed):
    # Assign equal integer mass to each family, then each affected background.
    keys,idx,size=np.unique(group,return_inverse=True,return_counts=True)
    total=math.lcm(*map(int,size))
    mass=total//size[idx]
    denom=len(keys)*total
    assert mass.sum()==denom
    # Visit every possible call set in decreasing score order. Include all ties together.
    v=x.ravel()
    sorted_rows=np.argsort(-v,kind='stable')
    end=np.r_[np.diff(v[sorted_rows])!=0,True]
    c=sorted_rows%8
    w=mass[sorted_rows//8]
    stable=np.cumsum(w*(c==0))[end]
    background=np.cumsum(w*np.isin(c,[2,4,6]))[end]
    hit=np.cumsum(w*np.isin(c,[3,5,7]))[end]
    out={}
    for name in ('oracle_both','oracle_changed3'):
        ok=20*background<=3*denom
        if name=='oracle_both':ok&=20*stable<=denom
        value=int(hit[ok].max(initial=0));base=int(3*denom)
        estimate=value/base
        data=claimed[name]
        assert abs(estimate-data['tpr_changed3'])<1.e-12
        select=x>data['threshold']
        assert np.dot(mass,select[:,[3,5,7]].sum(1))==value
        assert np.dot(mass,select[:,[2,4,6]].sum(1))*20<=base
        if name=='oracle_both':assert np.dot(mass,select[:,0])*20<=denom
        g=math.gcd(value,base)
        out[name]=dict(numerator=value//g,denominator=base//g,maximum=estimate,half_possible=2*value>=base)
    return out

def run(paths,third,source,out,verify):
    ref=json.loads(source.read_text())
    result={}
    for k,path,field,names in [('paths',paths,'DA',['original','mixed']),('third',third,'HF',['frozen','mixed','only','pooled'])]:
        labels=np.array(json.loads((path/'design.json').read_text())['labels'])
        with np.load(path/'scores.npz',allow_pickle=False)as f:
            raw=f['score'][:,2];r=f['render']
            by=labels[f['origin'],1:]
        _,families=np.unique(by,axis=0,return_inverse=True)
        if k=='third':
            raw=raw[...,0].astype(float)
            raw=np.concatenate([raw,raw.mean(1,keepdims=True)],axis=1)
        for g,geometry in enumerate(('native','uniform')):
            for j,name in enumerate(names):
                block=ref[k][geometry]['detectors'][name]['descriptive'][field]
                tag=k+'_'+geometry+'_'+name
                result[tag]=certify(raw[r==g,j],families[r==g],block)
    assert len(result)==12
    if verify: assert result==json.loads(out.read_text())
    else:out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('All 24 empirical threshold ceilings verified with exact family weights.')
    for k in ('paths_native_original','paths_native_mixed','third_native_pooled'):
        print(k,result[k]['oracle_both'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('paths','third','source','output'):p.add_argument(k,type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    run(a.paths,a.third,a.source,a.output,a.verify)
