"""Strict validation and paired template resampling for the independent audit."""
import argparse,csv,json,math,hashlib
from pathlib import Path
import numpy as np
from cascade_hunters.score import score,report
PARAMS=['theta','eps','w0w1']
CORE=['id',*PARAMS]
FULL=CORE+[x+'_sigma' for x in PARAMS]
def read(path,truth=False):
    with open(path,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f);rows=list(rd);header=rd.fieldnames
    if not truth and header!=CORE and header!=FULL:raise ValueError((path,header))
    if not rows or any(None in r or '' in r.values() or None in r.values() or not r['id'].strip() for r in rows):raise ValueError('incomplete or empty rows')
    data={r['id']:r for r in rows}
    if len(data)!=len(rows): raise ValueError('duplicate ids')
    for r in data.values():
        for k in PARAMS+([p+'_sigma' for p in PARAMS] if header==FULL else []):
            value=float(r[k])
            if not math.isfinite(value) or (k.endswith('_sigma') and value<0):raise ValueError(('invalid number',r['id'],k))
    return data
def by_id(pred,expected):
    if set(expected)!=set(pred):raise ValueError(f'ID mismatch {len(set(expected)-set(pred))} missing {len(set(pred)-set(expected))} extra')
def flags(a,b):
    dt,de,dw=[abs(float(a[k])-float(b[k])) for k in PARAMS]
    return int(dt<=0.021 and de<=1.0001 and dw<1e-6),int(max(dt,de,dw)<1e-6)
def compare(truth,ref,new,file):
    truth,ref,new=read(truth,True),read(ref),read(new)
    by_id(ref,truth);by_id(new,truth)
    res={'reference':score(ref,truth),'proposed':score(new,truth)}
    bytemplate={};byprofile={};bycell={};decisions={'gain':0,'loss':0,'both':0,'neither':0}
    for i,rec in truth.items():
        b0,e0=flags(ref[i],rec);b1,e1=flags(new[i],rec)
        name=rec['cascade'];l=rec['level'];p=rec['profile']
        decisions[('neither','gain','loss','both')[2*b0+b1]]+=1
        bytemplate.setdefault(name,[]).append((b1-b0)*dict(easy=1,medium=2,hard=3)[l])
        row=np.array([1,b0,b1,e0,e1],int)
        for group,key in [(byprofile,p),(bycell,l+' / '+p)]:group[key]=group.get(key,np.zeros(5,int))+row
    assert len(truth)==1032 and len(bytemplate)==86 and all(len(v)==12 for v in bytemplate.values())
    assert len(bycell)==12 and all(v[0]==86 for v in bycell.values())
    vals=np.array([sum(v)/24 for k,v in sorted(bytemplate.items())])
    delta=float(np.mean(vals));assert abs(delta-(res['proposed']['overall']-res['reference']['overall']))<1e-12
    rep=np.random.default_rng(1712103270).choice(vals,(10000,len(vals)),replace=True).mean(1)
    res.update(weighted_gain=delta,template_bootstrap_95=np.quantile(rep,[.025,.975]).tolist(),changes=decisions,n=len(truth))
    def fmt(a):return {k:dict(zip(['n','baseline_near','proposed_near','baseline_exact','proposed_exact'],v.tolist())) for k,v in sorted(a.items())}
    res.update(profiles=fmt(byprofile),cells=fmt(bycell))
    print(report(res['reference']));print(report(res['proposed']));print('change',delta,'template interval',res['template_bootstrap_95'],decisions)
    Path(file).write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for x in ['truth','baseline','proposed','output']:parser.add_argument(x)
    a=parser.parse_args();compare(a.truth,a.baseline,a.proposed,a.output)
