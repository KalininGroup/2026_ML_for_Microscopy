"""Compare both fillings on strictly validated paired fine-mesh restarts."""
from pathlib import Path
import numpy as np
import argparse,json

def report(root,verify):
    trials=json.loads((root/'trials.json').read_text())
    assert len({tuple(t['point']) for t in trials})==len(trials)
    f=np.array([t['point'][1]*10+t['point'][2]for t in trials])
    raw=np.array([t['old']for t in trials])
    q=[t for t in trials if 'Q' in t['cases']]
    assert len(q)==len(set(f))
    for t in q:
        assert t['point'][0]==min([v['point'][0]for v in trials if v['point'][1:]==t['point'][1:]],key=lambda k:(abs(k-105),k))
    records=[v for t in trials for v in t['records'].values()]
    assert len(records)==4*(len(trials)+len(q))
    for r in records:
        if r['valid']:
            assert r['converged'] and r['next_dsig']<.0005 and r['next_ddm']<.00005 and r['filling_error']<2.e-6
        if r['converged']:assert r['cpu_error']<5.e-9
    info=dict(n=len(records),converged=sum(r['converged'] for r in records),
              verified=sum(r['valid'] for r in records),max_cpu=max(r.get('cpu_error',0.) for r in records),
              n_materials=len(trials),initial=(raw>.05).sum(0).tolist(),controls=len(q),seed=912713)
    def values(matrix,c,key):
        return np.array([[v['pairs'][c+'_'+x][key] if v['pairs'][c+'_'+x]['valid'] else np.nan
                         for x in ('20','28')]for v in matrix])
    for key in ('tv','native'):
        z=values(trials,'P',key)
        good=np.isfinite(z).all(1)
        orig=raw[good]>.05
        final=z[good]>.05
        families=np.unique(f[good])
        d=info[key]=dict(complete=int(good.sum()),families=families.tolist(),initial=orig.sum(0).tolist(),
            final=final.sum(0).tolist(),lost=(orig&~final).sum(0).tolist(),new=(~orig&final).sum(0).tolist(),
            retained=(orig&final).sum(0).tolist(),counts=np.isfinite(z).sum(0).tolist(),final_all=(z>.05).sum(0).tolist())
        if len(families):
            profiles=np.stack([np.c_[orig,final][f[good]==g].mean(0) for g in families])
            d['rates']=profiles.mean(0).tolist()
            delta=profiles[:,3]-profiles[:,2]
            sample=np.random.default_rng(912713).integers(len(profiles),size=(20000,len(profiles)))
            d['interval']=np.percentile(delta[sample].mean(1),[2.5,97.5]).tolist()
            d['difference']=float(delta.mean())
        d['success']=bool(good.sum()>=30 and len(families)>=10 and d['interval'][0]>0 and d['rates'][0]>d['rates'][1])
        lo=z>.05;hi=lo|~np.isfinite(z)
        bounds=np.c_[lo[:,1].astype(int)-hi[:,0],hi[:,1].astype(int)-lo[:,0]]
        d['bounds_all']=np.stack([bounds[f==i].mean(0)for i in np.unique(f)]).mean(0).tolist()
        u=values(q,'P',key);v=values(q,'Q',key)
        valid=np.isfinite(u+v)
        same=(u>.05)==(v>.05)
        d['control']=dict(pairs=valid.sum(0).tolist(),same=(valid&same).sum(0).tolist(),Q=(valid&(v>.05)).sum(0).tolist(),
                          P=(valid&(u>.05)).sum(0).tolist())
        print(key,d['success'],d['complete'],d['initial'],d['final'],d.get('interval'),d['control'])
    dest=root/'summary.json'
    if verify: assert json.loads(dest.read_text())==info
    else:dest.write_text(json.dumps(info,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    report(a.folder,a.verify)
