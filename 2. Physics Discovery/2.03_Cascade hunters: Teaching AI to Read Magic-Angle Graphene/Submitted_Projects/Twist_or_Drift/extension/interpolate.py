"""Blind spectral surrogates and diagnostics against direct midpoint calculations.

An approximation uses only converged rows shared by the two original end points.
No solution at the intermediate angle is required to build the approximation.
"""
from pathlib import Path
import sys,json,argparse,csv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from analyze_real import Library,add_grid,eligibility,dump,add_run
from interlaced import design,DEV

def key(it):
    return tuple(round(it[k]*m) for k,m in zip(('theta','eps','w0w1'),(100,10,100)))

def displacement(a,b):
    """1D OT midpoint of two normalized nonnegative *discrete* spectra.

    Integrate the two empirical inverse CDFs on their union partition, and
    deposit mass at mean energy using linear weights. Preserve mean total
    spectral weight. Negative numerical tails are removed before transport.
    """
    assert a.shape==b.shape and a.ndim==2
    out=[]
    for row1,row2 in zip(a,b):
        x=np.maximum(row1,0);y=np.maximum(row2,0)
        ta=x.sum();tb=y.sum()
        assert ta>0 and tb>0
        p=x.cumsum();p/=p[-1]
        q=y.cumsum();q/=q[-1]
        edges=np.union1d(np.r_[0.,p],q)
        width=np.diff(edges)
        u=edges[:-1]+width*.5
        i=np.minimum(len(p)-1,np.searchsorted(p,u,side='right'))
        j=np.minimum(len(q)-1,np.searchsorted(q,u,side='right'))
        l=(i+j)//2;h=(i+j+1)//2
        z=(np.bincount(l,weights=width,minlength=len(p))+np.bincount(h,weights=width,minlength=len(p)))*.25*(ta+tb)
        assert np.isclose(z.sum(),.5*(ta+tb))
        out.append(z)
    return np.stack(out)

def common(cascades,limit=4.):
    ticks=[np.rint(c['nu']*10).astype(int) for c in cascades]
    for v,it in zip(ticks,cascades):
        np.testing.assert_allclose(v/10.,it['nu'],atol=1.e-6)
        assert np.all(np.diff(v)>0)
    rows=np.array(sorted(set.intersection(*(set(t) for t in ticks))))
    rows=rows[(rows>=0)&(rows<=round(limit*10))]
    assert len(rows) and rows[0]==0
    idx=[np.searchsorted(v,rows) for v in ticks]
    spectra=[np.stack([c[k][i] for k in ('Af','Ac')]) for i,c in zip(idx,cascades)]
    return rows,np.stack(spectra)

def surrogate(X,mode):
    if mode=='mean':return X.mean(0)
    if mode=='displacement' and len(X)==2:
        return np.stack([displacement(X[0,k],X[1,k]) for k in range(2)])
    raise ValueError(mode)

def expand_library(lib,mode):
    """Add the 71 surrogates. The first 86 entries and their order remain unchanged."""
    assert len(lib)==86
    bykey={key(it):it for it in lib.items}
    nodes=design()
    for t,e,r in sorted(nodes['dev']+nodes['confirm']):
        pair=[bykey[(j,10*e,r*10)] for j in (t-1,t+1)]
        rows,X=common(pair)
        f,c=surrogate(X,mode)
        name='mid%03d_e%02d_r%d'%(t,e,r)
        lib.add(name,rows/10.,lib.w,f,c,kind=mode,theta=t/100.,eps=float(e),w0w1=r/10.)
    assert len(lib)==157
    return lib

def metric(w,obs,sigma,r):
    A=obs[:,0]+r*obs[:,1]
    if sigma:A=gaussian_filter1d(A,sigma/(w[1]-w[0]),axis=-1)
    A=A[:,:,np.abs(w)<=40.+1.e-9]
    mass=np.abs(A).sum(2,keepdims=True)
    assert np.min(mass)>0 and np.isfinite(mass).all()
    B=A/mass
    return .5*np.abs(B[1:]-B[:1]).sum(2)

def score(w,ref,corners):
    ticks,Z=common([ref]+corners,3.5)
    X=Z[1:]
    names=[c['name'] for c in corners]+['mean']
    estimates=[*X,surrogate(X,'mean')]
    if len(corners)==2:
        estimates.append(surrogate(X,'displacement'));names.append('displacement')
    spectra=np.stack([Z[0]]+estimates)
    neighbors=set(range(36))-set(ticks)
    gap=np.array([(k-1 in neighbors) or (k+1 in neighbors) for k in ticks])
    record=dict(name=ref['name'],theta=ref['theta'],eps=ref['eps'],ratio=ref['w0w1'],n_common=len(ticks),
                filling=(ticks/10.).tolist(),near_gap=gap.tolist(),corners=names[:len(corners)],metrics={})
    for s,r,tag in [(1.5,.15,'projected'),(0.,.15,'projected_raw'),(1.5,1.,'total'),(0.,1.,'total_raw')]:
        per=metric(w,spectra,s,r)
        table={k:float(v.mean()) for k,v in zip(names,per)}
        av=per[:len(corners)].mean(1)
        table.update(neighbor=float(av.mean()),best_neighbor=float(av.min()),worst_neighbor=float(av.max()))
        if tag=='projected':
            record['rows']={k:v.tolist() for k,v in zip(names,per)}
            for state,mask in [('near_gap',gap),('clear',~gap)]:
                if mask.any():
                    record[state+'_means']={k:float(v[mask].mean()) for k,v in zip(names,per)}
        record['metrics'][tag]=table
    return record

def summarize(records,caption):
    if not records:return {}
    families=sorted({(r['eps'],r['ratio']) for r in records})
    result=dict(n_materials=len(records),n_families=len(families),families=families)
    for tag in ('projected','projected_raw','total','total_raw'):
        variants=['mean','neighbor','best_neighbor']
        if all('displacement'in r['metrics'][tag] for r in records):variants.append('displacement')
        stats={}
        for k in variants:
            vals=[r['metrics'][tag][k] for r in records]
            groups=[float(np.mean([v for v,r in zip(vals,records) if (r['eps'],r['ratio'])==f])) for f in families]
            stats[k]=dict(macro=float(np.mean(groups)),groups=groups,average=float(np.mean(vals)),median=float(np.median(vals)))
        result[tag]=stats
    print(caption,len(records),len(families),{k:round(z['macro'],6) for k,z in result['projected'].items()},flush=True)
    return result

def grid_controls(lib):
    m={key(c):c for c in lib.items if c['kind']=='ipt-grid'}
    pairs=[]
    for (t,e,r),it in m.items():
        if (t-2,e,r) in m and (t+2,e,r) in m:
            pairs.append(score(lib.w,it,[m[(t-2,e,r)],m[(t+2,e,r)]]))
    assert len(pairs)==56
    return pairs

def direct_cpu(lib,offgrid,op):
    orig={key(c):c for c in lib.items if c['kind']=='ipt-grid'}
    refs=Library(names=[])
    for p in sorted(offgrid.glob('ipt_*_*_*.npz')):
        if p.stem.endswith('_operator'):continue
        _,t,e,r=p.stem.split('_')
        if r=='08':r='80'
        name='ipt_'+t+'_'+e+'_'+r
        if name in refs.names:continue
        add_run(refs,p,name,int(t)/100.,int(e)/10.,int(r)/100.)
    if op and op.exists():add_run(refs,op,'ipt_105_55_80',1.05,5.5,.8)
    out={}
    for c in refs.items:
        t,e,r=key(c)
        eps=[e] if e%10==0 else [e-5,e+5]
        ratios=[r] if r%10==0 else [r-5,r+5]
        nodes=[orig[(u,v,w)] for u in (t-1,t+1) for v in eps for w in ratios]
        out[c['name']]=score(lib.w,c,nodes)
    return list(out.values())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--offgrid',type=Path)
    parser.add_argument('--operator',type=Path)
    parser.add_argument('--interlaced',type=Path)
    parser.add_argument('--stage',choices=['dev','confirm','both'],default='dev')
    parser.add_argument('--final',action='store_true')
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    lib=Library();orig={key(c):c for c in lib.items}
    groups={'grid':grid_controls(lib)}
    excluded={}
    if a.offgrid:
        ref=direct_cpu(lib,a.offgrid,a.operator)
        groups['midpoints']=[r for r in ref if r['eps']==6. and r['ratio']==.8]
        groups['external']=[r for r in ref if not (r['eps']==6. and r['ratio']==.8)]
        if a.final:assert len(groups['midpoints'])==len(groups['external'])==5
    if a.interlaced:
        for stage in (['dev','confirm'] if a.stage=='both' else [a.stage]):
            groups[stage]=[];groups[stage+'_strict']=[];excluded[stage]=[]
            for t,e,r in design()[stage]:
                folder=a.interlaced/('th%03d_e%02d_r%d'%(t,e,r))
                if not (folder/'cpu_check.json').exists():
                    if a.final:raise RuntimeError('Missing verification for '+folder.name)
                    continue
                missing=add_grid(lib,folder,'gpu')
                if missing:
                    excluded[stage].append(missing);continue
                it=lib.items[-1]
                assert key(it)==(t,e*10,r*10)
                sel=eligibility(it)
                if not sel['eligible']:
                    excluded[stage].append(dict(name=it['name'],**sel));continue
                records=score(lib.w,it,[orig[(j,10*e,r*10)] for j in (t-1,t+1)])
                groups[stage].append(records)
                if sel['strict']:groups[stage+'_strict'].append(records)
            if a.final:assert len(groups[stage])+len(excluded[stage])==len(design()[stage])
    report={k:summarize(vals,k) for k,vals in groups.items()}
    for k,vals in groups.items():
        if not k.endswith('_strict'):dump(a.out/('error_'+k+'.json'),vals)
    dump(a.out/'summary.json',dict(groups=report,excluded=excluded,final=a.final))

if __name__=='__main__':main()
