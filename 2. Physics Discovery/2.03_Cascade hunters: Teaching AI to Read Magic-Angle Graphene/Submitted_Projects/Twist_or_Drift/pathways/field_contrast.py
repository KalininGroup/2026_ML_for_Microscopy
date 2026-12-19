"""Apply the existing shape criterion with matched starting paths and audit the energy window."""
from field_paths import (Path,sys,runfolder,os,ROOT,save,argparse,json,FIELDS,TEMPS)
import numpy as np, csv, functools, itertools
sys.path.insert(0,str(ROOT/'scripts'))
import fields_common as f

T0,T1=f.T_TRAIN,f.T_TEST
assert (T0,T1)==(11.6,46.4) and tuple(FIELDS)==f.SCHEMES
@functools.lru_cache(maxsize=2)
def raw_qmc(t):
    return f.load_qmc(os.environ['CASCADE_HUNTERS_DATA'],t)
def reference(t,targets,grid):
    nu,w,A=raw_qmc(t)
    rows=f.interp_rows(nu,A,targets,f.QMC_MAX_GAP)
    v=f.gaussian_filter1d(rows,1.5/(w[1]-w[0]),axis=-1,mode='nearest')
    q=np.clip(np.array([np.interp(grid.Epad,w,r) for r in v]),0.,None)
    assert np.isfinite(q).all()
    return q
def support(t):
    nu,w,A=raw_qmc(t)
    return np.isfinite(f.interp_rows(nu,A[:,:2],f.TARGETS,f.QMC_MAX_GAP)).all(axis=1)
def source(folder,s,t,strict=True):
    meta=json.loads((folder/'cpu_check.json').read_text())
    with (folder/'convergence.csv').open() as fp:
        conv={round(float(v['nu']),3):v for v in csv.DictReader(fp)}
    assert meta['max_cpu_difference']<5e-9
    with np.load(folder/'spectrum.npz',allow_pickle=False) as raw:
        v=raw['nu']
        assert all(conv[round(x,3)]['converged']=='True' for x in v)
        occ=np.array([float(conv[round(x,3)]['solver_nu']) for x in v])
        assert meta['states']==len(occ)
        use=abs(v-occ)<.0002
        assert np.allclose(v[~use],meta['excess_filling_error'])
        if not strict:use[:]=True
        w=raw['w']
        assert np.allclose(np.diff(w),f.DW) and np.all(np.diff(occ)>0)
        return dict(scheme=s,T=t,nu_nom=v[use],nu=occ[use],w=w,Af=raw['Af'][use],Ac=raw['Ac'][use])
def areas(g,src,Q,targets,t):
    ref=g.window(Q)
    inside=abs(g.E)<=40.
    c={}
    for s,record in src.items():
        z,fb=record[t].at(targets)
        assert not fb.any()
        full=g.window(z)
        v=.5*abs(full-ref)
        wt=np.ones(len(g.E))*f.DW
        wt[[0,-1]]*=.5
        a,b=v@(wt*inside),v@(wt*~inside)
        np.testing.assert_allclose(a+b,f.tv(full,ref),atol=2.e-15)
        assert min(a.min(),b.min())>=0.
        renorm=lambda x:x[:,inside]/np.trapezoid(x[:,inside],dx=f.DW,axis=1)[:,None]
        tv40=f.tv(renorm(full),renorm(ref))
        c[s]=dict(inner=a,outer=b,full=a+b,standalone40=tv40)
    gains={s:{k:float((c['LMF'][k]-c[s][k]).mean()) for k in c[s]} for s in ('HF','HF2')}
    return dict(rows=targets.tolist(),cost={s:{k:v.tolist() for k,v in m.items()} for s,m in c.items()},gain=gains)
def anchored(a,strict=True):
    # Rebuild the registered SHAPE anchored losses using the original input directories.
    original={}
    for t in (T0,T1):
        for s in FIELDS:
            if s=='LMF':path=a.lmf/f'th105_e06_r8_T{round(t*10)}'
            elif t==T0:path=a.fields/f'th105_e06_r8_{s}'
            else:path=a.hot/f'th105_e06_r8_{s}_T464'
            original[s,t]=source(path,s,t,strict)
    g=f.Grid(75.)
    src={s:{t:f.Source(original[s,t],g) for t in (T0,T1)} for s in FIELDS}
    fit=json.loads((a.original/'confirm.json').read_text())
    wide=json.loads((a.original/'sens/window75.json').read_text())
    targets=np.array(fit['targets'])
    assert fit['targets']==wide['targets']
    valid=support(T0)&support(T1)
    for s in FIELDS:
        for t in (T0,T1):valid &= src[s][t].has_row(f.TARGETS)
    np.testing.assert_array_equal(targets,f.TARGETS[valid])
    response={}
    for t in (T0,T1):
        q=reference(t,targets,g)
        value=areas(g,src,q,targets,t)
        errs=[]
        for s in FIELDS:
            for tag,study in [('standalone40',fit),('full',wide)]:
                series=np.asarray(value['cost'][s][tag])
                errs.append(abs(series.mean()-study['cost']['c0'][s][str(t)]))
                if 'rows' in study:
                    errs.append(np.max(abs(series-study['rows']['c0'][s][str(t)])))
        value['max_error']=float(max(errs))
        print('filtered' if strict else 'original',t,value['gain'],value['max_error'],flush=True)
        if not strict:assert value['max_error']<1e-10
        response[str(t)]=value
    save(a.dest/('filtered.json' if strict else 'original.json'),response)
def get_sources(a):
    runs={}
    for t,s,d in itertools.product((T0,T1),FIELDS,'UD'):
        runs[s,t,d]=source(runfolder(a,s,round(t*10),d),s,t)
    return runs
def change(runs):
    g=f.Grid(40.)
    out={}
    for t,s in itertools.product((T0,T1),FIELDS):
        u,d=(f.Source(runs[s,t,h],g) for h in 'UD')
        nu=f.TARGETS[u.has_row(f.TARGETS)&d.has_row(f.TARGETS)]
        gap=f.tv(g.window(u.at(nu)[0]),g.window(d.at(nu)[0]))
        lookup=lambda r:float(gap[nu==r][0]) if r in nu else None
        out[f'{s}_{t}']=dict(rows=nu.tolist(),tv=gap.tolist(),mean=float(gap.mean()),over=int(sum(gap>.05)),
            two=lookup(2.),upper=lookup(2.8),peak=float(max(gap)),at_peak=float(nu[np.argmax(gap)]))
    return out
def compare(a):
    runs=get_sources(a)
    results=dict(change=change(runs),comparisons={})
    ok=support(T0)&support(T1)
    for z in runs.values():ok &= f.Source(z,f.Grid(40.)).has_row(f.TARGETS)
    results['complete']=f.TARGETS[ok].tolist()
    for c1,c2 in itertools.product('UD',repeat=2):
        paths={T0:c1,T1:c2}
        for window in (40,75):
            g=f.Grid(float(window))
            src={s:{t:f.Source(runs[s,t,paths[t]],g) for t in paths} for s in FIELDS}
            eligible=support(T0)&support(T1)
            for s in FIELDS:
                for t in paths:eligible &= src[s][t].has_row(f.TARGETS)
            for label,valid in [('complete',ok),('specific',eligible)]:
                key=f'{c1}{c2}_{window}_{label}'
                path=a.dest/(key+'.json')
                targets=f.TARGETS[valid]
                if not path.exists():
                    q={t:reference(t,targets,g) for t in paths}
                    r=f.analyse(src,q,targets,oracle=False)
                    if window==75:r['bands']={str(t):areas(g,src,q[t],targets,t) for t in paths}
                    save(path,r)
                r=json.loads(path.read_text())
                assert r['targets']==targets.tolist()
                row=dict(n=len(targets))
                for s in ('HF','HF2'):
                    study=r['schemes'][s]
                    row[s]={k:study[str(T1)][k]['mean'] for k in ('anch','disp','shape','cal','prof')}
                    row[s]['verdict']=study['verdict']
                    if window==75:
                        band=r['bands'][str(T1)]['gain'][s]
                        prior=results['comparisons'][f'{c1}{c2}_40_{label}'][s]
                        assert abs(band['standalone40']-prior['anch'])<1e-10 and abs(band['full']-row[s]['anch'])<1e-10
                        row[s]['bands']=band
                print(key,len(targets),round(row['HF2']['shape'],5),row['HF2']['verdict'],flush=True)
                results['comparisons'][key]=row
    all4=[v['HF2']['verdict'] for k,v in results['comparisons'].items() if k.endswith('_40_complete')]
    assert len(all4)==4
    results['robust']=all(s=='SHAPE GAIN' for s in all4) and len(results['complete'])>=18
    save(a.dest/'summary.json',results)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('field_paths'))
    p.add_argument('--bidir',type=Path,default=Path('bidir'))
    p.add_argument('--lmf',type=Path,default=Path('thermal_reference'))
    p.add_argument('--fields',type=Path,default=Path('fields'))
    p.add_argument('--hot',type=Path,default=Path('fields_thermal'))
    p.add_argument('--original',type=Path,default=Path('results/fields_shape'))
    p.add_argument('--dest',type=Path,default=Path('field_branches'))
    p.add_argument('--stage',choices=['anchored','paths'],required=True)
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    if a.stage=='anchored':
        anchored(a,False)
        anchored(a,True)
    else:compare(a)
