"""Post hoc test of conservative rebinning when deploying previously fitted maps.

The historic correction stays untouched. This whole comparison executes in a
separate process and writes no data to the saved transfer study.
"""
from pathlib import Path
import numpy as np
import sys,json,argparse
from choi import SiteLibrary,measurements,sha,dump,utc,Search
from analyze_real import (PANELS,load_panel,select,make_search,folds,fit_maps_multi,CONFIG,decode)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import transfer_library as tl
import transfer_common as tc

def edges(x):
    return np.r_[1.5*x[0]-.5*x[1],(x[1:]+x[:-1])*.5,1.5*x[-1]-.5*x[-2]]

def finite(A,w,Tw):
    # T is continuous piecewise linear. Explicitly insert the kink at zero
    # inside the central cell. The CDF has one linear piece per moved half-cell.
    h=w[1]-w[0];j=len(w)//2
    assert len(w)%2 and w[j]==0 and Tw[j]==0 and np.allclose(np.diff(w),h)
    assert np.all(np.diff(Tw)>0.)
    assert np.allclose(np.diff(Tw[:j+1]),Tw[j]-Tw[j-1])
    assert np.allclose(np.diff(Tw[j:]),Tw[j+1]-Tw[j])
    eq=edges(w);tz=np.insert(edges(Tw),j+1,0.)
    x=np.atleast_2d(A)
    F=np.cumsum(np.pad(x*h,((0,0),(1,0))),axis=1)
    F=np.insert(F,j+1,F[:,j]+x[:,j]*h*.5,axis=1)
    out=np.stack([np.diff(np.interp(eq,tz,f))/h for f in F])
    if tz[0]>=eq[0] and tz[-1]<=eq[-1]:
        np.testing.assert_allclose(out.sum(1),x.sum(1),atol=5.e-13,rtol=1.e-12)
    if np.array_equal(w,Tw):
        np.testing.assert_allclose(x,out,atol=2.e-12,rtol=1.e-11)
        return x.copy()
    return out

def verify(specs):
    rng=np.random.default_rng(81459)
    w=.25*np.arange(-48,49);j=48
    x=rng.random((8,len(w)))**2
    old=tc.pushforward(x,w,w)
    smooth=.25*x[:,2:]+.5*x[:,1:-1]+.25*x[:,:-2]
    historic=float(np.max(abs(old[:,1:-1]-smooth)))
    assert historic<1.e-12
    errors={}
    for name,p in specs.items():
        if p is None:continue
        kind,par,_=tc.unpack(*p)
        z=tc.energy_map(w,kind,par)
        predicted=finite(x,w,z)
        ev=edges(w)
        literal=np.zeros_like(predicted)
        for k in range(len(w)):
            v=ev[k:k+2] if k!=j else np.array([ev[k],0.,ev[k+1]])
            b=tc.energy_map(v,kind,par)
            for i in range(len(v)-1):
                overlap=np.maximum(0.,np.minimum(ev[1:],b[i+1])-np.maximum(ev[:-1],b[i]))
                mass=x[:,k,None]*(v[i+1]-v[i])
                literal+=mass*overlap/((b[i+1]-b[i])*.25)
        diff=float(np.max(abs(predicted-literal)))
        np.testing.assert_allclose(predicted,literal,atol=5.e-13,rtol=1.e-12)
        errors[name]=diff
    return dict(max_three_tap_error=historic,max_overlap=errors)

def score(lib,k,devices):
    p=load_panel(*PANELS[k]) if k<4 else measurements()
    b,g,X,nu=select(p);W=folds(nu)
    if k<4:G=make_search(p,b,g)
    else:
        G=Search(b,g,p['V_cnp'],p['dV'],p['T_K'],1. if k==4 else np.sqrt(2.),
                 r_cf=tuple(CONFIG['r_cf']),dVcnp=p['dV']*np.linspace(-.20,.20,17),dV_rel=np.linspace(-.08,.08,17))
    R=fit_maps_multi(lib,G,X[None],W,devices=devices,topk=8,dtype=np.float32 if devices else np.float64)
    cases=[]
    for j in range(3):
        i=int(R['tk_tot'][:,j,0,0].argmin())
        z=R['tk_col'][i,j,0,0]
        cfg=R['tk_cfg'][i,j,0,0]
        cases.append(dict(material=lib.names[i],point=lib.labels()[i].tolist(),fit=decode(G,cfg),
                      train=float(np.average(z,weights=W[j])),test=float(np.average(z,weights=W[3-j if j else 0]))))
    return dict(choices=cases,loss=float(np.mean([x['test'] for x in cases[1:]])))

def corrected(spec,method):
    if method=='historic':return tl.corrected_library(spec)
    saved=tc.pushforward
    try:
        tc.pushforward=finite
        return tl.corrected_library(spec)
    finally:
        tc.pushforward=saved

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fits',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    devices=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    specs=tl.library_specs(tl.load_fits(a.fits))
    tests=verify(specs)
    print(tests,flush=True)
    lib0=tl.corrected_library()
    lib1=corrected(specs['identity'],'volume')
    for s,t in zip(lib0.items,lib1.items):
        for k in ('Af','Ac','nu'):
            np.testing.assert_allclose(s[k],t[k],rtol=0.,atol=2e-14)
    if a.check:return
    loc=a.out;loc.mkdir(parents=True,exist_ok=True)
    out={}
    digest=sha(a.fits)
    groups=dict(wong=[0,1],oh=[2,3],choi=[4],choi_rms=[5])
    for name,spec in specs.items():
        result=out[name]={}
        for method in ('historic','volume'):
            if (name=='original' and method=='volume') or (name=='identity' and method=='volume'):
                # Exact input equality was verified above. Reuse the fitted result.
                result[method]=out['original']['historic']
                continue
            target=loc/(name+'_'+method+'.json')
            if not target.is_file():
                print(utc(),name,method,flush=True)
                lib=corrected(spec,method)
                runs=[score(lib,k,devices) for k in range(6)]
                dump(target,dict(rows=runs,input_sha=digest,method=method,transform=name))
            z=json.loads(target.read_text())
            assert z['input_sha']==digest and z['method']==method and z['transform']==name
            result[method]=z['rows']
        ref=out['original']['historic']
        summary={}
        for d,idx in groups.items():
            summ=summary[d]={}
            for method in ('historic','volume'):
                summ[method]=float(np.mean([ref[i]['loss']-result[method][i]['loss'] for i in idx]))
            summ['different']=sum(result['historic'][i]['choices'][j]['material']!=
                                  result['volume'][i]['choices'][j]['material'] for i in idx for j in (1,2))
        result['gain']=summary
        print(name,summary,flush=True)
    main=out['C2@11.6']['gain']
    dump(loc/'summary.json',dict(tests=tests,groups=groups,transforms=specs,input_sha=digest,scores=out,
          all_lower=all(main[k]['volume']>0 for k in ('wong','oh','choi'))))
if __name__=='__main__':main()
