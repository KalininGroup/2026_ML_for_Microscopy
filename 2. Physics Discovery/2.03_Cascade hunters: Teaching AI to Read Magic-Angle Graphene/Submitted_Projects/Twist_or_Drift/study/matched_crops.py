"""Finite two-by-two observation-operator check with known nuisance parameters."""
from pathlib import Path
import argparse,sys,json
import numpy as np
from crop_scan import scan,check,summarize,Library,Search,write,truth,axes,observations,array_hash
from chreal.engine import prep_maps,poly_basis

def view(obj,linear):
    z,e,g=observations(obj,linear)
    u,v=axes('wide')
    return z[np.searchsorted(e,u)][:,np.searchsorted(g,v)]

def conditional(obs,model,q):
    # Both use the public forward operator, including the original integration grid.
    # Row normalization factors depend on the setpoint, but vanish in projection.
    n,nv,ncol=obs.shape
    m=len(model)
    y=prep_maps(obs,q)
    z=prep_maps(model,q)
    corr=np.einsum('bcv,kcv->bck',y,z,optimize=True)
    costs=1.-np.maximum(0.,corr)**2
    windows=np.lib.stride_tricks.sliding_window_view(costs,17,axis=1).mean(-1)
    return np.concatenate([windows,costs.mean(1,keepdims=True)],axis=1)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offgrid',type=Path,required=True)
    parser.add_argument('--check',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    devices=list(map(int,a.devices.split(',')))
    ref=json.loads(a.check.read_text())
    lib=Library();P=lib.labels()
    frames=[];labels=[]
    for mode in ('native','common'):
        group,keys,_=truth('null',lib,a.offgrid,mode)
        frames+=group
        labels+=[mode+'_'+k for k in keys]
    u,v=axes('wide')
    subjects={k:np.stack([view(obj,l) for obj in frames]) for k,l in [('nearest',False),('linear',True)]}
    assert array_hash(subjects['linear'])==ref['sha256']
    models={k:np.stack([view(lib.cascade(i),l) for i in range(len(lib))]) for k,l in [('nearest',False),('linear',True)]}
    out=dict(summary={},cross_checks={})
    errors=[];n_known=0
    for koh,X in subjects.items():
        for est,B in models.items():
            name=koh+'_to_'+est
            full=conditional(X,B,poly_basis(u,1))[:,-1]
            y={k:[] for k in labels}
            for width in [40,30,20,10]:
                sel=np.abs(u)<=width
                Z=conditional(X[:,sel],B[:,sel],poly_basis(u[sel],1))
                if koh=='nearest' and est=='nearest':
                    S=Search(u[sel],v,0.,9.5,11.6,1.,r_cf=(1.,))
                    prof,fx,counts=scan(lib,S,X[:,sel],devices)
                    errors.append(float(np.abs(fx-Z).max()))
                    if width==40:base=prof[:,-1].copy()
                for h,k in enumerate(labels):
                    for j in range(50):
                        cur=check(full[h,:,None],Z[h,j,:,None],P)
                        profile=cur
                        if koh=='linear' and est=='nearest':
                            other=ref['samples'][k][len(y[k])]['fixed']
                            assert other['target']==cur['target'] and other['survey']==cur['survey']
                            for s in ['free','shared','loss']:
                                errors.append(abs(other[s]-cur[s]))
                        if koh=='nearest' and est=='nearest':
                            profile=check(base[h],prof[h,j],P)
                        if koh==est and k in ('native_ipt104','native_ipt106'):
                            for r in (cur,profile):
                                assert r['target']==r['survey']==[int(k[-3:])/100.,6.,.8] and r['loss']<1e-10
                                assert r['free']<0
                                n_known+=1
                        y[k].append(dict(left_V=int(v[j]) if j<49 else None,bias_limit_mV=width,
                                         fixed=cur,profiled=profile))
            out['summary'][name]={k:summarize(rows)['fixed'] for k,rows in y.items()}
            if koh==est=='nearest':
                out['summary']['nearest_to_nearest_profiled']={k:summarize(rows)['profiled'] for k,rows in y.items()}
            print(name, [(k,s['moved'],s['free']['positive']) for k,s in out['summary'][name].items()][:4],flush=True)
    out['cross_checks']=dict(max_abs_deviation=max(errors),n_exact_controls=n_known)
    assert max(errors)<1.e-9 and n_known==1600
    write(a.out,out)
if __name__=='__main__':main()
