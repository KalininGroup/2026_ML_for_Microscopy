"""Recompute all 196 matched conditional windows, preserving each individual decision for display."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from matched_crops import view,conditional,poly_basis,scan,check,summarize,Library,Search,write,truth,axes,array_hash


def main():
    parser=argparse.ArgumentParser()
    for arg in ('offgrid','summary','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--display',type=Path)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    devices=list(map(int,a.devices.split(',')))
    ref=json.loads(a.summary.read_text())['summary']
    lib=Library();P=lib.labels()
    frames=[];labels=[]
    for mode in ('native','common'):
        group,keys,_=truth('null',lib,a.offgrid,mode)
        frames+=group
        labels+=[mode+'_'+k for k in keys]
    u,v=axes('wide')
    X=np.stack([view(obj,False) for obj in frames])
    B=np.stack([view(lib.cascade(i),False) for i in range(len(lib))])
    full=conditional(X,B,poly_basis(u,1))[:,-1]
    y={k:[] for k in labels}
    if a.display:
        a.display.mkdir(exist_ok=True,parents=True)
        for k,img in zip(labels,X):
            normalized=img/img.mean(axis=0,keepdims=True)
            np.savez_compressed(a.display/('nearest_'+k+'.npz'),normalised=normalized,bias=u,gate=v)
    for width in [40,30,20,10]:
        sel=np.abs(u)<=width
        Z=conditional(X[:,sel],B[:,sel],poly_basis(u[sel],1))
        S=Search(u[sel],v,0.,9.5,11.6,1.,r_cf=(1.,))
        prof,fx,counts=scan(lib,S,X[:,sel],devices)
        np.testing.assert_allclose(fx,Z,atol=1.e-10,rtol=0.)
        if width==40:
            base=prof[:,-1].copy()
        for h,k in enumerate(labels):
            for j in range(50):
                condition=check(full[h,:,None],Z[h,j,:,None],P)
                profile=check(base[h],prof[h,j],P)
                y[k].append(dict(left_V=int(v[j]) if j<49 else None,bias_limit_mV=width,
                                 fixed=condition,profiled=profile))
    for k,data in y.items():
        stats=summarize(data)
        for condition,summary in [('fixed','nearest_to_nearest'),('profiled','nearest_to_nearest_profiled')]:
            old=ref[summary][k];new=stats[condition]
            for field in ('moved','n','hist','low','high','max_abs_change'):
                assert new[field]==old[field]
            for nuisance in ('free','fixed_gate','shared'):
                for measure in old[nuisance]:
                    assert abs(new[nuisance][measure]-old[nuisance][measure])<1.e-10
        print(k,stats['profiled']['moved'],data[150]['profiled']['survey'],data[150]['profiled']['target'],flush=True)
    write(a.output,dict(sha256=array_hash(X),samples=y,method='nearest_to_nearest_profiled'))
if __name__=='__main__':
    main()
