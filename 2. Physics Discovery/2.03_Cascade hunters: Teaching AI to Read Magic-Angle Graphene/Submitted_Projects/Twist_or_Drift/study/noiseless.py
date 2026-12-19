"""Mechanism check requested by Claude. Compare exact crops of a single noiseless realization."""
from pathlib import Path
import numpy as np
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cascade_hunters.forward import nuisance_off,make_pseudo,Grid
from chreal.engine import Search
from profile_gate import profile
from transfer import truth,Library
from continuous import render_rows
from decision import paired_scores,edges
from pairs import axes
from generate_profiles import write,array_hash

def observations(item,linear=True):
    p=nuisance_off()
    p.update(T_exp=11.6,V_mod=1.,sigma_E=0.,dE0=0.,gamma_tip=0.,r_cf=1.,sigma_nu=0.,c_nl=0.,
             V_set=-75.,I_set=-.55,V_cnp=0.,dV_per_nu=9.5,kappa=0.,c1=0.,c2=0.)
    v=np.unique(np.r_[np.linspace(-75.,75.,301),np.linspace(-10.,10.,81)])
    g=axes('reservoir')[1]
    frame,kw=render_rows(item,p,g) if linear else (item,p)
    B=make_pseudo(frame,kw,Grid(v,g),np.random.default_rng(42),max_nu_gap=.151,clip_gate=False,noise=False)
    assert np.isfinite(B['didv']).all()
    return B['didv'],v,g

def report(Z,S,lib,keys):
    P=lib.labels()
    n=len(Z)
    z=paired_scores(S,Z,np.arange(n),P)
    i,j=edges(P)
    records={}
    for h,name in enumerate(keys):
        s=np.log(np.maximum(1.e-8,S[h].astype(float))).min(1)
        t=np.log(np.maximum(1.e-8,Z[h].astype(float))).min(1)
        k=t.argmin();b=s.argmin()
        best_same=(s+t).argmin()
        best_pair=(s[i]+t[j]).argmin()
        records[name]=dict(survey=P[b].tolist(),target=P[k].tolist(),loss=float(Z[h].min()),
                univariate_theta_changed=bool(P[b,0]!=P[k,0]),best_H0=P[best_same].tolist(),
                best_H1=[P[i[best_pair]].tolist(),P[j[best_pair]].tolist()],
                free=float(z['free'][h]),shared=float(z['shared'][h]))
    return records

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offgrid',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    dev=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    lib=Library();items=[];labels=[]
    for mode in ('common','native'):
        group,keys,_=truth('null',lib,a.offgrid,mode)
        items+=group;labels+=[mode+'_'+k for k in keys]
    data=[]
    for it in items:
        X,bias,gate=observations(it)
        data.append(X)
    data=np.stack(data)
    V,G=axes('wide')
    fields={k:axes(k) for k in ('wide','zoom','bias33','gate33','both33')}
    fields.update(gate_subset=(V,G[G<=-16]),bias_subset=(V[np.abs(V)<=10],G),
                  exact_subset=(V[np.abs(V)<=10],G[G<=-16]))
    out={};ref=None
    for field,(v,g) in fields.items():
        ib=np.searchsorted(bias,v);ig=np.searchsorted(gate,g)
        assert np.array_equal(bias[ib],v) and np.array_equal(gate[ig],g)
        X=np.ascontiguousarray(data[:,ib][:,:,ig])
        exact=bool(np.isin(v,V).all() and np.isin(g,G).all())
        if field=='wide':wide=X
        elif exact:assert np.array_equal(X,wide[:,np.searchsorted(V,v)][:,:,np.searchsorted(G,g)])
        S=Search(v,g,0.,9.5,11.6,1.,r_cf=(1.,))
        Z,info=profile(lib,S,X,devices=dev)
        if ref is None:ref=Z
        records=report(Z,ref,lib,labels)
        if field=='wide':
            assert all(q['free']<=1.e-8 and q['shared']<=1.e-8 for q in records.values())
        print(field,[(k,records[k]['target'],round(records[k]['free'],4)) for k in ('native_qmc','common_qmc','native_ipt105')],flush=True)
        out[field]=dict(exact_subset=exact,shape=list(X.shape[1:]),sha256=array_hash(X),records=records)
    write(a.out,out)
if __name__=='__main__':main()
