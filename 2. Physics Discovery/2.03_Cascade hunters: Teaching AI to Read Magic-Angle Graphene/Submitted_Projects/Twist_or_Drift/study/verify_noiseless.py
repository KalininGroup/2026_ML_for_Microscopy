"""Recompute the crop control with the original float64 search and explicit profile reductions."""
from pathlib import Path
import numpy as np
import argparse,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cascade_hunters.io import data_dir
from chreal.engine import fit_maps,Search
from chreal.library import load_qmc,add_qmc,Library
from noiseless import observations,axes
from transfer import truth
from generate_profiles import write,array_hash
def pairs(P):
    return np.where(np.isclose(np.abs(P[:,None,0]-P[None,:,0]),.02)
                    & np.isclose(P[:,None,1:],P[None,:,1:]).all(2))

def check(src,tgt,P):
    i,j=pairs(P)
    s,t=(np.log(np.maximum(x,1e-8)) for x in (src,tgt))
    a,b=s.min(1),t.min(1)
    free=(a+b).min()-(a[i]+b[j]).min()
    shared=(s+t).min()-(s[i]+t[j]).min()
    nominal=s.shape[1]//2
    fixed=(s+t)[:,nominal].min()-(s[i]+t[j])[:,nominal].min()
    best=b.argmin()
    other=b[P[:,0]!=P[best,0]].min()
    return dict(survey=P[a.argmin()].tolist(),target=P[best].tolist(),loss=float(tgt.min()),
                next_angle_log_gap=float(other-b[best]),free=float(free),shared=float(shared),fixed_gate=float(fixed))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offgrid',type=Path,required=True)
    parser.add_argument('--check',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    dev=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    ref=json.loads(a.check.read_text())
    raw=np.loadtxt(data_dir()/'theory/qmc/cascade_plot_2/aw_tot.dat')
    nu,w,A=load_qmc()
    unsorted_blocks=np.flatnonzero(raw[::len(w),0]-12!=nu)
    raw=raw[np.lexsort((raw[:,1],raw[:,0]))]
    np.testing.assert_array_equal(raw[:,0]-12,np.repeat(nu,len(w)))
    np.testing.assert_array_equal(raw[:,1],np.tile(w,len(nu)))
    np.testing.assert_array_equal(raw[:,2],A.ravel())
    lib=Library();P=lib.labels()
    X=[];keys=[]
    for mode in ('native','common'):
        group,labels,_=truth('null',lib,a.offgrid,mode)
        y,volts,gates=observations(group[labels.index('qmc')])
        X.append(y);keys.append(mode+'_qmc')
    X=np.stack(X)
    u,v=axes('wide')
    wide=X[:,np.searchsorted(volts,u)][:,:,np.searchsorted(gates,v)]
    choices=dict(wide=(u,v),exact_subset=(u[np.abs(u)<=10],v[v<=-16]),gate_subset=(u,v[v<=-16]),
                 bias_subset=(u[np.abs(u)<=10],v),zoom=axes('zoom'),bias33=axes('bias33'),
                 gate33=axes('gate33'),both33=axes('both33'))
    out=dict(unsorted_blocks=unsorted_blocks.tolist(),checked_raw_rows=len(raw),shape=list(A.shape),evaluations={},backend='original chreal.engine, float64')
    delta=[]
    for name,(bias,gate) in choices.items():
        images=X[:,np.searchsorted(volts,bias)][:,:,np.searchsorted(gates,gate)]
        if ref[name]['exact_subset']:
            np.testing.assert_array_equal(images,wide[:,np.searchsorted(u,bias)][:,:,np.searchsorted(v,gate)])
        S=Search(bias,gate,0.,9.5,11.6,1.,r_cf=(1.,))
        res=fit_maps(lib,S,images,devices=dev,dtype=np.float64,topk=1,want_tables=True)
        tables=res.pop('tables')
        assert tables.dtype==np.float64
        Z=tables.min((1,4)).transpose(1,0,2)
        np.testing.assert_allclose(Z.min(2).T,res['tk_tot'][:,:,0],atol=1.e-12,rtol=0.)
        j0=list(S.variants).index((0.,1.))
        k0=np.where((S.shifts==[0.,0.]).all(1))[0].item()
        assert np.allclose(S.maps[len(S.maps)//2],[0.,9.5])
        fixed=tables[:,j0,:,len(S.maps)//2,k0].T.copy()
        del tables
        if name=='wide':source=Z;fx=fixed
        records={}
        for i,k in enumerate(keys):
            r=check(source[i],Z[i],P)
            r['all_nuisance_fixed']=check(fx[i,:,None],fixed[i,:,None],P)
            records[k]=r
            prev=ref[name]['records'][k]
            assert prev['target']==r['target'] and prev['survey']==r['survey'],(name,k,prev,r)
            for key in ('loss','free','shared'):
                delta.append(abs(prev[key]-r[key]))
        out['evaluations'][name]=dict(records=records,sha256=array_hash(images))
        print(name, [(r['target'], round(r['free'],5),r['all_nuisance_fixed']['target']) for r in records.values()],flush=True)
    out.update(max_abs_deviation=max(delta),n_scalars=len(delta))
    assert max(delta)<1.e-5
    write(a.out,out)
if __name__=='__main__':main()
