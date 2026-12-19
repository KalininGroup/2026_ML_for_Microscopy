"""Generate and fit unlisted 0.02-degree transitions. See physics/extension/INTERLACED_STATISTICS.md.

This program never inserts direct solutions in the estimator. It generates
observations with one library and estimates parameters using a separate one.
"""
from pathlib import Path
import sys,json,time,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'physics'/'extension' if (ROOT/'physics').exists() else ROOT/'extension'))
from interpolate import expand_library,design,add_grid,eligibility,Library
from cascade_hunters._pseudoexp import TheoryCascade
from continuous import audit_extent
from pairs import draw,simulate,axes,REGIMES
from profile_gate import profile,search
from decision import paired_scores
from controls import registration
from registered import run,COLUMNS
from registered_eval import PICKS
from registered_dev import OPTIONS
from acquisition import cut
from generate_profiles import write,utc,array_hash
SEEDS={'dev':6218121,'confirm':6218122}
FIELDS=('bias33','zoom')
LIBRARIES=('original','mean','displacement')

def catalogue(base,stage,partial=False):
    """Eligible directed transitions, with no reference to data quality or fitted predictions."""
    L=Library(names=[])
    allowed={};coverage={}
    for t,e,r in design()[stage]:
        leaf='th%03d_e%02d_r%d'%(t,e,r)
        folder=base/leaf
        if not (folder/'cpu_check.json').exists():
            if partial:continue
            raise RuntimeError('Missing fixed-state CPU check: '+leaf)
        excluded=add_grid(L,folder,'gpu')
        if excluded:
            coverage[leaf]=excluded
            continue
        j=len(L)-1
        assert np.allclose([t/100.,e,r/10.],L.labels()[j])
        coverage[leaf]=status=eligibility(L.items[j])
        if status['eligible']:allowed[(t,e,r)]=(j,status['strict'])
    edges=[]
    for (t,e,r),(j,keep) in allowed.items():
        for u in (t-2,t+2):
            if (u,e,r) not in allowed:continue
            k,good=allowed[(u,e,r)]
            edges.append(dict(t=t,u=u,e=e,r=r,source=j,other=k,strict=keep and good))
    assert len(edges)%2==0 and len(edges)>0
    return L,edges,coverage

def model():
    base=Library()
    lib=Library(names=[])
    assert np.allclose(base.w,lib.w)
    lib.items=list(base.items)
    indexes={'original':np.arange(86)}
    for mode in LIBRARIES[1:]:
        expanded=expand_library(Library(),mode)
        assert base.names==expanded.names[:86]
        indexes[mode]=np.r_[np.arange(86),np.arange(len(lib),len(lib)+71)]
        lib.items.extend(expanded.items[86:])
    assert len(lib)==228
    assert np.array_equal(lib.labels()[indexes['mean']],lib.labels()[indexes['displacement']])
    return lib,indexes

def matched(a,b):
    # Both maps use the same available knots. Positions are determined by the
    # prospective pair, irrespective of the hidden outcome.
    ticks,ia,ib=np.intersect1d(np.rint(a.nu*10).astype(int),np.rint(b.nu*10).astype(int),return_indices=True)
    assert np.array_equal(np.round(a.nu[ia],7),np.round(b.nu[ib],7))
    return [TheoryCascade(c.w,ticks/10.,c.Af[j],c.Ac[j],c.meta) for c,j in [(a,ia),(b,ib)]]

def render(truth,edges,stage,mode,reps):
    seed=SEEDS[stage]
    X=[];Y=[];meta=[]
    for e in edges:
        frames=[truth.cascade(e[k]) for k in ('source','other')]
        if mode=='common':frames=matched(*frames)
        for rep in range(reps):
            rng=np.random.default_rng(np.random.SeedSequence([seed,e['t'],e['u'],e['e'],e['r'],rep]))
            v0=rng.uniform(-.375,.375);g0=rng.uniform(-.015,.015)
            sv,sg=rng.choice([-1.,1.],size=2)
            p0,p1=draw(rng),draw(rng)
            p0.update(V_cnp=v0,dV_per_nu=9.5*(1+g0))
            seeds=rng.integers(1,2**32-1,size=9)
            assert len(np.unique(seeds))==9
            parent=len(X)
            X.append(simulate(frames[0],p0,'wide',int(seeds[0]),True))
            n0,gap0=audit_extent(frames[0],p0,axes('wide')[1])
            for s,(drift,(dv,dg)) in enumerate(REGIMES.items()):
                p1.update(V_cnp=v0+dv*sv,dV_per_nu=9.5*(1+g0+dg*sg))
                for y,c in enumerate(frames):
                    Y.append(simulate(c,p1,'reservoir',int(seeds[1+2*s+y]),True))
                    no,gap=audit_extent(c,p1,axes('zoom')[1])
                    meta.append(dict(t=e['t'],u=e['u'],eps=e['e'],r=e['r'],strict=e['strict'],
                        block=parent,rep=rep,drift=drift,y=y,n_out=no,survey_out=n0,gap=gap,gap0=gap0))
    return np.stack(X),np.stack(Y),meta

def measure(lib,indexes,S,T,parent,src,field,gpus):
    """No angle, class or other test label is accepted here."""
    scores,stats=run(S,T,parent,field,devices=gpus,**OPTIONS[PICKS[field]])
    target,perf=profile(lib,search(field),T,devices=gpus)
    scores['align'],scores['unaligned']=registration(S,T,parent,field)
    for name in LIBRARIES:
        idx=indexes[name]
        labels=lib.labels()[idx]
        z=paired_scores(src[:,idx],target[:,idx],parent,labels)
        for key in ('shared','free','locked','source_loss','target_loss'):scores[name+'_'+key]=z[key]
        for role in ('source','target'):scores[name+'_'+role]=labels[z[role+'_best'].astype(int)]
    return scores,dict(registration=stats,template=perf,target_sha256=array_hash(T))

def batch(a,lib,indexes,L,edges,mode,idx):
    label='%s_%s_%03d'%(a.stage,mode,idx)
    out=a.out/label
    out.mkdir(exist_ok=True,parents=True)
    spec=dict(stage=a.stage,seed=SEEDS[a.stage],reps=a.reps,edges=edges,mode=mode)
    if (out/'done.json').exists():
        assert json.loads((out/'done.json').read_text())['config']==spec
        return
    start=time.perf_counter()
    print(utc(),label,'rendering',len(edges),'directions',flush=True)
    S,Y,meta=render(L,edges,a.stage,mode,a.reps)
    parent=np.repeat(np.arange(len(S)),8)
    np.testing.assert_array_equal(parent,[r['block'] for r in meta])
    src,perf=profile(lib,search('wide'),S,devices=a.gpus)
    result=dict(config=spec,survey=perf,survey_sha256=array_hash(S),pool_sha256=array_hash(Y),fields={})
    for field in FIELDS:
        vals,stat=measure(lib,indexes,S,cut(Y,field),parent,src,field,a.gpus)
        assert all(np.isfinite(v).all() for v in vals.values())
        np.savez_compressed(out/(field+'.npz'),**vals)
        result['fields'][field]=stat
        print(utc(),label,field,len(parent),round(stat['template']['seconds'],2),flush=True)
    result['seconds']=time.perf_counter()-start
    write(out/'label.json',meta)
    write(out/'done.json',result)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solutions',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=list(SEEDS),required=True)
    parser.add_argument('--modes',nargs='+',choices=['native','common'],default=['native','common'])
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--block-size',type=int,default=6)
    parser.add_argument('--pilot',action='store_true',help='Two directions in a partial dev library. Use a separate root.')
    a=parser.parse_args()
    if a.pilot:assert a.stage=='dev' and 'pilot' in a.out.name
    a.reps=2 if a.pilot else 12
    a.gpus=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    L,edges,coverage=catalogue(a.solutions,a.stage,partial=a.pilot)
    if a.pilot:edges=edges[:2]
    base=dict(stage=a.stage,seed=SEEDS[a.stage],reps=a.reps,edges=edges,coverage=coverage,block_size=a.block_size)
    marker=a.out/(a.stage+'_plan.json')
    if marker.is_file():assert json.loads(marker.read_text())==base
    else:write(marker,base)
    lib,indexes=model()
    for mode in a.modes:
        for i in range(0,len(edges),a.block_size):
            batch(a,lib,indexes,L,edges[i:i+a.block_size],mode,i//a.block_size)

if __name__=='__main__':main()
