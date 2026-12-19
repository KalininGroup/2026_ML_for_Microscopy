"""Audit integer receipts, reconstruct weighted contrasts and optionally rerun all branch choices."""
from pathlib import Path
import argparse, csv, datetime, json, statistics, subprocess, sys, tempfile
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run as R
C=np.array(list(np.ndindex(4,4,4)),dtype=np.int16)
D=np.abs(C[:,None]-C[None,:])
DIAG=(D.max(-1)==1)&(D.sum(-1)>1)
TRAVEL=D.sum(-1)
FIELDS=('exact_pct','requests','travel','guards_pct','first_pct')
NAMES=R.ARMS


def check_volume(file,v,cap,scores):
    with np.load(file,allow_pickle=False) as pack:
        a=pack['records'].astype(np.int64)
        p=pack['paths'].astype(np.int16)
        q=pack['pick'].astype(np.int16)
    assert a.shape==(64,64,4,6) and p.shape==(64,64,2,cap) and q.shape==(64,64)
    assert (a>=0).all() and (a[...,0]>0).all() and (a[:,:,:2,0]==1).all()
    assert np.all(a[...,2]<=cap*a[...,0]) and np.all(a[...,2]>=a[...,0])
    for k in (1,4,5):assert np.all(a[...,k]<=a[...,0])
    n=a[:,:,:2,2]
    active=np.arange(cap)<n[...,None]
    assert np.all((0<=p[active])&(p[active]<64)) and np.all(p[~active]==-1)
    assert np.all(p[...,0]==np.arange(64)[None,:,None])
    end=np.take_along_axis(p,(n-1)[...,None],axis=-1)[...,0]
    assert np.all((end==np.arange(64)[:,None,None])==a[:,:,:2,1])
    assert np.array_equal((TRAVEL[p[...,:-1],p[...,1:]]*active[...,1:]).sum(-1),a[:,:,:2,3])
    assert np.all(p[:,:,1][active[:,:,0]]==p[:,:,0][active[:,:,0]])
    if cap==25:
        with np.load(R.EQ/'results/receipts'/(v+'.npz'),allow_pickle=False) as ref:
            assert np.array_equal(p[:,:,0],ref['paths'][0])
            assert np.array_equal(a[:,:,0,1:5],ref['records'][0,:,:,:4])
    stop=end[...,0]
    seen=np.zeros((64,64,65),dtype=bool)
    np.put_along_axis(seen,p[:,:,0],True,axis=-1)
    unseen=~seen[:,:,:64]
    diag=DIAG[stop]&unseen
    elig=(a[:,:,0,4]==0)&(n[...,0]+2<=cap)&diag.any(-1)
    assert np.array_equal(elig,q>=0)
    assert np.all(a[~elig]==a[~elig][:,:1])
    assert np.all(p[:,:,0][~elig]==p[:,:,1][~elig])
    h=len(scores)//2
    idx=C[None,:,:]-C[:,None,:]+h
    vals=scores[tuple(idx.transpose(2,0,1))]
    ref=vals[np.arange(64)[:,None],stop]
    assert np.all((vals[:,None,:]<=ref[...,None])|unseen)
    better=vals[:,None,:]>ref[...,None]
    for j,pool in [(2,diag),(3,unseen)]:
        assert np.all(a[:,:,j,0][elig]==pool.sum(-1)[elig])
        assert np.all(a[:,:,j,5][elig]==(better&pool).sum(-1)[elig])
        assert np.all(a[:,:,j,2][elig]>=(n[...,0][elig]+1)*a[:,:,j,0][elig])
    t,s=np.where(elig)
    chosen=q[t,s]
    assert diag[t,s,chosen].all()
    assert np.all(p[t,s,1,n[t,s,0]]==chosen)
    assert np.all(a[t,s,1,5]==better[t,s,chosen])
    # Compute the ranking separately using signed component neighbors.
    candidates=np.stack(np.where(diag&elig[...,None]),axis=1)
    if len(candidates):
        i,j,k=candidates.T
        b=stop[i,j]
        step=(C[k]-C[b])*np.array([16,4,1])
        axial=b[:,None]+step
        assert np.all(~unseen[i[:,None],j[:,None],axial])
        loss=ref[i,j,None]-vals[i[:,None],axial]
        rank=(loss[:,0]+loss[:,1]+loss[:,2])/np.count_nonzero(step,axis=1)
        order=np.lexsort((k,rank,j,i))
        keys=i[order]*64+j[order]
        use=order[np.r_[True,keys[1:]!=keys[:-1]]]
        assert np.array_equal(k[use],chosen)
    keep=a[:,:,0,1]==1
    assert np.all(a[keep][:,:,1]==a[keep][:,:,0])
    assert np.all(a[:,:,1,2][elig&keep]==n[...,0][elig&keep]+2)
    assert (a[:,:,1,2][elig]>n[...,0][elig]).all()
    rates=a[...,1:]/a[...,0,None]
    rates[...,[0,3,4]]*=100
    out={name:dict(zip(FIELDS,map(float,rates[:,:,j].mean(axis=(0,1))))) for j,name in enumerate(NAMES)}
    flags={'eligible':elig,'improvable':elig&(a[:,:,2,5]>0),'correct':keep}
    out['counts']={name:int(mask.sum()) for name,mask in flags.items()}
    out['counts'].update(base_hits=int(keep.sum()),ranked_hits=int(a[:,:,1,1].sum()),
                         lost=int((keep&(a[:,:,1,1]==0)).sum()),branches=int(a[:,:,3,0][elig].sum()))
    out['conditional_sums']={name:dict(first_adv_pp=float((rates[:,:,1,4]-rates[:,:,2,4])[mask].sum()),
         extra_requests=float((rates[:,:,1,1]-rates[:,:,0,1])[mask].sum())) for name,mask in flags.items()}
    return out


def average(rows):
    return {k:average([r[k] for r in rows]) for k in rows[0]} if isinstance(rows[0],dict) else statistics.mean(rows)


def contrast(dates,name):
    values={d:x['ranked']['exact_pct']-x[name]['exact_pct'] for d,x in dates.items()}
    v=list(values.values())
    mean=statistics.mean(v)
    half=2.4469118511449692*statistics.stdev(v)/len(v)**.5
    return dict(mean_pp=mean,interval95=[mean-half,mean+half],dates_pp=values,positive=sum(x>0 for x in v),
                omit_pp={d:statistics.mean(y for day,y in values.items() if d!=day) for d in dates})


def aggregate(vols,meta):
    dates={d:average([v for key,v in vols.items() if meta[key]==d]) for d in sorted(set(meta.values()))}
    totals=average(list(dates.values()))
    def conditional(obj):
        return {key:{k:(v/obj['counts'][key] if obj['counts'][key] else None) for k,v in pairs.items()}
                for key,pairs in obj['conditional_sums'].items()}
    comps={name:contrast(dates,name) for name in ('classical','random_diagonal','random_unseen')}
    cond=conditional(totals)
    a=comps['classical']
    gates=dict(five_points=bool(a['mean_pp']>=5),six_dates=bool(a['positive']>=6),
             omissions=bool(min(a['omit_pp'].values())>0),
             over_random=bool(comps['random_diagonal']['mean_pp']>=2.5),
             mechanism=bool(cond['improvable']['first_adv_pp'] is not None and cond['improvable']['first_adv_pp']>=10))
    return dict(arms={k:totals[k] for k in NAMES},contrasts=comps,conditional=cond,
                counts={k:sum(r['counts'][k] for r in vols.values()) for k in totals['counts']},
                by_date={d:dict(arms={k:r[k] for k in NAMES},conditional=conditional(r)) for d,r in dates.items()},
                gates=gates)


def compare(expected,got):
    if isinstance(expected,dict):
        assert expected.keys()==got.keys()
        for k in expected:compare(expected[k],got[k])
    elif isinstance(expected,list):
        assert len(expected)==len(got)
        for a,b in zip(expected,got):compare(a,b)
    elif isinstance(expected,float):assert abs(expected-got)<1e-9,(expected,got)
    else:assert expected==got,(expected,got)


def verify(out,write=False,rerun=False):
    lock=R.load(out/'lock.json')
    assert lock['sha256']==R.manifest()
    assert R.load(out/'START.json')['lock']==R.sha(out/'lock.json')
    assert R.load(out/'baseline.json')['checked']==163840 and R.load(out/'baseline.json')['mismatches']==0
    done=R.load(out/'done.json')
    expected={'lock.json','START.json','baseline.json'}|{f'{cap}/{v}.npz' for cap in R.CAPS for v in R.details()}
    assert set(done['files'])==expected
    for name,digest in done['files'].items():assert R.sha(out/name)==digest,name
    assert lock['at']<=R.load(out/'START.json')['at']<=R.load(out/'baseline.json')['at']<=done['at']
    meta=R.details()
    results={}; breakdown={}
    with np.load(R.EQ/'scores.npz',allow_pickle=False) as scores:
        for cap in R.CAPS:
            vols={v:check_volume(out/str(cap)/(v+'.npz'),v,cap,scores[v][3]) for v in meta}
            results[str(cap)]=aggregate(vols,meta)
            breakdown[str(cap)]=vols
            print('Cap',cap,results[str(cap)]['arms'],results[str(cap)]['gates'],flush=True)
    results['interaction_gate_passed']=all(results['25']['gates'].values())
    for name,data in [('volumes.json',breakdown),('decision.json',results)]:
        if write:R.save(out/name,data)
        compare(data,R.load(out/name))
    if rerun:
        with tempfile.TemporaryDirectory() as work:
            fresh=Path(work)/'repeat'
            R.seal(fresh)
            R.run(fresh)
            for name in sorted(expected):
                if not name.endswith('.npz'):continue
                with np.load(out/name) as a,np.load(fresh/name) as b:
                    assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
            print('All branches regenerated. All 80 result arrays matched.')
    print('Diagonal checks passed. Interaction gate:',results['interaction_gate_passed'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path,nargs='?',default=HERE/'results')
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--rerun',action='store_true')
    args=ap.parse_args()
    verify(args.out.resolve(),args.write,args.rerun)

