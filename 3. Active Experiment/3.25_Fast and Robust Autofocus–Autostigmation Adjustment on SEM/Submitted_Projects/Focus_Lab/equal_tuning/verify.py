"""Audit receipts, nested selection and paired statistics without training or raw files."""
import csv, json, statistics, hashlib, argparse, itertools, math
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
NAMES=['classical','hybrid','zero','four_scale','same_search','same_zero']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def ci(values):
    assert len(values)==7
    m=statistics.mean(values)
    delta=2.4469118511449692*statistics.stdev(values)/math.sqrt(7)
    return dict(mean=m,interval95=[m-delta,m+delta])


def verify(out,write=False):
    if not __debug__:raise SystemExit('Assertions required')
    lock=load(out/'lock.json')
    for p,h in lock['sha256'].items():assert sha(REPO/p)==h,p
    assert sha(REPO/'PREREGISTRATION_325_EQUALTUNING.md')==load(HERE/'preregistration.json')['sha256']
    done=load(out/'done.json')
    for p,h in done['files'].items():assert sha(out/p)==h,p
    ref=load(out/'reference_paths.json')
    assert ref['done_sha256']==sha(out/'done.json') and ref['total']==983040 and not ref['mismatches']
    assert ref['checker_sha256']==sha(HERE/'check_paths.py')
    assert load(out/'START.json')['lock']==sha(out/'lock.json')
    checks=load(out/'preflight.json')
    assert checks['artificial_reference_paths']==36864 and checks['audit']['blind_stop']==1/64
    meta=lock['dates']
    days=sorted(set(meta.values()))
    assert len(meta)==40 and len(days)==7
    expected=list(itertools.combinations(days,2))+[(d,) for d in days]
    assert len(done['fits'])==len(expected)
    for fit,held in zip(done['fits'],expected):
        assert tuple(fit['held'])==held
        assert sorted(fit['training'])==sorted(v for v in meta if meta[v] not in held)
    choices=load(out/'choices.json')
    assert choices['sha256']==sha(out/'candidates.csv')
    stats={}
    with (out/'candidates.csv').open(newline='') as file:
        for r in csv.DictReader(file):
            v=r['volume']
            day=r['outer']
            mode,i=int(r['mode']),int(r['index'])
            assert day in days and day!=meta[v]==r['validation']
            assert mode in range(3) and i in range(12)
            key=day,v,mode,i
            assert key not in stats
            stats[key]=tuple(int(r[c]) for c in lock['metrics'])
    assert len(stats)==40*6*3*12
    bydate={}
    arrays=[]
    for day in days:
        train_dates=[d for d in days if d!=day]
        def rank(mode,i):
            def metric(j):
                return sum(Fraction(sum(stats[day,v,mode,i][j] for v in meta if meta[v]==d),
                                    sum(t==d for t in meta.values())) for d in train_dates)
            return (-metric(0),metric(1),i)
        picks=[min(rank(mode,i) for i in grid)[-1] for mode,grid in
               [(0,range(12)),(1,range(12)),(2,range(12)),(0,range(9,12))]]
        assert picks==choices['dates'][day]
        batches=[]
        for v in sorted(k for k in meta if meta[k]==day):
            with np.load(out/'receipts'/(v+'.npz'),allow_pickle=False) as pack:
                a=pack['records']; p=pack['paths']; ids=pack['choices'].tolist()
            assert ids==picks+[picks[1],picks[1]]
            assert p.shape==(6,64,64,25) and a.shape==(6,64,64,5)
            assert np.all(p[:,:,:,0]==np.arange(64))
            n=a[:,:,:,1]
            assert ((n>=1)&(n<=25)).all()
            active=np.arange(25)<n[...,None]
            assert np.all((p[active]>=0)&(p[active]<64)) and np.all(p[~active]==-1)
            hit=np.take_along_axis(p,(n-1)[...,None],axis=-1)[...,0]==np.arange(64)[None,:,None]
            assert np.array_equal(hit,a[:,:,:,0])
            assert np.array_equal(hit & (a[:,:,:,3]==0),a[:,:,:,4])
            dist=sum(np.abs(np.diff((p//stride)%4,axis=-1)) for stride in (16,4,1))
            assert np.array_equal((dist*active[...,1:]).sum(-1),a[:,:,:,2])
            for j in (0,2,3,4,5):
                mode=2 if j in (2,5) else 0
                total=tuple(a[j].sum((0,1)))
                assert all(total==stats[d,v,mode,ids[j]] for d in train_dates)
            batches.append(a)
        block=np.stack(batches,axis=1)
        arrays.append(block)
        h=block[1,:,:,:,0].astype(bool)
        c=block[0,:,:,:,0].astype(bool)
        entry=dict(volumes=len(batches),placements=h.size,choices=picks,wins=int((h&~c).sum()),losses=int((~h&c).sum()))
        for i,k in enumerate(NAMES):
            rec=block[i]
            exact,cost,travel,guard,fixed=rec.sum((0,1,2))
            entry[k]=dict(hits=int(exact),exact_pct=100*int(exact)/h.size,requests=float(cost/h.size),
                        travel=float(travel/h.size),guards=int(guard),fixed_pct=100*int(fixed)/h.size,
                        eligible_pct=100*float(rec[:,:,16:48,0].mean()),
                        ineligible_pct=100*float(rec[:,:,[*range(16),*range(48,64)],0].mean()))
        entry['delta_pp']=100*(entry['wins']-entry['losses'])/h.size
        bydate[day]=entry
    def series(k,f='exact_pct'):return [bydate[d][k][f] for d in days]
    x=[bydate[d]['delta_pp'] for d in days]
    leave={d:statistics.mean(x[:i]+x[i+1:]) for i,d in enumerate(days)}
    # Exact rational test of the boundary including equality at +5.
    diff=[Fraction(100*(t['wins']-t['losses']),t['placements']) for t in bydate.values()]
    flags=dict(five_points=sum(diff)>=35,six_positive=sum(d>0 for d in diff)>=6,
               every_omission_positive=all(sum(diff)>d for d in diff))
    result=dict(by_date=bydate,arms={},paired={},leave_one_date_out_pp=leave,
                primary=ci(x),positive_dates=sum(y>0 for y in x),
                tests=flags,passed=all(flags.values()),exits=0,truncations=0,
                n=sum(t['placements'] for t in bydate.values()),
                wins=sum(t['wins'] for t in bydate.values()),losses=sum(t['losses'] for t in bydate.values()))
    for k in NAMES:
        e=dict(**ci(series(k)),pooled_hits=sum(t[k]['hits'] for t in bydate.values()),
               guards=sum(t[k]['guards'] for t in bydate.values()))
        for f in ('requests','travel','fixed_pct','eligible_pct','ineligible_pct'):
            e[f]=statistics.mean(series(k,f))
        result['arms'][k]=e
        if k!='hybrid':
            result['paired'][k]=ci([u-v for u,v in zip(series('hybrid'),series(k))])
    assert abs(result['paired']['classical']['mean']-result['primary']['mean'])<1e-10
    assert result['n']==163840
    file=out/'decision.json'
    if write:
        with file.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    assert load(file)==result
    print('Verified',len(stats),'candidate rows, 28 fits,',ref['total'],'selected paths including matched controls')
    for k,v in result['arms'].items():print(k,round(v['mean'],6),v['pooled_hits'],round(v['requests'],4),round(v['travel'],4))
    print(result['primary'],result['positive_dates'],result['tests'])
    for d,t in bydate.items(): print(d,t['choices'],round(t['delta_pp'],5))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path,nargs='?',default=HERE/'results')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    verify(args.out,args.write)
