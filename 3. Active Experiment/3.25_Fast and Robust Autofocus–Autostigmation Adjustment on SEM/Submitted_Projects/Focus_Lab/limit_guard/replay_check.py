"""Recover the archived one-wall results using only the reusable guard and fitted command cache."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from limit_guard import Bounds, run_search

W=ROOT/'diagnostics'/'Window 325'
DATA=Path(__file__).resolve().parent
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()


def build_commands(dest):
    import os
    os.environ['TRAVEL_ROOT']=str(ROOT)
    sys.path.insert(0,str(W))
    import motion as m
    d={}
    for day in m.days:
        fit=m.train([v for v in m.vols if m.date[v]!=day])
        fit.n_jobs=1
        for v in m.vols:
            if m.date[v]!=day: continue
            h=m.half(v)
            _,cmd=m.build(m.read(v),fit)
            cube=np.full((2*h+1,)*3+(3,),99,dtype=np.int8)
            for q,a in cmd.items(): cube[tuple(x+h for x in q)]=a
            d[v]=cube
    with dest.open('xb') as f:np.savez_compressed(f,**d)


def replay(scores,commands,start,lower,upper,guard,hybrid,steps,cap=25,probe_only=False):
    """External bench only. Origin-based offsets and lookup labels stay in the adapter."""
    h=scores.shape[0]//2
    limits=Bounds(tuple(a-b for a,b in zip(lower,start)),tuple(a-b for a,b in zip(upper,start)))
    def obs(p):
        if not limits.contains(p):raise IndexError('Left the window')
        ix=tuple(h+a+b for a,b in zip(start,p))
        return ix,float(scores[ix])
    def correction(lo,hi):
        a,b=lo[0],hi[0]
        if a[1:]!=b[1:] or a[0]+2!=b[0]:raise ValueError('Missing two-sided probe')
        vec=commands[a[0]+1,a[1],a[2]]
        if (abs(vec)>3).any(): raise ValueError('Command unavailable')
        return tuple(map(int,vec))
    return run_search(obs,lambda payload:payload[1],limits if guard else None,
                      correction=correction if hybrid else None,steps=steps,cap=cap,probe_only=probe_only,archived=True)


def compare():
    if not __debug__:raise SystemExit('Enable assertions')
    n=lost=restored=checks=0
    with np.load(ROOT/'equal_tuning'/'scores.npz') as sc,np.load(DATA/'commands.npz') as cmd:
        for v in sorted(sc.files):
            grid=sc[v][3]
            h=len(grid)//2
            jump=cmd[v]
            with np.load(W/'results'/(v+'-wall.npz')) as w:
                names=w['arms'].tolist()
                r=w['results']
                loc=w['locations'].astype(int).tolist()
            for j,(z,x,y,*start) in enumerate(loc):
                n+=1
                lo=tuple(-1 if k==1 else -h for k in (z,x,y))
                hi=tuple(1 if k==-1 else h for k in (z,x,y))
                results={}
                for arm in ('learn','safeH','safe','safeTuned'):
                    out=replay(grid,jump,start,lo,hi,arm!='learn',arm in ('learn','safeH'),(3,1) if arm=='safeTuned' else (1,))
                    pos=tuple(s+d for s,d in zip(start,out.position))
                    code=('fixed','guard','exit').index(out.reason)
                    acquired = out.path[:-1] if code == 2 else out.path
                    values=(*pos,out.requests,out.requests,out.travel,len(set(acquired)),code)
                    assert values==tuple(r[1,names.index(arm),j]),(v,j,arm,values)
                    if arm!='learn':assert code!=2
                    checks+=1
                    results[arm]=pos==(0,0,0) and code!=2
                original=r[0,names.index('learn'),j]
                if all(original[:3]==0) and original[-1]!=2 and not results['learn']:
                    lost+=1
                    restored+=results['safeH']
    assert (n,lost,restored)==(40110,11367,11125)
    return dict(placements=n,comparisons=checks,previous_hits_lost=lost,recovered=restored,
                guarded_exits=0,mismatches=0,commands_sha256=sha(DATA/'commands.npz'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true',help='First build only. Requires training environment.')
    p.add_argument('--write',action='store_true',help='Save initial verification receipt for a built cache.')
    args=p.parse_args()
    if args.build:build_commands(DATA/'commands.npz')
    out=compare()
    print(out)
    dest=DATA/'checked.json'
    if args.build or args.write:
        with dest.open('x') as stream:json.dump(out,stream,indent=2)
    else:assert json.loads(dest.read_bytes())==out
