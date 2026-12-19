"""Exhaustive hard-clamp diagnostic. Reuses only cached image descriptors of the acquired lattice.
Run in the control-study environment with TSROOT pointing to the Travel Limits checkout.
"""
import numpy as np,sys,json,os,csv,hashlib,gzip
from collections import defaultdict
from pathlib import Path
w=Path(__file__).parent
repo=Path(os.environ['TSROOT'])
base=repo/'control-study'
os.environ['TRAVEL_ROOT']=str(repo)
os.environ['SEM_DATA']=str(base)
sys.path.insert(0,str(base))
from learn import partitions,train,pair
from concurrent.futures import ProcessPoolExecutor
out=w/'sem'
arms=['gradient','hybrid','random','coarse','parabola','scale','hybrid_scale','probe_only','swapped']
def step(p,cmd,h):return tuple(min(h,max(-h,i+j))for i,j in zip(p,cmd))
def diff(a,b):return tuple(i-j for i,j in zip(a,b))
def axis(j,t):return tuple(t if j==a else 0 for a in range(3))
def run(start,h,method,s,ms,actions,jumps):
    p=start
    trace=[]
    def go(d):
        nonlocal p
        old=p
        p=step(p,d,h)
        trace.append((d,diff(p,old)))
    if method in ['hybrid','hybrid_scale','random','probe_only','swapped']:
        for c in range(2):
            orig=p
            go((-1,0,0))
            go(diff((orig[0]+1,*orig[1:]),p))
            a=actions[orig] if method in ['hybrid','hybrid_scale'] else jumps[c] if method in ('random','swapped') else (0,0,0)
            go(diff(tuple(i+j for i,j in zip(orig,a)),p))
            if not any(a) and method!='probe_only':break
    landing=p
    score=ms if method in ['hybrid_scale','scale'] else s
    for inc in ([2,1] if method=='coarse' else [1]):
        while True:
            improved=False
            for j in range(3):
                if 49-len(trace)<4:return p,trace,'budget',landing
                orig=p
                best=score[p];dest=0;z=best;sides=[]
                for a in [-inc,inc]:
                    go(diff(tuple(i+t for i,t in zip(orig,axis(j,a))),p))
                    sides.append((p[j]-orig[j],score[p]))
                    if score[p]>best:
                        best=score[p];dest=a
                if method=='parabola' and dest and sides[0][0]==-1 and sides[1][0]==1:
                    l,r=sides[0][1],sides[1][1]
                    curve=l+r-2*z
                    if curve<0:
                        v=round(.5*(l-r)/curve)
                        if v*dest>0:dest=min(3,max(-3,v))
                if dest!=inc:go(diff(tuple(i+t for i,t in zip(orig,axis(j,dest))),p))
                improved=improved or bool(dest)
            if not improved:break
    return p,trace,'fixed',landing
def grid(v,model):
    with np.load(base/'features'/(v+'.npz'),allow_pickle=False)as f:
        xyz=f['xyz'].astype(int).tolist();xx=f['x'];keys=f['keys']
        ident=hashlib.sha256(b''.join(f[k].tobytes()for k in ['xyz','keys','x'])).hexdigest()
    assert ident==json.loads((base/'Lock.json').read_bytes())['inputs']['features'][v]
    loc=[tuple(p)for p in xyz];h=max(p[0]for p in loc)
    assert len(set(loc))==(2*h+1)**3 and (0,0,0) in loc
    x=dict(zip(loc,xx))
    s={p:np.exp(q[0])+np.exp(q[1]) for p,q in x.items()}
    multi={p:float(np.logaddexp(q[0::4],q[1::4]).mean()) for p,q in x.items()}
    features=np.stack([pair(x[step(p,(-1,0,0),h)],x[step(p,(1,0,0),h)])for p in loc])
    acts=-np.rint(model.predict(features)).astype(int).clip(-3,3)
    return h,loc,s,multi,{k:tuple(t)for k,t in zip(loc,acts.tolist())}
def describe(score):
    p=(0,0,0)
    top=max(score,key=score.get)
    nz=[score[axis(i,j)] for i in [0,1,2]for j in [-1,1]]
    return [int(max(nz)<=score[p]),1+sum(x>score[p]for x in score.values()),*top]
def worker(name):
    tr,te=partitions()[name]
    model=train(tr)
    archive=defaultdict(list)
    for k in [name]+[f'fold{i}'for i in range(5)]:
        for l in (base/'controller-results'/(k+'.jsonl')).read_bytes().splitlines():
            r=json.loads(l)
            if r['condition']=='clamp' and r['volume_id']in te and r['method']==('hybrid' if k==name else 'gradient'):archive[r['volume_id']].append(r)
    result=[]
    with gzip.open(out/(name+'.csv.gz'),'xt',newline='')as f:
        wr=csv.writer(f);wr.writerow(['volume','z','x','y','policy','end_z','end_x','end_y','images','stop_reason','land_z','land_x','land_y'])
        for v in te:
            h,loc,s,ms,actions=grid(v,model)
            assert len(archive[v])==64
            for r in archive[v]:
                end,trace,_,_=run(tuple(r['start_offset']),h,r['method'],s,ms,actions,[])
                assert list(end)==r['final_offset'] and json.loads(json.dumps(trace))==r['path'],(v,r['start_offset'],r['method'])
            rng=np.random.default_rng(325910+int(v[-2:]))
            n=len(loc)
            tally={k:[0,0,0,0,0]for k in arms}
            allmoves=[]
            for src in sorted(loc):
                a1=actions[src]
                a2=actions[step(src,a1,h)]
                allmoves.append([a1,a2])
            # Cyclic random derangement of sorted starts, no self-assignment or replacement.
            shift=int(np.random.default_rng(515+int(v[-2:])).integers(1,n))
            for ix,start in enumerate(sorted(loc)):
                jumps=[tuple(row)for row in rng.integers(-2,3,(2,3)).tolist()]
                for m in arms:
                    p,t,reason,landing=run(start,h,m,s,ms,actions,allmoves[(ix+shift)%n] if m=='swapped' else jumps)
                    count=len(t)+1;assert count<=50
                    wr.writerow([v,*start,m,*p,count,reason,*landing])
                    dist=sum(map(abs,p))
                    vals=[dist==0,dist<=1,count,dist==0 and count<=25,dist]
                    for i,x in enumerate(vals):tally[m][i]+=x
            for m in arms:
                end0,_,_,_=run((0,0,0),h,m,s,ms,actions,[(1,0,0),(0,1,0)]) if m not in ('random','swapped') else (None,None,None,None)
                result.append([name,v,m,n,*tally[m],*describe(ms if 'scale' in m else s),int(not any(end0))if end0!=None else ''])
    print(name,len(te),'exact replay passed',flush=True)
    return result
if __name__=='__main__':
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=4)as pool:groups=list(pool.map(worker,sorted(k for k in partitions()if k.startswith('day'))))
    rows=sum(groups,[])
    with (out/'volumes.csv').open('w',newline='')as f:
        wr=csv.writer(f);wr.writerow(['date','volume','policy','n','success','within_one','total_images','early','distance','local_max','rank','best_z','best_x','best_y','keeps_origin']);wr.writerows(rows)
    for m in arms:
        subset=np.asarray([r[3:9]for r in rows if r[2]==m])
        assert len(subset)==40 and sum(subset[:,0])==25346
        print(m,subset[:,1].sum(),(subset[:,1:]/subset[:,0:1]).mean(0).round(5),flush=True)
