from study import *
from paths325 import motion
def graft(a,start,steps,cap,reserve,feature):
    # A branch executes only after the prefix has requested its last frame. No lookahead.
    prefix=steps[:cap-reserve-1];m=len(a)//2
    pos=tuple(start);best=pos
    def score(p):return a[tuple(q+m for q in p)][feature]
    for d in prefix:
        pos=tuple(x+u for x,u in zip(pos,d))
        if max(map(abs,pos))>m:return prefix
        if score(pos)>score(best):best=pos
    if sum((abs(x-u)+1)//2 for x,u in zip(pos,best))<=reserve and score(best)>score(pos):
        for k in range(3):
            while pos[k]!=best[k]:
                delta=max(-2,min(2,best[k]-pos[k]))
                step=tuple(delta*int(j==k)for j in range(3))
                prefix.append(step)
                pos=tuple(u+d for u,d in zip(pos,step))
    assert len(prefix)<cap
    return prefix
def job(v):
    a=read(v);h=len(a)//2-2
    with gzip.open(L/'paths'/f'{v}.csv.gz','rt')as f,gzip.open(D/'graft'/(v+'.csv.gz'),'xt',newline='',compresslevel=2)as dst:
        w=csv.writer(dst)
        w.writerow('v seed cap z x y reserve score exact strict requests exit altered baseline path'.split())
        for r in csv.DictReader(f):
            if r['arm']!='ppo' or r['cap']not in ('20','25'):continue
            s=tuple(int(r[c])for c in 'zxy');steps=decode(r['path']);cap=int(r['cap'])
            for reserve in (2,4,6):
                for feat in (0,17):
                    acted=len(steps)+1>=cap-reserve
                    p=graft(a,s,steps,cap,reserve,feat)if acted else steps
                    ok,ex,ext,*_=motion(s,p,h)
                    assert len(p)<cap
                    if not acted:assert ok==int(r['exact'])
                    w.writerow([v,r['seed'],cap,*s,reserve,feat,ok,int(ok and ext==0),len(p)+1,ex,int(p!=steps),r['exact'],encode(p)])
    return v
def report():
    import pandas as pd
    out=[]
    for p in (D/'graft').glob('*.csv.gz'):
        x=pd.read_csv(p)
        out.append(x.groupby(['v','cap','reserve','score'])[['exact','strict','requests','exit','altered','baseline']].mean())
    a=pd.concat(out);assert len(a)==480
    a.to_csv(D/'graft_volumes.csv')
    b=a.groupby(['cap','reserve','score']).mean()
    b.to_csv(D/'graft_summary.csv')
    print(b.round(4))
if __name__=='__main__':
    (D/'graft').mkdir()
    with ProcessPoolExecutor(4)as pool:
        for i in pool.map(job,VOLS):print(i,flush=True)
    report()

