"""Descriptive stress test on previously inspected SEM-FASTGym data. No model selection or fresh claims.
Run identical six rules with per-date frozen Hitachi fits on every original start. No rescaling of units.
Keep simulated margin use in strict accounting. Check the original's command string against saved logs.
This is outside the frozen EDMORE decision. No hardware.
"""
from evaluate import *
from signals import read,VOLS,DATES
from episodes import cases
from replay import Exit
def work(v):
    a=read(v);mid=len(a)//2
    m=np.array(json.loads((P/'code/align.json').read_text())['date'][v])
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt') as f:
        archived={(int(r['seed']),tuple(int(r[k])for k in 'zxy')):r for r in csv.DictReader(f) if r['rule']=='agreement' and r['split']=='date' and r['cap']=='25'}
    results=[]
    with gzip.open(D/'reused'/(v+'.csv.gz'),'xt',newline='')as f:
        w=csv.writer(f);w.writerow(['seed','start_z','start_x','start_y','arm','path','exit','success','used_extension','visits'])
        for seed in [325,326,327]:
            n=load(v,'date','full',seed)
            for s in cases(v):
                old=archived[seed,s]
                for arm in ARMS:
                    q=s;seq=[];extension=0;exit_=False;seen=q==(0,0,0)
                    def buy(d):
                        nonlocal q,seen,extension
                        assert sum(int(x!=0)for x in d)==1 and max(map(abs,d))<=2 and len(seq)<24
                        seq.append(d);q=tuple(i+j for i,j in zip(q,d))
                        radius=max(map(abs,q))
                        if radius>mid:raise Exit()
                        if radius>mid-2:extension+=1
                        if q==(0,0,0):seen=True
                        return a[tuple(t+mid for t in q)]
                    try:policy(a[tuple(t+mid for t in s)],buy,n,m.copy(),arm,{},25)
                    except Exit:exit_=True
                    ok=(q==(0,0,0) and not exit_)
                    if arm=='agreement':
                        assert old['path']==encode(seq) and int(old['synthetic'])==extension and (old['outcome']=='success')==ok
                    w.writerow([seed,*s,arm,encode(seq),int(exit_),int(ok),extension,int(seen)])
                    results.append((seed,arm,int(ok),int(ok and extension==0),int(exit_),len(seq)+1,sum(sum(map(abs,k))for k in seq),int(seen)))
    means=[]
    for seed in (325,326,327):
        for arm in ARMS:
            records=np.array([r[2:] for r in results if r[:2]==(seed,arm)])
            means.append([v,DATES[v],seed,arm,len(records),*records.mean(0)])
    return means
if __name__=='__main__':
    check()
    (D/'reused').mkdir(exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        rows=[r for group in pool.map(work,VOLS)for r in group]
    with (D/'reused_summary.csv').open('x',newline='')as f:
        w=csv.writer(f);w.writerow(['volume','date','seed','arm','n','exact','strict','exit','requests','travel','seen']);w.writerows(rows)
    import pandas as pd
    d=pd.read_csv(D/'reused_summary.csv')
    assert d.n.sum()==25346*3*6
    print(d.groupby('arm')[['exact','strict','exit','requests','travel','seen']].mean().round(5).to_string())

