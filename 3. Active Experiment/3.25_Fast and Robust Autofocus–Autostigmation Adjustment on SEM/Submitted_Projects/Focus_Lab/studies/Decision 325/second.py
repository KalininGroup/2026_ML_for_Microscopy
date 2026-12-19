from alternatives import *
from concurrent.futures import ProcessPoolExecutor
RULES=['baseline', 'lazy', 'local', 'randlocal']
def job(v,split='date',rules=RULES,out='second'):
    a=read(v);mid=len(a)//2
    mat=np.array(MATS[split][v]); rows=[]
    def frame(p,t):return a[tuple(q+mid for q in p)]
    with gzip.open(D/out/(v+'.csv.gz'),'xt',newline='')as f:
        writer=csv.writer(f);writer.writerow(['volume','split','seed','rule','z','x','y','outcome','requests','synthetic','error','path'])
        with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as reader:
            records={(int(r['seed']),tuple(int(r[c])for c in 'zxy')):[r['outcome'],int(r['requests']),int(r['synthetic']),int(r['error']),r['path']]for r in csv.DictReader(reader)if r['rule']=='agreement' and int(r['cap'])==25 and r['split']==split}
        for seed in ((325,)if split=='dual'else(325,326,327)):
            net=load(v,split,'full',seed)
            draws=np.random.default_rng(12801+seed)
            for s in cases(v):
                draw=int(draws.integers(2**30))
                def arm(*args):
                    args[-1]['draw']=draw
                    route(*args)
                old=records[seed,s];oldhit=int(old[0]=='success')
                for rule in rules:
                    r=compare(s,mid-2,frame,net,25,rule,mat,arm)
                    if rule=='baseline':assert r==old,(v,seed,s,r,old)
                    writer.writerow([v,split,seed,rule,*s,*r])
                    ok=r[0]=='success'
                    rows.append([seed,rule,int(ok),int(ok and not r[2]),int(ok and r[1]<=20),int(r[0]=='left_area'),r[1],int(ok and not oldhit),int(oldhit and not ok),r[3],sum(sum(abs(k)for k in q) for q in decode(r[4]))])
    header=['seed','rule','exact','strict','by20','exit','cost','gain','loss','error','travel']
    import csv as c
    stats=[]
    for seed,rule in sorted(set((r[0],r[1]) for r in rows)):
        block=np.array([row[2:] for row in rows if row[:2]==[seed,rule]])
        stats.append([v,DATES[v],split,len(block),seed,rule,*block.mean(0)])
    with (D/out/(v+'.csv')).open('x',newline='')as f:
        w=c.writer(f);w.writerow(['v','date','split','n',*header]);w.writerows(stats)
    return v,len(rows)
def run(out='second',split='date',rules=RULES):
    (D/out).mkdir()
    with ProcessPoolExecutor(5) as pool:
        futures=[pool.submit(job,v,split,rules,out)for v in VOLS]
        for x in futures:print(x.result(),flush=True)
    import pandas as pd
    df=pd.concat([pd.read_csv(f)for f in (D/out).glob('vol_*.csv')])
    df.to_csv(D/(out+'.csv'),index=False)
    print(df.groupby('rule')[['exact','strict','by20','cost','exit','gain','loss','travel']].mean().round(5).to_string())
if __name__=='__main__':run()

