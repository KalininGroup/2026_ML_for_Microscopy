from common import *
from signals import FOLDS
from concurrent.futures import ProcessPoolExecutor
folds={v:f['fold']for f in FOLDS for v in f['val']}
CAPS=(8,10,12,15,16,20,25)
dir=D/'budgets'
def encode_row(v,s,k,c,method,start,moves,outcome):
    pos=start;seen=pos==(0,0,0);h=HALF;ex=0;distance=0;at=0 if seen else 99
    for i,d in enumerate(moves,1):
        assert max(map(abs,pos))<=h+2 and max(map(abs,d))<=2 and sum(x!=0 for x in d)==1
        pos=tuple(j+b for j,b in zip(pos,d))
        if pos==(0,0,0):seen=True;at=min(at,i)
        ex+=int(h<max(map(abs,pos))<=h+2)
        distance+=sum(map(abs,d))
    forced=pos==(0,0,0)
    if max(map(abs,pos))>h+2:outcome='left_area'
    if outcome=='success':assert forced
    if outcome=='wrong_stop':assert not forced
    n=len(moves)+1
    assert n<=c
    win=outcome=='success'
    return [v,DATES[v],folds[v],s,k,c,method,*start,win,win and ex==0,n,n if win else c,forced,seen,at+1 if seen else -1,ex,outcome=='left_area',distance,encode(moves)]
cols='v date fold split seed cap rule z x y exact strict requests penalized forced seen first synthetic exit travel path'.split()
def job(v):
    global HALF
    a=read(v);m=len(a)//2;HALF=m-2
    starts=cases(v)
    def frame(p,t):return a[tuple(q+m for q in p)]
    n=0
    with gzip.open(dir/(v+'.csv.gz'),'xt',newline='')as f:
        writer=csv.writer(f);writer.writerow(cols)
        for k in (0,1,2):
            def actor(cap):
                with gzip.open(P/'results/ppo_paths'/f'{v}_{cap}_{k}.csv.gz','rt')as f:
                    return {tuple(int(r[c])for c in 'zxy'):r for r in csv.DictReader(f)}
            short,long=actor(25),actor(50)
            assert set(short)==set(long)==set(starts)
            for s in starts:
                old=short[s]
                assert long[s]['path'][:48]==old['path'],(v,k,s)
                if old['outcome']!='truncated':assert old['outcome']==long[s]['outcome']
                moves=decode(old['path'])
                for c in CAPS:
                    outcome=old['outcome']if len(moves)<c else 'truncated'
                    writer.writerow(encode_row(v,'volume',k,c,'ppo',s,moves[:c-1],outcome))
                    n+=1
        for split in ('date','volume'):
            matrix=np.array(MATS[split][v])
            with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as g:
                old={(int(r['seed']),r['rule'],tuple(int(r[c])for c in 'zxy')):r for r in csv.DictReader(g)if r['rule']in ('agreement','plain','combined','jump2') and r['split']==split and r['cap']=='25'}
            for k in (325,326,327):
                model=load(v,split,'full',k)
                for arm in ['agreement','combined','jump2']+(['plain']if k==325 else []):
                    for s in starts:
                        orig=old[k,arm,s]
                        for c in CAPS:
                            if c==25:out,steps=orig['outcome'],orig['path']
                            else:
                                r=compare(s,HALF,frame,model,c,arm,matrix)
                                out,steps=r[0],r[4]
                            writer.writerow(encode_row(v,split,k,c,arm,s,decode(steps),out));n+=1
    return v,n
def report():
    import pandas as pd
    frames=[]
    for v in VOLS:
        a=pd.read_csv(dir/(v+'.csv.gz'))
        assert len(a)==len(cases(v))*23*len(CAPS)
        a['reached_at20']=a.seen&(a['first']<=20)
        a['by20']=a.exact&(a.requests<=20)
        frames.append(a.groupby(['v','date','fold','split','cap','rule'])[['exact','strict','forced','seen','requests','penalized','exit','travel','reached_at20','by20']].mean().reset_index())
    a=pd.concat(frames)
    a.to_csv(D/'cap_volumes.csv',index=False)
    t=a.groupby(['split','cap','rule'])[list(a.columns[6:])].mean()
    t.to_csv(D/'cap_means.csv')
    print(t.loc[('volume',20)].to_string(),flush=True)
if __name__=='__main__':
    dir.mkdir()
    with ProcessPoolExecutor(5)as pool:
        for i in pool.map(job,VOLS):print(i,flush=True)
    report()

