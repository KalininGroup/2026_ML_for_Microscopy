"""Post-selection sensitivity, no adjustment to thresholds or incumbent."""
from study import *
from ablate import residual,calibrate
from experiment import subset,STRESS
from signals import one
from paths325 import motion
from focus_first import anis
from functools import lru_cache
import cv2
cv2.setNumThreads(1)
def analyze(path,start,get,h,m,tau):
    seq=np.cumsum([start]+decode(path),axis=0)
    p=tuple(map(int,seq[-1]))
    z,x,y=p;l=(z-1,x,y);r=(z+1,x,y)
    if max(map(abs,p))>h+2 or len(seq)>23:return 0,0,0
    observed={tuple(map(int,b)):i for i,b in enumerate(seq)}
    if l not in observed or r not in observed:return 0,0,0
    e=(anis(get(r,observed[r]))-anis(get(l,observed[l])))@m
    if max(abs(e))<=tau:return 0,0,0
    k=int(np.argmax(abs(e)));d=int(np.sign(e[k]))
    target=(z,x+d,y)if k==0 else (z,x,y+d)
    if target in observed:return 0,0,0
    if max(map(abs,target))>h+2:return -int(not any(p)),1,1
    if get(target,len(seq))[0]>get(p,observed[p])[0]:
        return int(not any(target))-int(not any(p)),1,0
    return 0,2,0
def run(v):
    a=read(v);h=len(a)//2-2
    def clean(p,t):return a[tuple(q+h+2 for q in p)]
    m=np.asarray(MATS['date'][v]);tau=calibrate(v,m)
    out=[]
    def record(mode,s,seed,path,ok,query,mat,threshold):
        change,cost,ex=analyze(path,s,query,h,mat,threshold)
        out.append(dict(v=v,date=DATES[v],mode=mode,seed=seed,z=s[0],x=s[1],y=s[2],base=int(ok),delta=change,cost=cost,new_exit=ex))
    with gzip.open(L/'paths'/f'{v}.csv.gz','rt')as f:
        for q in csv.DictReader(f):
            if q['split']!='date' or q['arm']!='agreement' or q['cap']!='25':continue
            s=tuple(int(q[k])for k in 'zxy')
            record('date',s,int(q['seed']),q['path'],q['exact'],clean,m,tau)
    for group in json.loads((D/'refit/folds.json').read_text()):
        if v not in group['validation']:continue
        mat=np.array(group['matrix'])
        threshold=float(np.quantile([max(abs(flips[w]@mat))for w in group['training']],.95))
        with (D/'refit'/(group['group']+'.csv')).open()as f:
            for q in csv.DictReader(f):
                if q['v']!=v or q['arm']!='agreement':continue
                s=tuple(int(q[k])for k in 'zxy')
                record(q['split'],s,325,q['path'],q['exact'],clean,mat,threshold)
    syn=raw(v);starts=subset(v)
    with gzip.open(P/'results/focus/noise'/f'{v}.csv.gz','rt')as f:
        for q in csv.DictReader(f):
            if q['rule']!='agreement':continue
            s=tuple(int(q[k])for k in 'zxy')
            i=starts.index(s);sigma=int(q['sigma']);rep=int(q['rep'])
            def noisy(p,t):
                im=syn.frame(p)[0]
                if sigma:
                    rng=np.random.default_rng([32708,VOLS.index(v),i,rep,t])
                    if sigma==255:im=np.minimum(255,rng.poisson(im)).astype(np.uint8)
                    else:im=np.rint(np.clip(im.astype(np.float32)+sigma*rng.standard_normal(im.shape,dtype=np.float32),0,255)).astype(np.uint8)
                return one(im)
            record('noise'+str(sigma),s,rep,q['path'],q['outcome']=='success',noisy,m,tau)
    save('stress/'+v+'.csv',out)
    return v
def flip(v):
    a=read(v);m=len(a)//2
    return anis(a[m+1,m,m])-anis(a[m-1,m,m])
flips={v:flip(v) for v in VOLS}
if __name__=='__main__':
    import pandas as pd
    (D/'stress').mkdir()
    with ProcessPoolExecutor(4)as pool:
        for i in pool.map(run,VOLS):print(i,flush=True)
    t=pd.concat(pd.read_csv(p)for p in (D/'stress').glob('*.csv'))
    t['gains']=(t.delta>0).astype(int);t['losses']=(t.delta<0).astype(int)
    a=t.groupby(['mode','v'])[['base','delta','cost','new_exit']].mean().groupby('mode').mean()
    z=t.groupby('mode').agg(rows=('base','size'),gains=('gains','sum'),losses=('losses','sum'))
    s=a.join(z)
    print(s.round(6));s.to_csv(D/'stress_summary.csv')
    t[t.cost>0].groupby(['mode','v','date'])[['gains','losses','cost']].sum().to_csv(D/'stress_changed.csv')

