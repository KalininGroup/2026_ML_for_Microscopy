"""Reproduce budget-specific policies. Controller cannot see evaluation variables."""
from common import VOLS,DATES,load,cases,groups,compare,read,MATS,decode,P
from pathlib import Path
import numpy as np,sys,os,json,gzip,csv,hashlib,itertools,datetime
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parent
V=R.parent/'Decision 325'
CAPS=(10,15,20,25,30,40,50)
def sha(f):
    with open(f,'rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def locked():
    for k,h in json.loads((R/'freeze.json').read_text())['hashes'].items():
        assert sha(k)==h,k
def records(v):
    a=read(v);m=len(a)//2;h=m-2
    starts=cases(v)
    def frame(p,t):return a[p[0]+m,p[1]+m,p[2]+m]
    with gzip.open(V/'budgets'/(v+'.csv.gz'),'rt')as f:
        for q in csv.DictReader(f):
            cap=int(q['cap']);k=int(q['seed']);arm=q['rule']
            if cap not in CAPS or arm not in ['ppo','plain','agreement','combined'] or (cap!=25 and k in [326,327]):continue
            yield q['split'],k,cap,arm,tuple(int(q[b])for b in 'zxy'),q['path'],int(q['exact']=='True'),int(q['exit']=='True')
    for split in ('date','volume'):
        matrix=np.array(MATS[split][v]);net=load(v,split,'full',325)
        for cap,method in itertools.product((30,40,50),('agreement','combined','plain')):
            for s in starts:
                r=compare(s,h,frame,net,cap,method,matrix)
                yield split,325,cap,method,s,r[4],int(r[0]=='success'),int(r[0]=='left_area')
    for k in range(3):
        with gzip.open(P/'results/ppo_paths'/f'{v}_50_{k}.csv.gz','rt')as f:
            for q in csv.DictReader(f):
                start=tuple(int(q[b])for b in 'zxy')
                for cap in (30,40,50):
                    path=q['path'][:2*(cap-1)]
                    status=q['outcome'] if path==q['path'] else 'truncated'
                    yield 'volume',k,cap,'ppo',start,path,int(status=='success'),int(status=='left_area')
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt') as f:
        for q in csv.DictReader(f):
            if q['split']=='dual' and q['rule'] in ('agreement','plain','combined') and q['seed']=='325' and q['cap']=='25':
                yield 'dual',325,25,q['rule'],tuple(int(q[b]) for b in 'zxy'),q['path'],int(q['outcome']=='success'),int(q['outcome']=='left_area')
def motion(s,steps,h):
    z,x,y=s;d=rev=wait=ext=0;last=[0]*3
    first=1 if (z,x,y)==(0,0,0)else 0
    for i,(u,v,w) in enumerate(steps,2):
        j=0 if u else (1 if v else 2)
        assert abs(u)+abs(v)+abs(w)==abs((u,v,w)[j]) and 0<abs(u+v+w)<=2
        k=u+v+w;rev+=int(last[j]*k<0);last[j]=k;d+=abs(k)
        assert max(abs(z),abs(x),abs(y))<=h+2
        z+=u;x+=v;y+=w
        if z==x==y==0 and not first:first=i
        ext+=int(max(abs(z),abs(x),abs(y))>h)
    return int(z==x==y==0),int(max(abs(z),abs(x),abs(y))>h+2),ext,d,rev,first,(len(steps)+1-first if first else 0)
cols='volume date split seed cap arm z x y path exact strict requests exit synthetic travel reversals first extra forced'.split()
def job(v):
    h=len(read(v))//2-2
    n=0
    with gzip.open(R/'paths'/f'{v}.csv.gz','xt',newline='',compresslevel=2)as f:
        w=csv.writer(f);w.writerow(cols)
        for split,k,cap,arm,s,path,exact,ex in records(v):
            steps=decode(path)
            forced,left,ext,d,rev,first,post=motion(s,steps,h)
            assert ex==left and (forced==exact or (arm=='ppo' and not exact))and len(steps)<cap,(v,k,cap,arm,path)
            w.writerow([v,DATES[v],split,k,cap,arm,*s,path,exact,int(exact and not ext),len(steps)+1,ex,ext,d,rev,first,post,forced]);n+=1
    return v,n
if __name__=='__main__':
    locked()
    (R/'paths').mkdir(exist_ok=False)
    with ProcessPoolExecutor(8)as pool:
        for item in pool.map(job,VOLS):print(item,flush=True)

