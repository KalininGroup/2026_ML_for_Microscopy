from locations import Field,sites,starts,PAPER,old,one,policy,loadmodel,frame,run,noise_floor,local,sha,STUBS
from pathlib import Path
import numpy as np,sys,json,hashlib,gzip,csv,math,itertools
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).parent
ORIGINAL=PAPER.copy()
PAPER[:]=[(round(43*math.cos(.23+k*math.pi/4),3),round(43*math.sin(.23+k*math.pi/4),3))for k in range(8)]
assert min(math.dist(a,b)for a,b in itertools.combinations(PAPER+ORIGINAL+old.offsets()+[(0,0)],2))>8
def checks():
    for k,h in json.loads((R/'simlock.json').read_text())['hashes'].items():assert sha(k)==h,k
def extract(img,gain):
    f=one(img)
    scores=local(img)
    parts=np.log(np.maximum(1e-8,[scores[k][0]for k in ['00','02','20','22']]))
    return dict(ft=f.tolist(),tiles=parts.tolist(),floor=float(noise_floor(img)),sat=float(np.mean((img==255)|(img==0))),gain=gain)
def method(start,get,net,matrix,name,q):
    reserve=name in ('repeat','random','discard','short')
    i=0;distance=0;seen=False;last=None;gain=1;paid=0;actions=[];pool={}
    def measure(pos,n):
        nonlocal i,distance,seen,last,gain,paid
        i+=1
        g=gain if name=='clip' else 1
        a=get(pos,i,g);actions.append((pos,i,g))
        f=np.array(a['ft']);t=np.array(a['tiles'])
        seen|=not any(pos)
        if name=='noise':f[17]=np.log(max(1.e-6,np.exp(f[17])-a['floor']))
        if name=='tiles':f[17]=float(np.median(t))
        if name=='pooled':
            pool.setdefault(pos,[]).append(f)
            f=np.mean(pool[pos],axis=0)
        if name=='clip':
            if g==2:f[:18]+=2*np.log(2)
            if a['sat']>.01:gain=2
        if name in ('repeat','random','discard') and not paid and n>=1:
            close=abs(f[17]-last[0])<np.std(t-last[1],ddof=1)
            if (n+1==q if name=='random' else (close or n+1==4)):
                i+=1;paid=n+1
                b=get(pos,i,1);actions.append((pos,i,1))
                if name!='discard':f=(f+np.array(b['ft']))*.5
        last=f[17],t
        return f
    get(start,0,0)
    r=run(start,measure,net,matrix,'plain',policy,cap=22 if reserve else 23)
    assert i==r['requests']+int(paid>0) and i<=23
    if name in ('repeat','random','discard'):assert paid>0
    get(tuple(r['end']),i+1,0)
    return dict(arm=name,start=start,end=r['end'],exact=r['exact'],visited=int(seen),images=i+2,travel=r['travel'],repeat=paid,actions=actions)
arms=['full','repeat','random','discard','short','noise','clip','tiles','pooled']
def block(ij):
    idx,site=ij
    t=Field(idx,site);net,matrix=loadmodel()
    stem=R/'sim'/f'{t.name}_{site}'
    with gzip.open(stem.with_suffix('.gz'),'xt',encoding='utf8')as f:
        for j,s in enumerate(starts(site+100)):
            bank={}
            def get(pos,i,g):
                k=(*pos,i,g)
                if k not in bank:
                    twin=t.t;twin.st.mag=500000 if g else 250000
                    twin.st.contrast=50-t.interval*g
                    z,x,y=pos
                    seed=64100000+idx*100000+site*10000+j*100+i
                    assert 0<t.wd+z*3e-6<.05 and max(abs(t.sx+6*x),abs(t.sy+6*y))<=100
                    a,meta=frame(twin,t.wd+3e-6*z,t.sx+6*x,t.sy+6*y,seed)
                    assert meta['stub']==t.name
                    bank[k]=dict(key=k,seed=seed,hash=hashlib.sha256(a.tobytes()).hexdigest(),**extract(a,g))
                return bank[k]
            timing=int(np.random.default_rng([4189,idx,site,j]).integers(2,5))
            results=[method(s,get,net,matrix,name,timing)for name in arms]
            f.write(json.dumps(dict(j=j,meta=t.meta,timing=timing,frames=list(bank.values()),runs=results))+'\n')
    return stem.name
if __name__=='__main__':
    checks()
    (R/'sim').mkdir()
    with ProcessPoolExecutor(6)as pool:
        for r in pool.map(block,sites()):print(r,flush=True)

