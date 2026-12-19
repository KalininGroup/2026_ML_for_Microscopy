from train_stop import *
from online_stop import *
from replay import Exit,encode,decode
from experiment import subset,STRESS
import sys,gzip
PLAN=[(s,k,c)for s in ('date','volume')for k in (325,326,327)for c in (25,50)if s=='volume'or c==25 or k==325]+[('dual',325,25)]
RULES=['combined','late','simple','four','six','medium','trust','unanimous','cache','fixed']
KEY=['split','seed','cap','sigma','rep','rule']
HEADER=KEY+['z','x','y','outcome','requests','synthetic','error','path','stopped','score']
def outcome(start,h,path,poses,ext,n,exited,trigger=False,s=-1):
    p=poses[n-1]
    result='left_area'if exited else 'success'if p==Z else 'wrong_stop'
    return [result,n,ext[n-1],sum(map(abs,p)),encode(path[:n-1]),int(trigger),s]
def trace(start,h,frame,net,cap,rule='combined',model=None):
    path=[];poses=[start];ext=[0];info=Counter()
    def move(d):
        assert len(path)<cap-1 and sum(i!=0 for i in d)==1 and max(map(abs,d))<=2
        path.append(d);p=add(poses[-1],d);poses.append(p)
        edge=max(map(abs,p));ext.append(ext[-1]+int(h<edge<=h+2))
        if edge>h+2:raise Exit()
        return frame(p,len(path))
    try:
        run(frame(start,0),move,net,cap,rule,model,info)
        exit_=False
    except Exit:exit_=True
    return outcome(start,h,path,poses,ext,len(poses),exit_,info['certified'],info.get('score',-1)),path,poses,ext
def opportunities(start,h,frame,base):
    row,path,poses,ext=base
    obs={};hi=-np.inf
    for i,p in enumerate(poses):
        if max(map(abs,p))>h+2:break
        a=frame(p,i);obs[p]=a;hi=max(hi,a[0])
        if i<3:continue
        side=eligible(obs,p,hi)
        if side is None:continue
        x,n,b,w=describe(a,side)
        yield i+1,x,n,b,w
def evaluate(writer,v,s,k,c,sigma,rep,start,h,frame,net,model):
    key=[s,k,c,sigma,rep]
    base=trace(start,h,frame,net,c)
    original,path,poses,ext=base
    candidates=list(opportunities(start,h,frame,base))
    scores=score(model,np.stack([a[1] for a in candidates]))if candidates else []
    for arm in RULES:
        if arm=='combined':row=original
        elif arm=='fixed':row=trace(start,h,frame,net,c-1)[0]
        elif arm in ('late','cache'):
            row=trace(start,h,frame,net,c,arm)[0]
        else:
            row=original
            for (at,x,n,b,w),val in zip(candidates,scores):
                if stop(arm,val,n,b,w,x):
                    row=outcome(start,h,path,poses,ext,at,False,True,float(val));break
        writer.writerow([*key,arm,*start,*row])
def simulate(mode,v,writer):
    a=read(v);h=len(a)//2-2
    if mode=='clean':
        m=h+2
        def frame(p,t):return a[p[0]+m,p[1]+m,p[2]+m]
        starts=cases(v)
        for s,k,c in PLAN:
            if s=='dual'and v not in mag:continue
            net=load(v,s,'full',k);model=trust_model(v,s)
            for start in starts:evaluate(writer,v,s,k,c,0,0,start,h,frame,net,model)
        return
    from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
    from signals import one
    gi=GridImages(DATA,v,cache_size=150)
    syn=GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
    net=load(v,'date','full',325);model=trust_model(v,'date')
    for i,start in enumerate(subset(v)):
        for sigma,rep in STRESS:
            cache={}
            def frame(p,t):
                if (p,t)not in cache:
                    im=syn.frame(p)[0]
                    if sigma:
                        rng=np.random.default_rng([32708,VOLS.index(v),i,rep,t])
                        if sigma==255:im=np.minimum(255,rng.poisson(im)).astype(np.uint8)
                        else:
                            eps=rng.standard_normal(im.shape,dtype=np.float32)
                            im=np.rint(np.clip(im.astype(np.float32)+sigma*eps,0,255)).astype(np.uint8)
                    cache[p,t]=one(im)
                return cache[p,t]
            evaluate(writer,v,'date',325,25,sigma,rep,start,h,frame,net,model)
def task(t):
    mode,v=t
    dest=JOB/mode/(v+'.csv.gz')
    assert not dest.exists()
    with gzip.open(dest.with_suffix('.partial'),'xt',newline='',compresslevel=2)as f:
        writer=csv.writer(f);writer.writerow(HEADER)
        simulate(mode,v,writer)
    dest.with_suffix('.partial').replace(dest)
    return mode,v
