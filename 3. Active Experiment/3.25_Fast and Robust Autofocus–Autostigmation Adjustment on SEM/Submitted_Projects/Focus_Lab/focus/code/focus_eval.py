from learn import *
from focus_first import tune_focus,Counter
from replay import Exit,encode,decode
from experiment import subset,STRESS
import sys,random,gzip
HERE=Path(__file__).parent
OUT=WORK/'focus-first-v1'
PLAN=[(s,k,c)for s in ('date','volume')for k in (325,326,327)for c in (25,50)if s=='volume'or c==25 or k==325]+[('dual',325,25)]
RULES=['combined','angle','plain','coin','negate','jump1','jump2','signnet','agreement','short','legacy']
KEY=['split','seed','cap','sigma','rep','rule']
HEADER=KEY+['z','x','y','outcome','requests','synthetic','error','path','probe','override','late_keep']
def run(start,h,frame,net,cap,rule,matrix,coin):
    path=[];info=Counter();pos=start;ext=0
    def move(d):
        nonlocal pos,ext
        assert len(path)<cap-1 and sum(i!=0 for i in d)==1 and max(map(abs,d))<=2
        path.append(d)
        pos=tuple(i+j for i,j in zip(pos,d))
        if max(map(abs,pos))>h+2:raise Exit()
        ext+=int(max(map(abs,pos))>h)
        return frame(pos,len(path))
    try:
        tune_focus(frame(start,0),move,cap,rule,net,matrix,random.Random(coin)if rule=='coin'else None,info)
        out='success'if pos==(0,0,0)else 'wrong_stop'
    except Exit:out='left_area'
    return [out,len(path)+1,ext,sum(map(abs,pos)),encode(path),info['probe'],info['override'],info['late_keep']]
def arms(s,k,c):
    return [a for a in RULES if k==325 or a in ('combined','jump1','jump2','signnet','agreement','coin')]
def generate(mode,v,writer):
    a=read(v);h=len(a)//2-2
    mats=json.loads((W/'align.json').read_text())
    starts=cases(v)
    if mode=='clean':
        m=h+2
        def frame(p,t):return a[p[0]+m,p[1]+m,p[2]+m]
        for s,k,c in PLAN:
            if s=='dual'and v not in mag:continue
            net=load(v,s,'full',k);mat=np.array(mats[s][v])
            for i,start in enumerate(starts):
                for arm in arms(s,k,c):
                    writer.writerow([s,k,c,0,0,arm,*start,*run(start,h,frame,net,c,arm,mat,10000000*k+10000*VOLS.index(v)+i)])
        return
    from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
    from signals import one
    gi=GridImages(DATA,v,cache_size=150)
    syn=GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
    net=load(v,'date','full',325);mat=np.array(mats['date'][v])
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
            for arm in NOISY:
                writer.writerow(['date',325,25,sigma,rep,arm,*start,*run(start,h,frame,net,25,arm,mat,3250000000+10000*VOLS.index(v)+starts.index(start))])
NOISY=['combined','angle','plain','agreement']
def task(t):
    mode,v=t
    dest=OUT/mode/(v+'.csv.gz')
    assert not dest.exists()
    with gzip.open(dest.with_suffix('.partial'),'xt',newline='',compresslevel=2)as f:
        writer=csv.writer(f);writer.writerow(HEADER)
        generate(mode,v,writer)
    dest.with_suffix('.partial').replace(dest)
    return mode,v
