from study import *
import focus_first as focus
from collections import Counter
import inspect
def compile_arm(bits):
    # Reuse the exact upstream private search prefix and switch only terminal lines, in memory.
    late,probe,ret=bits
    src=inspect.getsource(focus.tune_focus)
    for include,before,after in [(late,"    after(s,'late',info)","    pass"),(probe,"    if not info['late_keep']","    if False and not info['late_keep']"),(ret,'    if current!=target','    if False and current!=target')]:
        assert src.count(before)==1
        if not include:src=src.replace(before,after)
    ns=vars(focus).copy()
    exec(compile(src,'<frozen terminal components>','exec'),ns)
    return ns['tune_focus']
A={'m'+''.join(map(str,b)):compile_arm(b) for b in itertools.product((0,1),repeat=3)}
def residual(obs,p,matrix):
    z,x,y=p
    l=obs.get((z-1,x,y));r=obs.get((z+1,x,y))
    if l is None or r is None:return
    return (focus.anis(r)-focus.anis(l))@matrix
def calibrate(v,matrix):
    values=[]
    for w in VOLS:
        if DATES[w]==DATES[v]:continue
        a=read(w);m=len(a)//2
        flip=(focus.anis(a[m+1,m,m])-focus.anis(a[m-1,m,m]))@matrix
        values.append(float(max(abs(flip))))
    return float(np.quantile(values,.95))
def rescue(threshold,reverse,amount=1):
    def controller(first,buy,cap,rule,net,matrix,rng,info):
        obs={(0,0,0):first};p=(0,0,0);count=1
        def ask(d):
            nonlocal p,count
            p=tuple(a+b for a,b in zip(p,d));count+=1
            resp=buy(d);obs[p]=resp;return resp
        focus.tune_focus(first,ask,cap,rule,net,matrix,rng,info)
        if count+2>cap:return
        err=residual(obs,p,matrix)
        if err is None or max(abs(err))<=threshold:return
        axis=int(np.argmax(np.abs(err)));step=int(np.sign(err[axis]))*(-1 if reverse else 1)
        step*=amount
        d=(0,step,0)if axis==0 else (0,0,step)
        target=tuple(a+b for a,b in zip(p,d))
        if target in obs:return
        base=obs[p][0]
        if ask(d)[0]<=base:ask(tuple(-q for q in d))
    return controller
def test(v):
    import pandas as pd
    a=read(v);m=len(a)//2
    def frame(p,t):return a[p[0]+m,p[1]+m,p[2]+m]
    matrix=np.array(MATS['date'][v])
    threshold=calibrate(v,matrix)
    ref=pd.read_csv(L/'paths'/(v+'.csv.gz'),keep_default_na=False,dtype={'path':str})
    ref=ref[(ref['split']=='date')&(ref.cap==25)&(ref.arm=='agreement')]
    ref={(r.seed,r.z,r.x,r.y):r.path for r in ref.itertuples()}
    variants={**A,'no_jump':focus.tune_focus,'no_gate':focus.tune_focus,'rescue':rescue(threshold,False),'opposite':rescue(threshold,True)}
    variants.update(two=rescue(threshold,False,2),reverse_two=rescue(threshold,True,2))
    names=['v','date','seed','z','x','y','variant','exact','strict','exit','requests','travel','double','err','path']
    with gzip.open(D/'ablation'/f'{v}.csv.gz','xt',newline='',compresslevel=2)as f:
        out=csv.writer(f);out.writerow(names)
        for k in (325,326,327):
            net=load(v,'date','full',k)
            for s in cases(v):
                for name,ctrl in variants.items():
                    rule={'no_jump':'angle','no_gate':'jump2'}.get(name,'agreement')
                    r,n,ext,err,path=compare(s,m-2,frame,net,25,rule,matrix,ctrl)
                    base=ref[k,*s]
                    if name=='m111':assert path==base
                    if name in ('rescue','opposite'):assert path.startswith(base)
                    steps=decode(path);d=[abs(sum(q))for q in steps];ok=int(r=='success')
                    out.writerow((v,DATES[v],k,*s,name,ok,int(ok and not ext),int(r=='left_area'),n,sum(d),d.count(2),err,path))
    return v,threshold
if __name__=='__main__':
    from design import check
    check()
    (D/'ablation').mkdir()
    with ProcessPoolExecutor(5)as pool:
        out=[]
        for v,t in pool.map(test,VOLS):out.append(dict(v=v,t=t));print(v,flush=True)
        save('thresholds.csv',out)

