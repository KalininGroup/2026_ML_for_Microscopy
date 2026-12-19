import json,time; from lib import *
t0=time.time(); F,r=curves(); B,_=curves("Backward"); MR=np.median(np.ptp(F,axis=1)); NS=.67
adh=-F.min(1); rng=np.random.default_rng(0)
import common_topo as ct; topo=ct.topo()
# k-means (2) on range-normalised curve shape, whole curves used only to BUILD the hard test
Z=(F-F[:,:37].mean(1,keepdims=True))/np.ptp(F,axis=1)[:,None]; c=Z[[adh.argmin(),adh.argmax()]]
for _ in range(50): lab=((Z[:,None]-c)**2).sum(2).argmin(1); c=np.stack([Z[lab==k].mean(0) for k in (0,1)])
print("cluster sizes",np.bincount(lab),"median range",[np.median(np.ptp(F,axis=1)[lab==k]).round(1) for k in (0,1)],"median adhesion",[np.median(adh[lab==k]).round(1) for k in (0,1)],"argmin",[np.median(F.argmin(1)[lab==k]) for k in (0,1)])
hi=topo>np.median(topo); print("topo-high vs cluster agreement",(hi==(lab==1)).mean().round(2))
ALL=np.ones(len(F),bool); out={}; badthr={}
def sh(A,s): return A[:,np.clip(X-s,0,N-1)]
def odd(A,kind):
    A=A.copy(); g=np.ptp(A,axis=1)
    if kind=="flat": b=A[:,:37].mean(1,keepdims=True); return b+(A-b)*.1
    if kind=="spike3": 
        p=rng.integers(5,140,len(A)); 
        for j in range(3): A[np.arange(len(A)),p+j]+=g
    if kind=="double_min": A-=(.5*g)[:,None]*np.exp(-.5*((X-122)/3.)**2)
    if kind=="jump": A[:,85:]+=(.3*g)[:,None]
    return A
def run(name,m,trm=ALL,tem=ALL,Tr=F,Te=F,tf=None,kept=None,gap=0,xrows=True,extra=0):
    E={k:{q:[] for q in KEYS} for k in ("lin","u","qr")}; S={k:{} for k in ("u","qr")}; fl={k:{} for k in ("u","qr")}; R=[]; fb={"u":[],"qr":[]}
    for tr,te in folds(r,gap):
        a=tr&trm; 
        if extra: 
            cal=np.flatnonzero(tr&tem&~trm); a=a.copy(); a[rng.choice(cal,min(extra,len(cal)),replace=False)]=True
        b=te&tem; T=Te[b]; T=tf(T) if tf else T; K=kept(T) if kept else T; R.append(r[b])
        iu=uniform(m); L=errors(lin(K[:,iu],iu),T)
        for q in KEYS: E["lin"][q].append(L[q])
        src=(Tr if xrows else Te*0+Tr); mask=a if xrows else trm
        for p in ("u","qr"):
            M=G(src[mask],r[mask],m,p); Y=K[:,M.idx]; P=M.pred(Y); e=errors(P,T)
            for q in KEYS: E[p][q].append(e[q])
            for k,v in M.signals(Y).items(): S[p].setdefault(k,[]).append(v); fl[p].setdefault(k,[]).append(v>M.thr[k])
            P=P.copy(); f=fl[p]["maha"][-1]|fl[p]["loo_rel"][-1]; P[f]=lin(Y[f],M.idx); fb[p].append(errors(P,T)["rmse"])
    R=np.concatenate(R); E={k:{q:np.concatenate(v) for q,v in d.items()} for k,d in E.items()}; res={}
    if name=="normal": 
        for p in ("u","qr"): badthr[m,p]=np.percentile(E[p]["rmse"],95)
    line=f"{m:2d} {name:24s} n{len(R):5d}"
    for k in ("lin","u","qr"): 
        res[k]={q:[float(np.median(v)),float(np.percentile(v,95))] for q,v in E[k].items()}
        line+=f" | {k} "+" ".join(f"{np.median(E[k][q]):5.2f}" for q in KEYS)+f" p95 {np.percentile(E[k]['rmse'],95):5.1f}"
    print(line)
    for p in ("u","qr"):
        res[p]["ci"]={q:boot((E[p][q],E["lin"][q]),R).tolist() for q in KEYS}; bad=E[p]["rmse"]>badthr[m,p]
        res[p].update(worse=float((E[p]["rmse"]>E["lin"]["rmse"]).mean()),bad=float(bad.mean()),fallback=[float(np.median(np.concatenate(fb[p]))),float(np.percentile(np.concatenate(fb[p]),95))],
          alarm={k:dict(auc=float(auc(np.concatenate(v),bad)),flag=float(np.concatenate(fl[p][k]).mean()),hit=float(np.concatenate(fl[p][k])[bad].mean()) if bad.any() else None,
                 auc_vs_lin=float(auc(np.concatenate(v),E[p]["rmse"]>E["lin"]["rmse"]))) for k,v in S[p].items()})
        print("     ",p,"minus lin CI "+" ".join(f"{q}[{a:+.2f},{b:+.2f}]" for q,(a,b) in res[p]["ci"].items()),f"worse {res[p]['worse']:.2f} bad {bad.mean():.2f} fb {res[p]['fallback'][0]:.2f}/{res[p]['fallback'][1]:.1f} | "+" ; ".join(f"{k} auc {v['auc']:.2f} flag {v['flag']:.2f} hit {-1 if v['hit'] is None else v['hit']:.2f}" for k,v in res[p]["alarm"].items()))
    out[f"{m}|{name}"]=res
q=lambda p:np.quantile(adh,p)
for m in (15,38):
    run("normal",m); run("gap 5 rows",m,gap=5)
    for k in (0,1): run(f"cluster {k}->{1-k}",m,lab==k,lab==1-k)
    run("control all->cluster1",m,ALL,lab==1); run("control all->cluster0",m,ALL,lab==0)
    for e in (10,50,200): run(f"cluster 0->1 +{e} full",m,lab==0,lab==1,extra=e); run(f"cluster 1->0 +{e} full",m,lab==1,lab==0,extra=e)
    run("topo low->high",m,~hi,hi); run("topo high->low",m,hi,~hi)
    run("low50%->top20% adh",m,adh<q(.5),adh>q(.8)); run("control all->top20% adh",m,ALL,adh>q(.8)); run("top50%->low20% adh",m,adh>q(.5),adh<q(.2))
    run("fwd->bwd disjoint rows",m,Te=B); run("bwd->bwd",m,Tr=B,Te=B); run("bwd->fwd disjoint rows",m,Tr=B)
    run("bwd->fwd SAME PIXELS",m,Tr=B,xrows=False)
    for s in (-5,-3,-2,-1,1,2,3,5): run(f"shift {s:+d}",m,tf=lambda A,s=s:sh(A,s))
    for g in (.5,.8,1.25,2): run(f"gain x{g}",m,tf=lambda A,g=g:A*g)
    for o in (-.5,-.25,-.1,.1,.25,.5): run(f"offset {o:+} range",m,tf=lambda A,o=o:A+o*MR)
    for z in (1,2,4): run(f"extra noise x{z}",m,kept=lambda A,z=z:A+rng.normal(0,z*NS,A.shape))
    for k in ("flat","spike3","double_min","jump"): run("odd "+k,m,tf=lambda A,k=k:odd(A,k))
json.dump(out,open("stress.json","w"),indent=1); print("wall",round(time.time()-t0))
