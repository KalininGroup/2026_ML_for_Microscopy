"""Test analysis, written before the results existed. python analyse.py DIR   (DIR holds test_gpu*.json)"""
import sys, glob, json, collections
from fam import *; from edge import offset
D=sys.argv[1]; R=[r for f in sorted(glob.glob(f"{D}/test_gpu*.json")) for r in json.load(open(f))]; rng=np.random.default_rng(0); NB=10000; NP=20000; OUT={}
def gate(h):
    P=[]
    for a,b in (others(h),others(h)[::-1]):
        for roi in ROIS:
            if sp(roi)!=b: continue
            for v in ("bse_low","bse_high"): q=[r for r in RES if r["train"]==[a] and r["roi"]==roi and r["view"]==v]; P.append((dis(q),err([a],roi,v)))
    x,y=np.array(P).T; return nnls(np.c_[np.ones_like(x),x],y)[0]
def dis(q): h=np.array([r["hard"] for r in q])*100; s=np.array([r["hard_scales"] for r in q])*100; return float(np.sqrt(h.var(ddof=1)+s.var(axis=1,ddof=1).mean()))
GATE={h:gate(h) for h in SPEC}; CUT={r:cut(r) for r in ROIS}; print("gates",{h:g.round(2).tolist() for h,g in GATE.items()},"cuts",{r:round(c,2) for r,c in CUT.items()})
for r in R:
    h=r["specimen"]; r["f"]=100*np.mean([q["hard"] for q in r["nets"]]); r["t"]=100*r["true"]; r["err"]=abs(r["f"]-r["t"]); r["S0"]=dis(r["nets"]); r["risk0"]=float(GATE[h]@[1,r["S0"]]); r["iou"]=np.mean([q["iou"] for q in r["nets"]])
    v=("bse" if r["det"] in("BSE","ABS") else "se")+"_"+r["dwell_cat"]; r["S7"]=S7(str(r["id"]),others(h),v); r["risk7"]=float(FIT[h]@[1,r["S7"]]); r["cut"]=CUT[r["roi"]]
kn=[(abs(100*np.mean([q["hard"] for q in r["nets"]])-100*np.mean([q["hard"] for q in RES if q["train"]==others(r["specimen"]) and q["roi"]==r["roi"] and q["view"]==r["known"]]))) for r in R if r["known"]]; print("images",len(R),"known",len(kn),"max known difference pp",max(kn)); assert len(kn)==48 and max(kn)<.2
with open(f"{D}/per_image.csv","w",newline="") as f:
    k="id roi specimen kind etch sem det kv dwell_cat dwell known t f err S0 risk0 S7 risk7 cut iou otsu_dark empty".split(); w=csv.writer(f); w.writerow(k); w.writerows([[round(r[c],4) if isinstance(r[c],float) and c!="dwell" else r[c] for c in k] for r in R])
def units(det,new=True):
    g=collections.defaultdict(dict)
    for r in R:
        if r["det"]==det: g[r["roi"],r["sem"],r["kv"]][r["dwell_cat"]]=r
    return [(k,v) for k,v in sorted(g.items()) if len(v)==2 and (bool(v["low"]["known"])!=new)]
def auc(x,y): x,y=np.asarray(x,float),np.asarray(y,bool); a,b=x[y],x[~y]; return float((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()) if y.any() and (~y).any() else np.nan
class Set:
    def __init__(s,U):
        s.U=U; s.n=len(U); L=[v["low"] for _,v in U]; H_=[v["high"] for _,v in U]; s.e=np.array([[a["err"],b["err"]] for a,b in zip(L,H_)]); s.r0=np.array([[a["risk0"],b["risk0"]] for a,b in zip(L,H_)]); s.r7=np.array([[a["risk7"],b["risk7"]] for a,b in zip(L,H_)]); s.s7=np.array([[a["S7"],b["S7"]] for a,b in zip(L,H_)])
        s.roi=np.array([k[0] for k,_ in U]); s.sp=np.array([sp(x) for x in s.roi]); s.cut=np.array([CUT[x] for x in s.roi]); s.c=np.array([[a["dwell"],b["dwell"]] for a,b in zip(L,H_)])*1e6*1024**2/1e6; s.con=[k[1:] for k,_ in U]
    def rule(s,kind):
        k=s.r0.copy()
        if kind=="F": k=np.maximum(k,s.r7)
        if kind=="C": k=np.where(s.s7>s.cut[:,None],99,k)
        if kind=="low": return np.zeros(s.n,bool),np.ones(s.n,bool)
        if kind=="high": return np.ones(s.n,bool),np.ones(s.n,bool)
        u=k[:,0]>5; return u,np.where(u,k[:,1],k[:,0])<=5
def exp_rand(e,u,a,g=None):                       # exact expectation of accepted error when the same numbers are chosen at random (inside groups g)
    tot=n=0
    for q in ([np.ones(len(u),bool)] if g is None else [g==x for x in np.unique(g)]): nl=(a&~u&q).sum(); nh=(a&u&q).sum(); tot+=nl*e[q,0].mean()+nh*e[q,1].mean(); n+=nl+nh
    return tot/n if n else np.nan
def stat(s,u,a,i=None):
    i=np.arange(s.n) if i is None else i; e,u,a,g=s.e[i],u[i],a[i],s.sp[i]; fe=np.where(u,e[:,1],e[:,0]); m=fe[a].mean() if a.any() else np.nan
    return dict(mae=m,mae_state=np.nanmean([fe[a&(g==x)].mean() if (a&(g==x)).any() else np.nan for x in SPEC]) if a.any() else np.nan,mae_all=fe.mean(),cov=a.mean(),wrong=(fe[a]>5).sum(),wshare=(fe[a]>5).mean() if a.any() else np.nan,bad_all=(fe>5).mean(),cost=(s.c[i,0]+u*s.c[i,1]).mean(),slow=u.mean(),drand=m-exp_rand(e,u,a),drand_state=m-exp_rand(e,u,a,g))
def boot(roi,fn):
    ix={x:np.flatnonzero(roi==x) for x in np.unique(roi)}; k=list(ix); out=[fn(np.concatenate([ix[k[j]] for j in rng.integers(len(k),size=len(k))])) for _ in range(NB)]; return out
ci=lambda v:[round(float(x),3) for x in np.nanpercentile(v,[2.5,97.5])]
def randp(s,u,a,within):                          # share of random choices at least as good, and their wrong accepts
    m=np.where(u,s.e[:,1],s.e[:,0])[a].mean(); G=[np.arange(s.n)] if not within else [np.flatnonzero(s.sp==x) for x in SPEC]; b=[];w=[];tot=[]
    for _ in range(NP):
        ee=[]
        for i in G: p=rng.permutation(i); nl=int((a&~u)[i].sum()); nh=int((a&u)[i].sum()); ee.append(s.e[p[:nl],0]); ee.append(s.e[p[nl:nl+nh],1])
        ee=np.concatenate(ee); b.append(ee.mean()); w.append((ee>5).sum())
    return dict(share_as_good=float(np.mean(np.array(b)<=m+1e-9)),rand_mae=float(np.mean(b)),rand_wrong=float(np.mean(w)),share_wrong_as_few=float(np.mean(np.array(w)<=(np.where(u,s.e[:,1],s.e[:,0])[a]>5).sum())))
def exchange(s,cols,fn):                          # move whole patterns between regions, conditions kept; a missing condition takes a random one of the donor region
    k=list(np.unique(s.roi)); pos={(r,c):i for i,(r,c) in enumerate(zip(s.roi,s.con))}; own={r:np.flatnonzero(s.roi==r) for r in k}; obs=fn(*cols); n=0
    for _ in range(NP): p=dict(zip(k,rng.permutation(k))); j=np.array([pos.get((p[r],c),-1) for r,c in zip(s.roi,s.con)]); j=np.array([x if x>=0 else rng.choice(own[p[r]]) for x,r in zip(j,s.roi)]); n+=fn(*[c[j] for c in cols])<=obs+1e-12
    return (n+1)/(NP+1)
fm=lambda d:{k:(round(float(v),3)) for k,v in d.items()}
def policies(s,name,full=True):
    print(f"\n=== {name}: {s.n} units, {len(set(s.roi))} regions"); res={}
    for k in ("rule","low","high","F","C"):
        u,a=s.rule(k); st=stat(s,u,a); r=dict(point=fm(st),n_acc=int(a.sum()),n_slow=int(u.sum()),wrong_regions=sorted(set(s.roi[a&(np.where(u,s.e[:,1],s.e[:,0])>5)])))
        if full:
            B=boot(s.roi,lambda i:stat(s,u,a,i)); r["ci"]={q:ci([b[q] for b in B]) for q in ("mae","mae_all","cov","wshare","cost","drand","drand_state")}
            if k in("rule","F","C") and a.any(): r["random_all"]=fm(randp(s,u,a,0)); r["random_state"]=fm(randp(s,u,a,1)); r["exchange_p"]=exchange(s,[u,a],lambda u,a:np.where(u,s.e[:,1],s.e[:,0])[a].mean()); r["loo_drand"]={x:round(float(stat(s,u,a,np.flatnonzero(s.roi!=x))["drand"]),2) for x in np.unique(s.roi)}
        res[k]=r; print(k,json.dumps(r))
    return res
P=Set(units("BSE")); OUT["known"]=policies(Set(units("BSE",False)),"known 12 regions (check)",False); OUT["primary"]=policies(P,"PRIMARY unused BSE pairs")
def warn(s,v,t,name):
    b=s.e[:,v]>t; r=dict(bad=int(b.sum()),n=s.n,bad_regions=len(set(s.roi[b])))
    for n,x in (("S7",s.s7[:,v]),("S0risk",s.r0[:,v])): r[n]=round(auc(x,b),3)
    B=boot(s.roi,lambda i:(auc(s.s7[i,v],b[i]),auc(s.r0[i,v],b[i]))); B=np.array(B); r["S7_ci"]=ci(B[:,0]); r["S0_ci"]=ci(B[:,1]); r["diff_ci"]=ci(B[:,0]-B[:,1])
    r["exch_p_S7"]=exchange(s,[s.s7[:,v]],lambda x:-auc(x,b)); r["exch_p_S0"]=exchange(s,[s.r0[:,v]],lambda x:-auc(x,b))
    r["within_region"]={n:{x:round(auc(q[s.roi==x],b[s.roi==x]),2) for x in np.unique(s.roi) if 0<b[s.roi==x].sum()<(s.roi==x).sum()} for n,q in (("S7",s.s7[:,v]),("S0",s.r0[:,v]))}
    r["within_state"]={n:{x:round(auc(q[s.sp==x],b[s.sp==x]),2) for x in SPEC} for n,q in (("S7",s.s7[:,v]),("S0",s.r0[:,v]))}; r["loo_S7"]={x:round(auc(s.s7[s.roi!=x,v],b[s.roi!=x]),2) for x in np.unique(s.roi)}; z=~np.isin(s.roi,[x for x in ROIS if OLD[x,"bse_low"][1]>3]); r["without_3_old_bad"]=dict(S7=auc(s.s7[z,v],b[z]),S0=auc(s.r0[z,v],b[z]),bad=int(b[z].sum()),n=int(z.sum())); BB=np.array(boot(s.roi[z],lambda i:(auc(s.s7[z][i,v],b[z][i]),))); r["without_3_old_bad"]["S7_ci"]=ci(BB); print(name,json.dumps(r)); return r
print(); OUT["warn"]={f"{n}>{t}":warn(P,v,t,f"WARN {n} > {t} pp") for v,n in ((0,"quick"),(1,"slow")) for t in (3,5)}
print("\nTables, primary units: n, quick err, slow err, rule acc, wrong, S7 quick")
u,a=P.rule("rule"); fe=np.where(u,P.e[:,1],P.e[:,0]); T={}
for n,key in (("microscope",lambda i:P.con[i][0]),("kV",lambda i:P.con[i][1]),("state",lambda i:P.sp[i]),("scale",lambda i:"Detail" if "Detail" in P.roi[i] else "Overview"),("etch",lambda i:P.roi[i].split("_")[-1]),("region",lambda i:P.roi[i])):
    g=np.array([str(key(i)) for i in range(P.n)])
    for x in np.unique(g): q=g==x; T[n,x]=(int(q.sum()),P.e[q,0].mean(),P.e[q,1].mean(),int((a&q).sum()),int((a&q&(fe>5)).sum()),P.s7[q,0].mean(),(P.s7[q,0]>P.cut[q]).mean()); print(n.ljust(11),x.ljust(28),T[n,x][0],*np.round(T[n,x][1:3],2),T[n,x][3],T[n,x][4],*np.round(T[n,x][5:],2))
for d in ("SE","InLens"): OUT[d]=policies(Set(units(d)),f"exploratory {d}",False)
# Q3
print("\nQ3 mask width, high-dwell BSE: region, n, offset px, excess pp, | reference, networks, Otsu"); Q={}
for r in ROIS:
    z=[x for x in R if x["roi"]==r and x["det"]=="BSE" and x["dwell_cat"]=="high"]; o=np.array([offset(x["prof"],x["cnt"],x["kind"]) for x in z]); Q[r]=dict(n=len(z),valid=int(np.isfinite(o[:,0]).sum()),px=float(np.nanmedian(o[:,0])),pp=float(np.nanmedian(o[:,1])),pp_min=float(np.nanmin(o[:,1])),pp_max=float(np.nanmax(o[:,1])),ref=z[0]["t"],net=float(np.median([x["f"] for x in z])),otsu=100*float(np.median([x["otsu_dark"] for x in z])),share_positive=float(np.nanmean(o[:,1]>0)),by_kv={k:round(float(np.nanmedian([p[1] for p,x in zip(o,z) if x["kv"]==k])),2) for k in (5,10,20)}); print(r.ljust(28),json.dumps(Q[r]))
pp=np.array([Q[r]["pp"] for r in ROIS]); b=pp[rng.integers(12,size=(NB,12))].mean(1); OUT["mask"]=dict(regions=Q,mean_pp=float(pp.mean()),ci=ci(b),positive=int((pp>0).sum())); print("mean excess pp",round(pp.mean(),2),ci(b),"positive regions",(pp>0).sum())
json.dump(OUT,open(f"{D}/summary.json","w"),indent=1,default=float)
