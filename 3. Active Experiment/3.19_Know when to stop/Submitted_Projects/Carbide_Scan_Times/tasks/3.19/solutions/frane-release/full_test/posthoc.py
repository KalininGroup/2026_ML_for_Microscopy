"""Written AFTER seeing analyse.log. Explains, does not replace, the planned answers. python posthoc.py test_out"""
import io,contextlib
src=open("analyse.py").read().split("\nP=Set(units")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
P=Set(units("BSE")); u,a=P.rule("rule"); fe=np.where(u,P.e[:,1],P.e[:,0]); sgn=[(v["low"]["f"]-v["low"]["t"],v["high"]["f"]-v["high"]["t"]) for _,v in P.U]
print("wrong accepts: quick accepted",int((a&~u&(fe>5)).sum()),"of",int((a&~u).sum()),"| after slow",int((a&u&(fe>5)).sum()),"of",int((a&u).sum()),"| refused",int((~a).sum()),"of which fine (<=5)",int((~a&(fe<=5)).sum()))
for i in np.flatnonzero(a&(fe>5)): print("  ",P.roi[i],*P.con[i],"slow" if u[i] else "quick","err",round(fe[i],1),"signed",round(sgn[i][int(u[i])],1),"risk",round(P.r0[i,int(u[i])],1),"slow err",round(P.e[i,1],1),"S7",round(P.s7[i,0],2))
sg=np.array(sgn); print("signed quick mean",sg[:,0].mean().round(2),"5 kV:",sg[[c[1]==5 for c in P.con],0].mean().round(2))
print("same accepted units read slowly: ",P.e[a,1].mean().round(2),"wrong",int((P.e[a,1]>5).sum()),"| read quickly",P.e[a,0].mean().round(2),int((P.e[a,0]>5).sum()))
def z(f): return ci(boot(P.roi,f))
print("rule accepted - always slow (all units)",round(fe[a].mean()-P.e[:,1].mean(),2),z(lambda i:fe[i][a[i]].mean()-P.e[i,1].mean()))
print("rule accepted - always quick",round(fe[a].mean()-P.e[:,0].mean(),2),z(lambda i:fe[i][a[i]].mean()-P.e[i,0].mean()))
A=np.ones(P.n,bool); s=stat(P,u,A); print("choice of slow images only, nobody refused: error",round(s["mae"],2),"minus random",round(s["drand"],2),z(lambda i:stat(P,u,A,i)["drand"]),"within state",round(s["drand_state"],2),z(lambda i:stat(P,u,A,i)["drand_state"]),randp(P,u,A,0))
w=lambda i:((fe[i]>5)&a[i]).sum()/a[i].sum()-((~u[i]&a[i]).sum()*(P.e[i,0]>5).mean()+(u[i]&a[i]).sum()*(P.e[i,1]>5).mean())/a[i].sum(); print("wrong-accept share minus random",round(w(np.arange(P.n)),3),z(w))
ah=P.r0[:,1]<=5; print("always slow + refusal by S0: err",P.e[ah,1].mean().round(2),"cov",ah.mean().round(2),"wrong",int((P.e[ah,1]>5).sum()))
uc,ac=P.rule("C"); print("C: extra refusals",int((a&~ac).sum()),"of which were wrong",int((a&~ac&(fe>5)).sum()),"of which right",int((a&~ac&(fe<=5)).sum()),"| rule wrong share",round(17/93,3),"-> expected wrong when the same number is dropped at random",round(17/93*ac.sum(),1),"seen",int((ac&(np.where(uc,P.e[:,1],P.e[:,0])>5)).sum()))
for t in (2.5,2,1.75): uu=P.r0[:,0]>t; aa=np.where(uu,P.r0[:,1],P.r0[:,0])<=t; f=np.where(uu,P.e[:,1],P.e[:,0]); print("stricter S0 limit",t,"err",f[aa].mean().round(2),"cov",aa.mean().round(2),"wrong",int((f[aa]>5).sum()),"cost",(P.c[:,0]+uu*P.c[:,1]).mean().round(2))
for n,k in (("without 5 kV",[c[1]!=5 for c in P.con]),("without VEGA3",[not c[0].startswith("VEGA") for c in P.con]),("10/20 kV, no VEGA3",[c[1]!=5 and not c[0].startswith("VEGA") for c in P.con]),("5 kV only",[c[1]==5 for c in P.con])):
    i=np.flatnonzero(k); t=stat(P,u,a,i); print(n,"units",len(i),{q:round(float(t[q]),2) for q in("mae","cov","wrong","wshare","cost","drand")},"drand ci",[round(x,2) for x in z(lambda j:stat(P,u,a,j[np.isin(j,i)])["drand"])],"quick",P.e[i,0].mean().round(2),"slow",P.e[i,1].mean().round(2),"S7 AUC >3",round(auc(P.s7[i,0],P.e[i,0]>3),2),">5",round(auc(P.s7[i,0],P.e[i,0]>5),2),"S0",round(auc(P.r0[i,0],P.e[i,0]>5),2))
print("raw S0 (no per-state line) AUC quick >3, >5:",[round(auc([v["low"]["S0"] for _,v in P.U],P.e[:,0]>t),2) for t in(3,5)])
b=P.e[:,0]>3; wr=[auc(P.s7[P.roi==x,0],b[P.roi==x]) for x in ROIS]; w0=[auc(P.r0[P.roi==x,0],b[P.roi==x]) for x in ROIS]; print("mean within-region AUC quick>3: S7",np.nanmean(wr).round(2),"S0",np.nanmean(w0).round(2)); k=~np.isnan(wr); wr,w0=np.array(wr)[k],np.array(w0)[k]; ix=rng.integers(len(wr),size=(NB,len(wr))); print("  ci",ci(wr[ix].mean(1)),ci(w0[ix].mean(1)))
g=collections.defaultdict(list)
for i,c in enumerate(P.con): g[c].append(i)
for c,i in sorted(g.items()): print(c,len(i),"quick",P.e[i,0].mean().round(1),"slow",P.e[i,1].mean().round(1),"S7",P.s7[i,0].mean().round(2),"S0risk",P.r0[i,0].mean().round(1),"wrong acc",int((a[i]&(fe[i]>5)).sum()))
