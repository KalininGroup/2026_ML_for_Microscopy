"""Tables from cv.pkl: measurement errors against the repeat difference and the noise, pass/fail, material maps."""
from lib import *
import pickle, csv
out,aux=pickle.load(open("cv.pkl","rb")); f=out["full"]; fb=out["fullB"]; KEYS=list(f)
g=lambda v:v.reshape(70,100)
def shifted(a,s,dy=0):
    r=np.full((70,100),np.nan); a=g(a)
    ys=slice(max(0,-dy),min(70,70-dy)); yt=slice(max(0,dy),min(70,70+dy))
    xs=slice(max(0,-s),min(100,100-s)); xt=slice(max(0,s),min(100,100+s)); r[yt,xt]=a[ys,xs]; return r.ravel()
def cc(a,b):
    o=np.isfinite(a)&np.isfinite(b); return np.corrcoef(a[o],b[o])[0,1]
best=max(((cc(f["adhesion"],shifted(fb["adhesion"],s,dy)),s,dy) for s in range(-8,9) for dy in (-2,-1,0,1,2)))
S,DY=best[1],best[2]; print("registration: best Backward shift x,y =",S,DY,"corr %.3f, unshifted %.3f"%(best[0],cc(f["adhesion"],fb["adhesion"])))
rs=lambda e:(np.nanpercentile(e,84.135)-np.nanpercentile(e,15.865))/2
reg=lambda d:{k:shifted(d[k],S,DY) for k in d}
FB=reg(fb); DB=reg(out["denB"]); thr=aux["thr"]; blk=ROWS//10
mat=f["adhesion"]>thr["adhesion"]; print("sticky (SBS-like) share %.3f"%mat.mean())
def kappa(a,b,o):
    a,b=a[o],b[o]; p=(a==b).mean(); q=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return (p-q)/(1-q)
def within(a,b):
    return np.mean([cc(np.where(mat==c,a,np.nan),np.where(mat==c,b,np.nan)) for c in (0,1)])
def clipd(k,x): lo,hi=np.nanpercentile(f[k],[.5,99.5]); return np.clip(x,lo,hi)   # tames slope/dmt outliers for correlations and gain
def gain(a,k):
    A,F0,B0=clipd(k,a),clipd(k,f[k]),clipd(k,FB[k]); o=np.isfinite(A)&np.isfinite(F0)&np.isfinite(B0)
    return np.cov(A[o],B0[o])[0,1]/np.cov(F0[o],B0[o])[0,1]
ctx={}
print("\nCONTEXT (nothing missing)\nmeasure       med     mapSD | F-B same px  registered  neighbour | noise only | denoised-full | r(F,B) raw/reg within | den F-B r")
for k in KEYS:
    d0=f[k]-fb[k]; d1=f[k]-FB[k]; G=g(f[k]); nb=(G[:,1:]-G[:,:-1]); no=out["noisy"][k]-out["den"][k]; dn=out["den"][k]-f[k]
    ctx[k]=dict(sc=rs(d1),p95=np.nanpercentile(abs(d1),95),wr=within(clipd(k,f[k]),clipd(k,FB[k])))
    print(f"{k:11s} {np.nanmedian(f[k]):7.3f} {np.nanstd(clipd(k,f[k])):7.3f} | {rs(d0):8.3f} {rs(d1):8.3f} {rs(nb):8.3f} | {rs(no):7.4f} | {rs(dn):7.4f} | {cc(clipd(k,f[k]),clipd(k,fb[k])):.3f} {cc(clipd(k,f[k]),clipd(k,FB[k])):.3f} {ctx[k]['wr']:.3f} | {cc(clipd(k,out['den'][k]),clipd(k,DB[k])):.3f}")
kc={}
for k in ("adhesion","dmt"):
    o=np.isfinite(FB[k])&np.isfinite(f[k]); kc[k]=kappa(f[k]>thr[k],FB[k]>thr[k],o); print("class map",k,"threshold",thr[k].mean().round(3),"kappa full F vs registered full B %.3f"%kc[k])
rows=[]; rng=np.random.default_rng(1); bs=rng.integers(0,7,(1000,7))
for m in (8,15,25,38):
    print(f"\n===== {m} points\nmethod        rmse% | measure      bias  scatter  (scatter/FB)  p95/p95FB   r   r_within gain | bias stiff/sticky | nan% pass")
    for n in METHODS:
        q=out[f"{n}|{m}"]
        for k in KEYS:
            e=q[k]-f[k]; c=ctx[k]; a=clipd(k,q[k])
            v=dict(method=n,points=m,measure=k,rmse=100*np.median(aux["rmse"][f"{n}|{m}"]),bias=np.nanmedian(e),scatter=rs(e),
              bias_rel=abs(np.nanmedian(e))/c["sc"],sc_rel=rs(e)/c["sc"],p95_rel=np.nanpercentile(abs(e),95)/c["p95"],r=cc(a,clipd(k,f[k])),
              rw=within(a,clipd(k,f[k])),gain=gain(q[k],k),rB=cc(a,clipd(k,FB[k])),b0=np.nanmedian(e[~mat]),b1=np.nanmedian(e[mat]),nan=100*np.mean(~np.isfinite(q[k])),
              s0=rs(e[~mat]),s1=rs(e[mat]))
            E=[[e[blk==b] for b in s] for s in bs[:300]] if n!="linear" or 1 else 0
            z=[rs(np.concatenate(x))/c["sc"] for x in E]; v["sc_lo"],v["sc_hi"]=np.percentile(z,[2.5,97.5])
            z=[np.nanmedian(np.concatenate(x)) for x in E]; v["b_lo"],v["b_hi"]=np.percentile(z,[2.5,97.5])
            t=[v["bias_rel"]<=.1,v["sc_rel"]<=.5,v["p95_rel"]<=1,v["r"]>=.95 and v["rw"]>=c["wr"],.95<=v["gain"]<=1.05]
            v["tests"]="".join("Y" if x else "-" for x in t); v["pass"]=all(t)
            if k in kc:
                o=np.isfinite(q[k])&np.isfinite(f[k]); v["kappa"]=kappa(f[k]>thr[k],q[k]>thr[k],o); v["kappa_FB"]=kc[k]; v["map_pass"]=v["kappa"]>=max(.95,kc[k])
            rows.append(v)
            print(f"{n:12s} {v['rmse']:5.2f} | {k:11s} {v['bias']:8.3f} {v['scatter']:7.3f} ({v['sc_rel']:.2f} [{v['sc_lo']:.2f},{v['sc_hi']:.2f}]) {v['p95_rel']:.2f} {v['r']:.3f} {v['rw']:.3f} {v['gain']:.3f} rB {v['rB']:.3f} | {v['b0']:7.3f} {v['b1']:7.3f} | {v['nan']:.1f} {v['tests']} {'PASS' if v['pass'] else ''} {'kappa %.3f'%v['kappa'] if 'kappa' in v else ''}")
ks=list(dict.fromkeys(k for r in rows for k in r))
w=csv.DictWriter(open("results.csv","w"),ks); w.writeheader(); w.writerows(rows)
pickle.dump((rows,ctx,kc,S,DY,mat),open("analysis.pkl","wb"))
