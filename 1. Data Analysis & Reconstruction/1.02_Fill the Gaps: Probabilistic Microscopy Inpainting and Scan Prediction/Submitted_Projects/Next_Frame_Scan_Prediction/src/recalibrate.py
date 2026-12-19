"""Recalibrate on ONE fully scanned image of a new dataset, test on the others. Protocol: PROGRESS.md, 'Recalibration from one full scan'."""
from model import *; from bench import bench_frames; from eval_model import pre; from multiprocessing import Pool; import json
Z=dict(c68=1.0,c90=1.645,c95=1.96); GRID=np.r_[0,np.geomspace(1e-5,3e-2,40)]
def collect():
    M=json.load(open(ROOT/"models/final.json"))["SICM"]; ms=[load(n) for n in M]; fr=bench_frames(); fr=fr[fr.split=="heldout"]; J=[(r._asdict(),p,f) for r in fr.itertuples(index=False) for p,f in BENCH]; D=[]
    with Pool(5) as po:
        for r,p,f,g,m,x,pr in po.imap(pre,J,chunksize=4):
            mean,al,ep=predict(ms,x,m,False,pre=pr); e=np.abs(g-mean)[m].astype(np.float32); s=np.sqrt(al**2+ep**2)[m].astype(np.float32)
            i=np.random.default_rng(0).choice(len(e),min(1500,len(e)),replace=False); D.append(dict(key=r["key"],pattern=p,nominal=f,e=e,s=s,mr=float(np.ptp(g[~m])),rg=float(np.ptp(g)),i=i))
    return D
def fit(D,floor=None):
    """Same recipe as uncertainty.py: floor by NLL, scale so that the 90 % quantile matches."""
    e,u=np.concatenate([np.c_[d["e"][d["i"]],d["s"][d["i"]]]/d["mr"] for d in D]).astype(float).T; best=None
    for fl in (GRID if floor is None else [floor]):
        v=u**2+fl**2+1e-16; n=.5*(1+np.log(np.mean(e**2/v))+np.mean(np.log(v)))
        if best is None or n<best[0]: best=(n,fl)
    fl=float(best[1]); return float(np.quantile(e/np.sqrt(u**2+fl**2+1e-16),.9)/1.645),fl
def score(D,c):
    o=[]
    for d in D:
        u=np.maximum(c[0]*np.sqrt(d["s"]**2+(c[1]*d["mr"])**2),1e-9*d["rg"]); z=d["e"]/u
        o.append({"key":d["key"],**{k:float(np.mean(z<=v)) for k,v in Z.items()},"NLL":float(np.mean(.5*z**2+np.log(u/d["rg"])+.5*np.log(2*np.pi))),"width90":float(np.mean(2*1.645*u)/d["rg"])})
    return pd.DataFrame(o)
def summary(q): g=q.groupby("key").c90.mean(); return {**q.drop(columns="key").mean().to_dict(),"img_std":g.std(),"img_min":g.min(),"img_err":(g-.9).abs().mean()}
if __name__=="__main__":
    D=collect(); K=sorted({d["key"] for d in D}); I=images(); T=np.array([np.asarray(__import__("cv2").resize(I[k].astype(np.float32),(64,64),interpolation=3)).ravel() for k in K]); R=np.corrcoef(T); np.fill_diagonal(R,0)
    print(len(K),"images; pairs with correlation > 0.9:",int((R>.9).sum()//2),"max",R.max().round(3)); S2=json.load(open(ROOT/"results/calibration.json"))["SICM"]; s2=(S2["scale"],S2["floor"]); out=[]
    by={k:[d for d in D if d["key"]==k] for k in K}
    for n,c in (("raw network",(1.,0.)),("calibrated on S2",s2)): out.append(dict(method=n,n_cal=0,cal="",scale=c[0],floor=c[1],n_test=len(K),**summary(score(D,c))))
    rng=np.random.default_rng(0); sets=[[i] for i in range(len(K))]+[sorted(rng.choice(len(K),n,replace=False)) for n in (3,5) for _ in range(43)]
    for q in sets:
        te=[j for j in range(len(K)) if j not in q and not (R[j,q]>.9).any()]; C=[d for i in q for d in by[K[i]]]; t=[d for j in te for d in by[K[j]]]
        for n,fl in (("recalibrated",None),("recalibrated, scale only",s2[1])): c=fit(C,fl); out.append(dict(method=n,n_cal=len(q),cal="|".join(K[i] for i in q),scale=c[0],floor=c[1],n_test=len(te),**summary(score(t,c))))
        # same test images for the two references
        if len(q)==1:
            for n,c in (("raw network (same test)",(1.,0.)),("calibrated on S2 (same test)",s2)): out.append(dict(method=n,n_cal=1,cal=K[q[0]],scale=c[0],floor=c[1],n_test=len(te),**summary(score(t,c))))
    o=pd.DataFrame(out); o.to_csv(ROOT/"results/recalibration.csv",index=False); v=["c68","c90","c95","NLL","width90","img_std","img_min","img_err","scale","floor","n_test"]
    print(o.groupby(["method","n_cal"])[v].mean().round(4).to_string()); a=o[o.method.str.startswith("recal")]; print(a.groupby(["method","n_cal"]).c90.describe(percentiles=[.1,.5,.9]).round(3).to_string())
    print("share of choices within 5 points of 90 %:",a.groupby(["method","n_cal"]).c90.apply(lambda x:((x-.9).abs()<=.05).mean().round(3)).to_dict())
