"""Row-block CV reconstructions -> measurements saved to cv.npz"""
from lib import *
import time, pickle
t0=time.time(); F=dev("Forward")*C2N; B=dev("Backward")*C2N
out={"full":measure(F),"fullB":measure(B)}; aux={"pos":{},"sig":{},"rmse":{}}
blank=lambda:{k:np.full(K,np.nan) for k in out["full"]}
for nm in ("den","denB","noisy"): out[nm]=blank()
thr={"adhesion":np.zeros(K),"dmt":np.zeros(K)}; rng=np.random.default_rng(0); noise=[]
aux["rmse"]["den"]=np.zeros(K); ringing=[]
keepR={}
for b,tr,te in folds():
    mo=Model(F[tr]); s2=np.median(mo.ev[-50:]); noise.append(np.sqrt(s2))
    Mt={k:v[tr] for k,v in out["full"].items()}
    for k in thr: thr[k][te]=otsu(np.clip(Mt[k],*np.nanpercentile(Mt[k],[1,99])))
    D=mo.wiener(F[te]); aux["rmse"]["den"][te]=rmse(D,F[te]); E=F[te]-D
    E=E[rng.permutation(len(te))]*np.sqrt(s2/ (E**2).mean())
    for nm,A in (("den",D),("denB",mo.wiener(B[te])),("noisy",D+E)):
        for k,v in measure(A).items(): out[nm][k][te]=v
    for m in (8,15,25,38):
        for n in METHODS:
            i=positions(mo,n,m); assert len(i)==m
            g=n.startswith("gauss"); sg=pick_sig(F[tr],ROWS[tr],n,m) if g else 0
            aux["pos"][n,m,b]=i; aux["sig"][n,m,b]=sg
            for A,suf in ((F,""),(B,"|B")):
                Y=A[te][:,i]; R=mo.rec(Y,i,sg) if g else interp(Y,i,n)
                key=f"{n}|{m}{suf}"; out.setdefault(key,blank()); aux["rmse"].setdefault(key,np.zeros(K))[te]=rmse(R,A[te])
                for k,v in measure(R).items(): out[key][k][te]=v
                if b==3 and not suf: keepR[n,m]=R.astype("f4")
    print("fold",b,round(time.time()-t0,1),"s",flush=True)
print("white noise nN per fold",np.round(noise,4),"= % of median range",100*np.median(noise)/np.median(np.ptp(F,axis=1)))
aux["noise"]=noise; aux["thr"]=thr; aux["keepR"]=keepR
pickle.dump((out,aux),open("cv.pkl","wb"))
