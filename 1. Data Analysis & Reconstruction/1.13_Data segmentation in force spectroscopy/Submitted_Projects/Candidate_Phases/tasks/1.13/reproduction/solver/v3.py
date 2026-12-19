"""Version 3 = the frozen counter with two repairs, both found on development maps:
 R1 baseline: subtract a constant, not a tilted line (on sticky polymers the first quarter is not flat and the line is extrapolated over the whole curve);
 R2 line steps: remove from every feature what a whole scan line shares (tip pick-up, drift). Line offsets come from median differences to lines 1,2,4,8 further on.
Gates, thresholds, clustering of the frozen code are untouched."""
import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from c113 import *
import features as FE
_b,_e=FE._baseline_correct,FE.extract_pass_features
def flatbase(F,d,kind,meta):
    n=F.shape[1]; nb=max(10,n//4); far=np.zeros(n,bool); far[:nb]=True; G=F-F[:,:nb].mean(1,keepdims=True); t=np.arange(nb)-(nb-1)/2; Q=G[:,:nb]; s=(Q@t)/(t@t)
    return G,(Q-s[:,None]*t).std(1),far
def line_offsets(T,lags=(1,2,4,8)):
    ny=len(T); A=[];b=[];w=[]
    for L in lags:
        for r in range(ny-L): a=np.zeros(ny); a[r+L]=1; a[r]=-1; A.append(a); b.append(np.median(T[r+L]-T[r]))
    return np.linalg.lstsq(np.array(A+[np.ones(ny)]),np.array(b+[0.]),rcond=None)[0]
def unstepX(X): return np.stack([X[...,j]-line_offsets(X[...,j])[:,None] for j in range(X.shape[2])],2)
def ext(*a,**k):
    r=_e(*a,**k); r["X_raw"]=unstepX(r["X_raw"]); r["X_slope_corr"]=unstepX(r["X_slope_corr"]); return r
def mode(r1,r2): FE._baseline_correct=flatbase if r1 else _b; FE.extract_pass_features=ext if r2 else _e
def scores(lab,ref):
    """best one-to-one/merge match of a label map to the height reference: ARI, and balanced accuracy of the best 2-group merge"""
    import itertools; l,r=lab.ravel(),ref.ravel(); u=np.unique(l); best=0
    if len(u)>1:
        for m in range(1,len(u)):
            for c in itertools.combinations(u,m): p=np.isin(l,c); best=max(best,(p[r==1].mean()+(~p)[r==0].mean())/2)
    return round(float(ARI(l,r)),3),round(float(max(best,.5)),3)
if __name__=="__main__":
    import ref
    for key in sys.argv[1:]:
        M,m,step=load(key); R=ref.reference(key)[0][::step,::step] if ":" not in key else None
        for r1,r2 in ((0,0),(1,0),(0,1),(1,1)):
            mode(r1,r2); P=V.prepare_map(M,smooth=True,slope_correct=False); r=V.run_vpr(P)
            print(key,"R1" if r1 else "--","R2" if r2 else "--","k",r["k"],[r["k_low"],r["k_high"]],r["status"],[round(x,3) for x in r["area_fracs"]],"pass",round(r["ver_pass_ari"],3),"ref",scores(r["labels"],R) if R is not None else "",flush=True)
            for c in r["cand_summary"][:3]: print("      ",c)
            np.save(f"out/v3_{key.replace(':','_')}_{r1}{r2}.npy",r["labels"])
