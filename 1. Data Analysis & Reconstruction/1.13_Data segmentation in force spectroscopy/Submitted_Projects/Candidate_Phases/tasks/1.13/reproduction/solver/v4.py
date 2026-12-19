"""Version 4 (developed on S20, P22a, P22d and the two P22a crops only). Frozen clustering, gates and thresholds; new inputs:
 1. nine features that need no tilted baseline: adhesion, stiffness against drive, zero crossing, adhesion work, approach dip, tail force, release phase, width, snap force
 2. field correction, borrowed from MRI 'bias field' segmentation: labels, a smooth field (2-D polynomial) and one offset per scan line are estimated together,
    so a tip change, drift or a lateral gradient is not read as a second material."""
import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from v3 import *
from feat_dev import newfeat
from sklearn.mixture import GaussianMixture
NAMES=("adh","stiff","cross","work","app","tail","release","width","snap")
DEG=3
def basis(ny,nx,deg):
    y,x=np.mgrid[-1:1:ny*1j,-1:1:nx*1j]; return np.stack([(x**i*y**j).ravel() for i in range(deg+1) for j in range(deg+1-i)],1)
def field(X,deg=DEG,it=10,seed=0):
    """X (ny,nx,D) scaled -> corrected X, and the two-class separation it ended with"""
    ny,nx,D=X.shape; B=basis(ny,nx,deg); B1=B[:,1:]; best=None
    X0=unstepX(X)
    for pre in (False,True):
        Z=X0.copy()
        if pre: 
            f=X0.reshape(-1,D); w=np.ones(len(f))
            for _ in range(5): c=np.linalg.lstsq(B*w[:,None],f*w[:,None],rcond=None)[0]; r=f-B@c; s=np.median(abs(r),0)*1.48+1e-9; w=1/np.sqrt(1+((r/s)**2).mean(1))
            Z=(f-B1@c[1:]).reshape(X.shape)
        lab=None
        for _ in range(it):
            S=FE.joint_bilateral_smooth((Z-Z.mean((0,1)))/(Z.std((0,1))+1e-9),2,1.2,1.35).reshape(-1,D)
            g=GaussianMixture(2,covariance_type="full",reg_covar=5e-3,n_init=3 if lab is None else 1,random_state=seed,means_init=None if lab is None else np.stack([S[lab==k].mean(0) for k in (0,1)])).fit(S)
            new=g.predict(S)
            if min(np.bincount(new,minlength=2))<30: break
            if lab is not None and (new==lab).mean()>.9995: lab=new; break
            lab=new; f=X0.reshape(-1,D); mu=np.stack([np.median(Z.reshape(-1,D)[lab==k],0) for k in (0,1)])[lab]; r=f-mu
            s=np.median(abs(r-np.median(r,0)),0)*1.48+1e-9; r=np.clip(r,np.median(r,0)-4*s,np.median(r,0)+4*s); R=np.zeros((ny,D))
            for _ in range(3): c=np.linalg.lstsq(B,r-np.repeat(R,nx,0),rcond=None)[0]; q=(r-B@c).reshape(ny,nx,D); R=np.median(q,1); R-=R.mean(0)
            Z=(f-B1@c[1:]-np.repeat(R,nx,0)).reshape(X.shape)
        if lab is None: continue
        f=Z.reshape(-1,D); s=np.sqrt((f[lab==0].var(0)+f[lab==1].var(0))/2)+1e-9; d=abs(f[lab==0].mean(0)-f[lab==1].mean(0))/s; sep=float(np.sort(d)[-3:].mean())
        if best is None or sep>best[1]: best=(Z,sep,pre)
    return best if best else (X0,0.,False)
def ext4(F,d,topo,kind,meta,pca_model=None):
    r=_e0(F,d,topo,kind,meta,pca_model); fw=(d-F/meta["k_N_m"]).reshape(-1,F.shape[-1])[0]; f=newfeat(F,fw); X=np.stack([f[k] for k in NAMES],2)
    lo,hi=np.percentile(X.reshape(-1,X.shape[2]),[.1,99.9],axis=0); X=np.clip(X,lo,hi); sc=X.reshape(-1,X.shape[2]).std(0)+1e-9; Z,sep,pre=field(X/sc)
    r["X_raw"]=Z*sc; r["X_slope_corr"]=r["X_raw"]; r["field"]=(sep,pre); r["X_before"]=X; r["feature_names"]=list(NAMES); return r
from v3 import _e as _e0,_b
def use(on): FE._baseline_correct=_b; FE.extract_pass_features=ext4 if on else _e0
def count(M): use(True); P=V.prepare_map(M,smooth=True,slope_correct=False); r=V.run_vpr(P); use(False); return r,P
if __name__=="__main__":
    import ref
    for key in sys.argv[1:]:
        t=time.time(); M,m,step=load(key); R=ref.reference(key)[0][::step,::step] if ":" not in key else None; L=[]
        for q,MM in (("fwd",M),("bwd",swap(M))):
            r,P=count(MM); L.append(r["labels"]); print(key,q,"k",r["k"],[r["k_low"],r["k_high"]],r["status"],[round(x,3) for x in r["area_fracs"]],"pass",round(r["ver_pass_ari"],3),"ref",scores(r["labels"],R) if R is not None else "",{a:b[2] for a,b in ((p,(0,0,d["artifacts"])) for p,d in r["decisions"].items())},f"{time.time()-t:.0f}s",flush=True)
            if q=="fwd":
                for c in r["cand_summary"][:4]: print("      ",c)
        print("   fwd/bwd ARI",round(ARI(L[0].ravel(),L[1].ravel()),3)); np.savez_compressed(f"out/v4_{key.replace(':','_')}.npz",a=L[0],b=L[1],X=P["full_X_raw"].astype("f4"))
