import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from v3 import *
import ref
from sklearn.metrics import roc_auc_score as auc
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def newfeat(F,fw):
    """F (ny,nx,150) -> dict of robust features; constant baseline = mean of first 10 phases"""
    G=F-F[...,:30].mean(-1,keepdims=True); n=150; H=G[...,75:148]
    adh=-H.min(-1); pk=H.max(-1); x=fw[82:90]-fw[82:90].mean(); st=-(G[...,82:90]@x)/(x@x)
    half=H< -0.5*adh[...,None]; last=n-1-75-np.argmax(half[...,::-1],-1)                # last phase still stuck at half the adhesion
    first=np.argmax(H<0,-1)
    work=(np.clip(-H,0,None)*np.abs(np.gradient(fw))[75:148]).sum(-1); app=-G[...,40:65].min(-1)
    return dict(adh=adh,peak=pk,stiff=st,release=last.astype(float),cross=first.astype(float),width=(last-first).astype(float),work=work,app=app,tail=-G[...,110:120].mean(-1),snap=G[...,55:62].mean(-1))
if __name__=="__main__":
    fig,ax=plt.subplots(3,10,figsize=(34,11)); 
    for i,key in enumerate(("S20","P22d","P22a")):
        M,m,step=load(key); R=ref.reference(key)[0][::step,::step].ravel(); f=newfeat(M["F_a"],phase(m.free_nm[None])[0]); print(key)
        g=M["F_a"]-M["F_a"][...,:30].mean(-1,keepdims=True)
        print("  phase AUC",[round(auc(R,(g[...,j]-line_offsets(g[...,j])[:,None]).ravel()),2) for j in range(45,150,5)])
        for a,(k,v) in zip(ax[i],f.items()):
            u=v-line_offsets(v)[:,None]; A=auc(R,u.ravel()); print(f"  {k} raw {auc(R,v.ravel()):.2f} unstep {A:.2f}"); q=np.percentile(u,[1,99]); a.imshow(u,origin="lower",vmin=q[0],vmax=q[1]); a.set_title(f"{key} {k} {A:.2f}"); a.axis("off")
        M2=phase(m.free_nm[None])
        G=g.reshape(-1,150); print("  mean PS",G[R==1].mean(0)[::10].round(1)); print("  mean other",G[R==0].mean(0)[::10].round(1))
    plt.tight_layout(); plt.savefig("fig/feat_dev.png",dpi=45)
