"""One-phase crops inside the two large lobes of the 20 um PS-LDPE maps. Chosen by eye on the HEIGHT images only."""
import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from nsio import *
BOX={"R":(30.8,35.0,18.7,25.6),"L":(13.9,17.2,15.5,25.6)}   # um in stage sensor coordinates: x0,x1,y0,y1
def flat(T):
    T=T-np.median(T,1,keepdims=True); x=np.linspace(-1,1,T.shape[1]); return T-np.outer(T@x/(x@x),x)
def box(M,name):
    X,Y=M.pos(); x=X.mean(0); y=Y.mean(1); b=BOX[name]; c=np.where((x>=b[0])&(x<=b[1]))[0]; r=np.where((y>=b[2])&(y<=b[3]))[0]
    return r[0],r[-1]+1,c[0],c[-1]+1
if __name__=="__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,3,figsize=(17,17))
    for i,k in enumerate(("P22a","P22b","P22c")):
        M=Map(k,topo_only=True); T=flat(M.topo()); v=np.percentile(T,[1,99]); ax[i,0].imshow(T,origin="lower",cmap="gray",vmin=v[0],vmax=v[1])
        for j,b in enumerate(BOX):
            r0,r1,c0,c1=box(M,b); print(k,b,r0,r1,c0,c1,(r1-r0)*(c1-c0)); ax[i,0].plot([c0,c1,c1,c0,c0],[r0,r0,r1,r1,r0],"r"); t=M.topo()[r0:r1,c0:c1]; t=flat(t); v=np.percentile(t,[.5,99.5]); ax[i,1+j].imshow(t,origin="lower",cmap="gray",vmin=v[0],vmax=v[1]); ax[i,1+j].set_title(f"{k} {b} {v[1]-v[0]:.1f} nm")
    plt.tight_layout(); plt.savefig("fig/crops_height.png",dpi=50)
