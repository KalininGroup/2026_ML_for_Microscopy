"""Height-only reference: where the raised (or, in SBS-PS, lowered) material is. Independent of every force curve.
PS-LDPE 20 um: the two lobes by watershed on the height slope (markers: the one-phase boxes and a strip of LDPE), plus droplets.
PS-LDPE 5 um: droplets = local bumps. SBS-PS: Otsu on line-corrected height."""
import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from nsio import *
from crops import BOX
from scipy.ndimage import median_filter,gaussian_filter,gaussian_gradient_magnitude,watershed_ift,binary_opening
import scipy.ndimage as nd
def unstep(T):
    """remove jumps shared by a whole line: cumulative median of the line-to-line difference, then a plane"""
    T=np.asarray(T,"f8"); d=np.median(np.diff(T,axis=0),axis=1); T=T-np.r_[0,np.cumsum(d)][:,None]
    ny,nx=T.shape; y,x=np.mgrid[-1:1:ny*1j,-1:1:nx*1j]; A=np.c_[np.ones(T.size),x.ravel(),y.ravel()]; c=np.linalg.lstsq(A,T.ravel(),rcond=None)[0]; return T-(A@c).reshape(T.shape)
def otsu(v):
    h,e=np.histogram(v,256); c=(e[1:]+e[:-1])/2; w=np.cumsum(h); s=np.cumsum(h*c); t=w[-1]
    with np.errstate(all="ignore"): q=(s[-1]*w/t-s)**2/(w*(t-w))
    return c[np.nanargmax(q[:-1])]
def reference(key):
    """1 = PS, 0 = the other polymer, on the full pixel grid; droplets only where they stand out by 12-15 nm or more"""
    M=Map(key,topo_only=True); T=M.topo(); H=unstep(T); X,Y=M.pos(); x,y=X.mean(0),Y.mean(1)
    if key[0]=="S":
        G=gaussian_filter(H,1.5); G=G-gaussian_filter(G,M.nx/4) if key=="S20" else G
        return (G>otsu(G)).astype(int),H            # PS is the higher, smoother phase in SBS-PS
    px=M.size_um/M.nx; w=int(round(1.6/px)/2)*2+1 if M.size_um<10 else 33
    s=4 if M.size_um<10 else 1; h=H[::s,::s]; bg=median_filter(h,size=max(5,w//s)); D=nd.zoom(h-bg,s,order=1)[:M.ny,:M.nx] if s>1 else h-bg
    drop=binary_opening(D>(15 if s>1 else 12),iterations=1 if s==1 else 3)
    if M.size_um<10: return drop.astype(int),H
    mk=np.zeros(H.shape,"i2")
    for b in BOX.values(): mk[np.ix_((y>=b[2])&(y<=b[3]),(x>=b[0])&(x<=b[1]))]=2
    mk[np.ix_(y<26,(x>20.5)&(x<25))]=1; mk[np.ix_(y<10,(x>18)&(x<35))]=1; mk[np.ix_(y<14.9,(x>26)&(x<35.6))]=1; mk[np.ix_(y<8.5,x<15.5)]=1
    mk[np.ix_((y>11.4)&(y<15.5),x<14.6)]=2
    g=gaussian_gradient_magnitude(H,1.5); g=np.clip(g/np.percentile(g,97)*200,0,255).astype("u1")
    lobe=watershed_ift(g,mk)==2
    return (lobe|drop).astype(int),H
if __name__=="__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,9,figsize=(36,8.5))
    for i,k in enumerate(F):
        R,H=reference(k); v=np.percentile(H,[1,99]); ax[0,i].imshow(H,origin="lower",cmap="gray",vmin=v[0],vmax=v[1]); ax[1,i].imshow(R,origin="lower",interpolation="nearest"); ax[0,i].set_title(k); ax[1,i].set_title(f"{R.mean():.3f}"); np.save(f"out/ref_{k}.npy",R.astype("u1"))
    for a in ax.ravel(): a.axis("off")
    plt.tight_layout(); plt.savefig("fig/reference.png",dpi=45)
