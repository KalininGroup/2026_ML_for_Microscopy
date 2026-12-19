"""Shared code for agent e. Curves: 255 samples in time order (t=1..255 of a 256-sample sine period), nN."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from pfc import *
GROUP=dict(S0="p1",S2="p1",S5="p1",S10="p1",X5="p2",X10="p2",X0="p3",X1="p4",X2="p5",S15="L1",X15="L1",X1b="L2")   # same probe + same calibration session
DEV=["S0","S2","S5","S10","X0","X1","X2","X5","X10"]; LOCKED=["S15","X15","X1b"]
X_=np.arange(N); CACHE=H/"cache"
def build(m):
    A,i=raw(m); c=i["lsb_V"]*i["sens"]*i["k"]; R=np.asarray(A[2::4]); o={}
    for nm,dx in (("F",1),("Nb",2)): o[nm]=(series(R[:,dx::4]).astype("f4")*c).reshape(-1,N).astype("f4")      # Nb = pixel right next to F's
    CACHE.mkdir(exist_ok=True); np.savez(CACHE/f"{m}.npz",row=np.repeat(np.arange(2,512,4),128),col=np.tile(np.arange(1,512,4),128),**o)
def load(m,locked_ok=False):
    assert m in DEV or locked_ok, "locked map"
    z=np.load(CACHE/f"{m}.npz"); return {k:z[k] for k in z.files}
_I={}
def I(m):
    if m not in _I: _I[m]=info(m)
    return _I[m]
def piezo(m):
    """tip-base height (nm) at each sample: header amplitude and header phase only (known before measuring)"""
    i=I(m); t0=i["syncq"]+1.4; return -i["amp"]*np.cos(2*np.pi*(T-t0)/256)
def measure(F,m):
    F=np.asarray(F,"f8"); b=F[:,199:249].mean(1,keepdims=True); G=F-b                # baseline: t=200..249, tip far away
    ip=49+G[:,49:110].argmax(1); peak=G[np.arange(len(G)),ip]
    W=np.where((X_[None]>=ip[:,None])&(X_[None]<200),G,np.inf); ia=W.argmin(1); adh=-W.min(1)
    neg=G<0; a=X_[None]>=ip[:,None]
    i0=np.where((neg&a).any(1),(neg&a).argmax(1),N-1); bk=(~neg)&(X_[None]>ia[:,None]); i1=np.where(bk.any(1),bk.argmax(1),N-1)
    P=np.clip(-G,0,None)*((X_[None]>=i0[:,None])&(X_[None]<=i1[:,None])); sep=piezo(m)+G/I(m)["k"]
    return dict(peak=peak,adhesion=adh,work=((P[:,1:]+P[:,:-1])/2*np.diff(sep,axis=1)).sum(1))     # nN, nN, aJ
def contact(M,m): return (M["peak"]>.2*I(m)["setpoint_nN"])&(M["adhesion"]>1)        # scoring only: is the tip on the sample?
def noise_sd(F):
    """random noise: what is left in the far window after its 15 strongest patterns (ringing, drift) are removed"""
    Z=F[:,185:].astype("f8"); Z=Z-Z.mean(0); w=np.linalg.eigvalsh(np.cov(Z.T)); return np.sqrt(np.median(w[:-15]))
