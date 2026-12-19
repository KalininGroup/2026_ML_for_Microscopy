"""Rotation proposal, one-to-one assignment and observed-only refinement."""
import numpy as np
from scipy.optimize import linear_sum_assignment,least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.constants import h,m_e,e,c
from .crystal import T
def wavelength(kv):
    V=kv*1000
    return h/np.sqrt(2*m_e*e*V*(1+e*V/(2*m_e*c*c)))*1e10
def gate(xyz,lam,angle):
    # Closest excitation to cone, with explicitly assumed 0.012 A^-1 margin.
    return abs(xyz[:,2]+.5*lam*np.sum(xyz**2,axis=1))-np.sin(np.deg2rad(angle))*np.linalg.norm(xyz[:,:2],axis=1)-.012
def triad(a,b):
    a=a/np.linalg.norm(a); b=b-(a@b)*a;b=b/np.linalg.norm(b)
    return np.stack([a,b,np.cross(a,b)],axis=1)
def pairs(q,G,cal,limit=1100):
    # Length/angle screen is a seed approximation; projection and cone checked later.
    rad=np.linalg.norm(G,axis=1);obs=np.linalg.norm(q,axis=1)
    candidates=[]
    for i in range(min(9,len(q))):
        for j in range(i+1,min(10,len(q))):
            cos=q[i]@q[j]/(obs[i]*obs[j])
            if abs(cos)>.78 or min(obs[i],obs[j])<4*cal:continue
            aa=np.where(abs(rad-obs[i])<=max(2.5*cal,.02*obs[i]))[0];bb=np.where(abs(rad-obs[j])<=max(2.5*cal,.02*obs[j]))[0]
            if not len(aa) or not len(bb) or len(aa)*len(bb)>1_000_000:continue
            cosine=(G[aa]@G[bb].T)/(rad[aa,None]*rad[bb][None,:])
            a,b=np.where(abs(cosine-cos)<.045)
            if len(a):
                loss=abs(rad[aa[a]]-obs[i])+abs(rad[bb[b]]-obs[j])+.12*abs(cosine[a,b]-cos)
                candidates.append((i,j,aa[a],bb[b],loss))
    if not candidates:return []
    # Allocate proposals across multiple observed seed pairs to reduce seed bias.
    candidates.sort(key=lambda t:len(t[2])); selected=candidates[:8];out=[]
    budget=max(1,limit//len(selected))
    for i,j,aa,bb,loss in selected:
        for k in np.argsort(loss,kind="stable")[:budget]:
            A=triad(G[aa[k]],G[bb[k]])
            B=triad(np.r_[q[i],0.],np.r_[q[j],0.])
            out.append(B@A.T)
    return out
def assign(q,H,G,R,off,cal,lam,angle,tol):
    xyz=G@R.T;keep=gate(xyz,lam,angle)<=0
    hp=H[keep];pred=xyz[keep,:2]/cal+off
    if not len(hp):return np.empty(0,int),np.empty((0,3),int),np.empty(0)
    # Private dummy column per measured spot; no penalty on unobserved predictions.
    d2=np.sum((q[:,None,:]-pred[None,:,:])**2,axis=-1)
    cost=np.c_[np.minimum(d2,tol**2+1),np.full((len(q),len(q)),tol**2)]
    a,b=linear_sum_assignment(cost)
    ok=(b<len(hp))&(cost[a,b]<tol**2);a=a[ok];b=b[ok]
    return a,hp[b],np.sqrt(d2[a,b])
def fit_fixed(q,h,cr,R,off,cal,lam,angle,sigma=None):
    G=h@cr.B.T
    sigma=np.ones(len(q)) if sigma is None else np.maximum(.35,sigma)
    def fun(p):
        rot=Rotation.from_rotvec(p[:3]).as_matrix()@R;xyz=G@rot.T
        delta=(xyz[:,:2]/cal+p[3:]-q)/sigma[:,None]
        return np.r_[delta.ravel(),np.maximum(gate(xyz,lam,angle),0)/(.003+cal)]
    fit=least_squares(fun,np.r_[np.zeros(3),off],bounds=(np.r_[[-.18]*3,[-4]*2],np.r_[[.18]*3,[4]*2]),loss="soft_l1",f_scale=1.5,max_nfev=70)
    rot=Rotation.from_rotvec(fit.x[:3]).as_matrix()@R
    o=fit.x[3:];xyz=G@rot.T;res=np.linalg.norm(xyz[:,:2]/cal+o-q,axis=1)
    return rot,o,res,float(np.mean(gate(xyz,lam,angle)<=0))
def index(cr,peaks,center,cal,kv,angle,tol=2.0,seed_limit=1100):
    if len(peaks)<6:return None
    q=np.array([[p["x"]-center[0],center[1]-p["y"]] for p in peaks]);sig=np.array([p["sigma_px"] for p in peaks])
    lam=wavelength(kv);H=cr.lattice(float(np.linalg.norm(q,axis=1).max()*cal+.045));G=H@cr.B.T
    R0=pairs(q*cal,G,cal,seed_limit)
    if not R0:return None
    # Fast seed ranking by rounded in-plane inverse projection, not the final assignment.
    inv=np.linalg.inv(cr.B.T);rank=[]
    for R in R0:
        h=np.rint(np.c_[q*cal,np.zeros(len(q))]@R@inv).astype(int)
        zz=h@cr.B.T@R.T;d=np.linalg.norm(zz[:,:2]/cal-q,axis=1)
        good=(d<2.5*tol)&(gate(zz,lam,angle)<=0)&np.any(h!=0,axis=1)
        rank.append((int(good.sum()),float(np.minimum(d,2.5*tol).sum())))
    order=sorted(range(len(R0)),key=lambda i:(-rank[i][0],rank[i][1]))[:16]
    best=None
    for i in order:
        R=R0[i];o=np.zeros(2)
        for _ in range(2):
            ix,h,_=assign(q,H,G,R,o,cal,lam,angle,2.5*tol)
            if len(ix)<6:break
            R,o,res,g=fit_fixed(q[ix],h,cr,R,o,cal,lam,angle,sig[ix])
        ix,h,err=assign(q,H,G,R,o,cal,lam,angle,tol)
        if len(ix)<6:continue
        R,o,res,g=fit_fixed(q[ix],h,cr,R,o,cal,lam,angle,sig[ix])
        keep=(res<tol)&(gate(h@cr.B.T@R.T,lam,angle)<=0)
        ix,h,res=ix[keep],h[keep],res[keep]
        score=(len(ix),-float(np.mean(res**2)) if len(ix) else -np.inf)
        if len(ix)>=6 and (best is None or score>best[0]):best=(score,ix,h,R,o,res)
    if best is None:return None
    _,ix,h,R,o,res=best
    # Both branch hypotheses use identical observed peak IDs. Exchange is optional at pipeline level.
    u,_,vt=np.linalg.svd(cr.B@T@np.linalg.inv(cr.B));U=u@vt
    RB,ob,eb,gb=fit_fixed(q[ix],h@T.T,cr,R@U.T,o,cal,lam,angle,sig[ix])
    return dict(ix=ix,h=h,R=np.stack([R,RB]),offset=np.stack([o,ob]),rms=np.array([np.sqrt(np.mean(res**2)),np.sqrt(np.mean(eb**2))]),gate_B=gb,observed=q[ix],sigma=sig[ix],lam=lam,proposal_count=len(R0))
