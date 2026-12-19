"""Conditional A/C intensity screening with no absent-reflection evidence.
The portable model is not the historical Step 28 twelve-scenario protocol."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from scipy.spatial.transform import Rotation
from scipy.constants import e,m_e,c
from .crystal import T
from .index import fit_fixed,gate
def dynamic(cr,h,R,lam,kv,angle,cap=100,azimuth=24):
    """Five angular centers, thirteen thicknesses, finite elastic coupling."""
    th=np.geomspace(2,120,13);offs=np.array([[0,0],[.25,0],[-.25,0],[0,.25],[0,-.25]])
    pool=cr.lattice(max(1.35,float(np.linalg.norm(h@cr.B.T,axis=1).max()+.03)))
    lab=pool@cr.B.T@R.T;score=np.maximum(gate(lab,lam,angle+0.25),0)+.003*np.sum(lab**2,axis=1)
    beams=[(0,0,0)]+list(map(tuple,h));seen=set(beams)
    for j in np.argsort(score):
        k=tuple(pool[j])
        if k not in seen:beams.append(k);seen.add(k)
        if len(beams)>=max(cap,len(h)+1):break
    H=np.array(beams);diff=(H[:,None,:]-H[None,:,:]).reshape(-1,3)
    u,iv=np.unique(diff,axis=0,return_inverse=True)
    F=cr.F(u)[iv].reshape(len(H),len(H));gamma=1+e*kv*1000/(m_e*c*c)
    V=gamma*lam/cr.volume*F
    np.fill_diagonal(V,0)
    if not np.allclose(V,V.conj().T,atol=1e-9):raise ValueError("Non-Hermitian elastic coupling")
    out=[];max_flux=0
    for tx,ty in offs:
        rr=Rotation.from_rotvec(np.deg2rad([tx,ty,0])).as_matrix()@R
        xyz=H@cr.B.T@rr.T;g2=np.sum(xyz**2,axis=1);I=np.zeros((len(th),len(H)))
        for ph in 2*np.pi*np.arange(azimuth)/azimuth:
            a=np.deg2rad(angle);k=np.array([np.sin(a)*np.cos(ph),np.sin(a)*np.sin(ph),np.cos(a)])
            S=-(xyz@k+.5*lam*g2);M=V.copy();M[np.diag_indices(len(H))]=2*np.pi*S
            w,v=eigh(M,check_finite=False)
            wave=v@(v[0,:].conj()[:,None]*np.exp(1j*w[:,None]*th[None,:]*10))
            intensity=abs(wave.T)**2
            max_flux=max(max_flux,float(np.max(abs(intensity.sum(1)-1))));I+=intensity/azimuth
        out.append(I[:,1:1+len(h)])
    if max_flux>1e-7:raise RuntimeError("Elastic propagator failed flux test")
    return np.asarray(out).reshape(-1,len(h))
def predict(cr,fit,mode,kv,angle,cap=100):
    h=fit["h"];hB=h@T.T
    if mode=="kinematic":
        return np.stack([abs(cr.F(h))**2,abs(cr.F(hB))**2])[:,None,:]
    return np.stack([dynamic(cr,h,fit["R"][0],fit["lam"],kv,angle,cap),dynamic(cr,hB,fit["R"][1],fit["lam"],kv,angle,cap)])
def score(cr,h,I,P,seed=42,noise=1.,radial=True):
    """Equal-weight model marginalization, grouped train/heldout splits; descriptive scores."""
    n=len(h);orb=[cr.group(k) for k in h];groups=sorted(set(orb))
    if n<8 or len(groups)<6:return dict(verdict="not_evaluable",tests=0)
    q=(np.linalg.norm(h@cr.B.T,axis=1)+np.linalg.norm((h@T.T)@cr.B.T,axis=1))/2
    q=(q-q.mean())/max(q.std(),1e-8)
    H=np.c_[np.ones(n),q] if radial else np.ones((n,1))
    log=np.log(P+np.maximum(.03*np.median(P,axis=-1,keepdims=True),1e-30))
    E=np.log(I)-log;rg=np.random.default_rng(seed);rows=[]
    weights=np.array([1/orb.count(x) for x in orb])
    for _ in range(8):
        perm=rg.permutation(len(groups));A={groups[k] for k in perm[:len(groups)//2]};v=np.array([x in A for x in orb])
        if min(v.sum(),(~v).sum())<4:continue
        for tr in (v,~v):
            te=~tr;D=H[tr];w=weights[tr];ridge=np.diag([0,1.]) if radial else np.zeros((1,1))
            beta=(E[:,:,tr]*w)@D@np.linalg.pinv(D.T@(w[:,None]*D)+ridge)
            err=E-beta@H.T
            ll=-2.5*np.log1p((err/noise)**2/4)*weights
            train=ll[:,:,tr].sum(-1);Z=logsumexp(train,axis=1)
            t=(Z-np.log(P.shape[1]))/weights[tr].sum()
            pred=(logsumexp(train+ll[:,:,te].sum(-1),axis=1)-Z)/weights[te].sum()
            rm=np.sqrt(np.sum((np.sum(np.exp(train-Z[:,None])[:,:,None]*err[:,:,te],axis=1)**2)*weights[te],axis=1)/weights[te].sum())
            rows.append((t[0]-t[1],pred[0]-pred[1],rm[0],rm[1]))
    if not rows:return dict(verdict="not_evaluable",tests=0)
    v=np.array(rows);rms=np.sqrt(np.mean(v[:,2:]**2,axis=0));d=float(v[:,1].mean());verdict="unresolved"
    for k,s in enumerate((1,-1)):
        if len(v)==16 and np.all(v[:,:2]*s>0) and s*d>=.15 and rms[1-k]-rms[k]>=.15 and rms[k]<=1.5:verdict="AB"[k]
    return dict(verdict=verdict,tests=len(v),delta=d,rms_A=float(rms[0]),rms_B=float(rms[1]))
def resolve(cr,fit,peaks,mode,kv,angle,cal,exchange):
    if not exchange:return dict(status="indexed_candidate",branch="",reason="A/C test disabled")
    h=fit["h"];n=sum(cr.point_key(x)!=cr.point_key(x@T.T) for x in h)
    if not n:return dict(status="symmetry_equivalent",branch="",reason="A/C maps to point-group/Friedel equivalents",inequivalent=0)
    if fit["gate_B"]<.85 or max(fit["rms"])>2.5:
        return dict(status="unresolved",branch="",reason="Both local branches not geometrically adequate",inequivalent=n)
    if mode=="geometry" or not cr.atoms:
        return dict(status="unresolved",branch="",reason=cr.intensity_note if not cr.atoms else "Geometry-only mode does not select A/C",inequivalent=n)
    I=np.array([peaks[i]["intensity"] for i in fit["ix"]]);alt=np.array([peaks[i]["model_intensity"] for i in fit["ix"]])
    if len(h)<8 or len(set(cr.group(x) for x in h))<6:return dict(status="not_evaluable",branch="",reason="Too few common observed reflections",inequivalent=n)
    P=predict(cr,fit,mode,kv,angle)
    tests=[score(cr,h,I,P,noise=s,radial=r) for s,r in ((1.,True),(.65,True),(1.4,True),(1.,False))]
    tests.append(score(cr,h,alt,P));tests.append(score(cr,h,I,P,seed=1247))
    if mode=="dynamic":
        for a in (max(0,angle-.2),angle+.2):
            tests.append(score(cr,h,I,predict(cr,fit,mode,kv,a,cap=120)))
    b=tests[0]["verdict"];good=b in ("A","B") and all(x["verdict"]==b for x in tests)
    if good:
        k="AB".index(b);good=fit["rms"][k]<=1.5 and fit["rms"][k]-fit["rms"][1-k]<=.3
    return dict(status="conditional_preference" if good else "unresolved",branch=b if good else "",reason="Internal heldout intensity consistency; not certified" if good else "Evidence not stable across scenarios",inequivalent=n,intensity_rms_A=tests[0].get("rms_A"),intensity_rms_B=tests[0].get("rms_B"),scenarios=tests)
