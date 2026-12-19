"""Aperture-current and uniform-disc radius fit, including C3 upstream overlap."""
from common import *
import paraxial as P
from scipy.optimize import least_squares
from numba import njit

@njit(cache=True)
def pixels(sig):
    # Integrate a circular pupil over a centered square grid.
    pitch=.056
    rad=np.sqrt(2.)*sig
    if rad>8.:return np.hypot(sig,pitch/np.sqrt(6.))
    if rad<1e-9:return pitch/np.sqrt(2.)
    n=int(math.ceil(rad/pitch))
    moment=0.;prev=0.
    for i in range(n):
        t=min(1.,(i+1)*pitch/rad)
        mass=2/np.pi*(np.arcsin(t)+t*np.sqrt(1.-t*t))
        moment+=(mass-prev)*((i+.5)*pitch)**2
        prev=mass
    return np.sqrt(2.*moment)

@njit(cache=True)
def radii(raw):
    return np.array([pixels(abs(x)) for x in raw])

def select(frames):
    return [r for r in frames if (r["control"]["i"]==0 or r["control"]["kind"]=="source") and r['control']['a']==0]

def vector(t):
    return np.r_[[(t[e][k]-m)/s for e,mv,sv in zip(P.NAMES,P.MU[:12].reshape(3,-1),P.SD[:12].reshape(3,-1))
                  for k,m,s in zip(P.KEYS,mv,sv)],(t["c2_aperture"]["z_mm"]-P.MU[-1])/2.]

def estimates(q,cov):
    est={}
    value=P.MU+P.SD*q
    std=P.SD*np.sqrt(np.diag(cov))
    for i,e in enumerate(P.NAMES):
        est[e]={k:[x,s] for k,x,s in zip(P.KEYS,value[4*i:4*i+4],std[4*i:4*i+4])}
    est["c2_aperture"]={"z_mm":[value[-1],std[-1]]}
    return est

class Inputs:
    def __init__(self,frames):
        rows=select(frames)
        self.rows=P.controls(rows)
        self.current=np.log(np.array([r["meta"]["beam_current_A"] for r in rows])*1e9)
        self.obs=np.array([r.get("r",0.) for r in rows])
        self.count=np.array([r["meta"]["electrons"] for r in rows])
        self.coeff=np.where(self.rows[:,4]==0.,1.0018,1.002)
        self.h=.25
        self.isig=.0005
        self.sr=np.hypot(.00028,.0017*self.obs)*np.sqrt(.75+2e5/self.count)
        self.active=np.ones(13,dtype=bool)
    def predict(self,q):
        z=P.forward(q,self.rows,self.h)
        # Current varies as inverse squared position response at the aperture.
        log=-2.*np.log(abs(z[:,0]))
        log-=log[0]
        return log,radii(z[:,3]*self.coeff)
    def residual(self,q):
        I,R=self.predict(q)
        return np.r_[(I-self.current)/self.isig,(R-self.obs)/self.sr,q]
    def step(self,q=None,steps=60):
        q0=np.zeros(13) if q is None else q.copy()
        mask=self.active
        def f(p):
            v=q0.copy()
            v[mask]=p
            return self.residual(v)
        def jac(p):
            a=f(p)
            h=.0005
            return np.column_stack([(f(p+d)-a)/h for d in np.eye(len(p))*h])
        lo=np.full(13,-2.5);hi=np.full(13,2.5)
        lo[[3,7,11]]=0.;hi[[3,7,11]]=5.
        q0[[3,7,11]]=np.clip(q0[[3,7,11]],.0001,5.)
        result=least_squares(f,q0[mask],jac=jac,bounds=(lo[mask],hi[mask]),max_nfev=steps,ftol=1e-7)
        q0[mask]=result.x
        cov=np.eye(13)
        cov[np.ix_(mask,mask)]=np.linalg.inv(result.jac.T@result.jac)
        return q0,cov,result.cost*2,result.nfev
