"""Lumped finite volumes, exact piecewise-linear forcing and lagged thermometer readings."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm

ROWS,COLS=4,9
PLATE=ROWS*COLS
LEFT,RIGHT,HEAD,MOUNT=range(PLATE,PLATE+4)
CORNERS={'SW':0,'SE':8,'NW':27,'NE':35}
LAG=np.array([1.2,1.9,2.6,3.3])           # s
BIAS=np.array([.04,-.05,.03,-.02])          # K

def require(cond,message):
    if not cond:raise ValueError(message)

@dataclass(frozen=True)
class Network:
    C: np.ndarray           # J/K
    G: np.ndarray           # W/K, internal graph Laplacian
    S: np.ndarray           # W/K, programmed stage contact
    V: np.ndarray           # W/K, ambient leakage
    P: np.ndarray           # nm/K relative translation sensitivities
    @property
    def H(self):
        return self.G+np.diag(self.S+self.V)

def apparatus():
    """Midrange coefficients for the 4 × 9 support geometry. Zero initial temperature rise."""
    n=PLATE+4
    G=np.zeros((n,n))
    C=np.r_[np.full(PLATE,.1035),.27,1.77,.655,2.075]
    S=np.zeros(n);V=np.zeros(n)
    def link(i,j,g):
        G[i,i]+=g;G[j,j]+=g
        G[i,j]-=g;G[j,i]-=g
    for i in range(PLATE):
        y,x=divmod(i,COLS)
        if x+1<COLS:link(i,i+1,.049)
        if y+1<ROWS:link(i,i+COLS,.1165)
        S[i]=.012*(1.35-.7*x/8)*(1.12-.24*y/3)
        V[i]=.001+.0018*(x in (0,8))
    for branch,sites in ((LEFT,(1,2,10,11,19)),(RIGHT,(16,24,25,33,34))):
        for j in sites:link(branch,j,.023/len(sites))
        link(branch,HEAD,.00235)
        link(branch,MOUNT,.00155)
    for j in (4,5,12,13,21,22,30,31):link(j,MOUNT,.0011)
    link(HEAD,MOUNT,.0045)
    V[[HEAD,MOUNT]]=[.0022,.0036]

    # Signed responses, not fitted to this example.
    plate=np.array([3.1,-1.5,.55])
    differential=np.array([2.6,3.,-.40])
    bend=np.array([15.,-8.,1.2])
    gradient=np.array([1.2,2.,.20])
    tail=np.array([.9,-.6,.20])
    flex=np.array([.4,-.8,.20])
    P=np.zeros((n,3))
    P[list(CORNERS.values())]+=(plate+differential-flex)/4
    P[HEAD]+=tail-differential
    P[LEFT]+=bend;P[RIGHT]-=bend
    P[CORNERS['SW']]+=gradient;P[CORNERS['NE']]-=gradient
    P[MOUNT]+=flex-tail
    return Network(C,G,S,V,P)

def modes(net):
    require(np.all(net.C>0) and np.all(net.S>=0) and np.all(net.V>=0),
            'Capacities must be positive and contacts nonnegative.')
    require(np.allclose(net.G,net.G.T,rtol=0,atol=1e-14) and
            np.max(np.abs(net.G.sum(axis=1)))<1e-13,'Internal conduction must conserve heat.')
    require(np.all(net.G-np.diag(np.diag(net.G))<=0),'Negative internal conductance.')
    inv=1/np.sqrt(net.C)
    rates,Q=np.linalg.eigh(net.H*inv[:,None]*inv[None,:])
    require(np.min(rates)>0,'The passive system is not asymptotically stable.')
    U=Q*inv[:,None]
    return rates,U,U.T@net.S

def exact(net,programme,at):
    """Compute the temperatures directly at each requested second, including irregular pixel times."""
    knots,level=programme.T
    at=np.asarray(at,dtype=float)
    require(at.ndim==1 and len(at)>0 and np.isfinite(at).all() and
            at.min()>=knots[0] and at.max()<=knots[-1],'Times outside programme support.')
    rates,U,b=modes(net)
    def advance(z,u,v,dt):
        dt=np.asarray(dt,dtype=float)[...,None]
        x=dt*rates
        m=np.expm1(-x)
        h1=-m/rates
        h2=np.where(x<1e-4,dt**2*(.5-x/6+x*x/24-x**3/120),(x+m)/rates**2)
        return np.exp(-x)*z+b*(u*h1+v*h2)
    def segment(t):
        return np.searchsorted(knots[1:-1],t,side='right')
    slots=segment(at)
    z=np.zeros(len(net.C))
    out=np.empty((len(at),len(net.C)))
    for i,step in enumerate(np.diff(knots)):
        v=(level[i+1]-level[i])/step
        ix=np.flatnonzero(slots==i)
        if len(ix):out[ix]=advance(z,level[i],v,at[ix]-knots[i])@U.T
        z=advance(z,level[i],v,step)
    require(np.isfinite(out).all(),'Invalid thermal result.')
    require(out.min()>=-1e-8 and out.max()<=level.max()+1e-8,
            'Temperature left the passive envelope.')
    return out

def independent_balance(net,programme):
    """Alternative augmented matrix solution, exact net heat per 1 s interval for integer knots."""
    t=np.arange(int(programme[-1,0])+1,dtype=float)
    x=np.interp(t,*programme.T)
    n=len(net.C)
    A=np.zeros((n+4,n+4))
    A[:n,:n]=-net.H/net.C[:,None]
    A[:n,n]=net.S/net.C
    A[n,n+1]=1.           # prescribed linear temperature
    A[n+2,:n]=-net.S
    A[n+2,n]=net.S.sum()  # stage power can become negative during cooling
    A[n+3,:n]=net.V       # ambient heat removal
    T=expm(A)
    state=np.zeros((len(t),n+4))
    for j in range(len(t)-1):
        state[j,n:n+2]=[x[j],x[j+1]-x[j]]
        state[j+1]=T@state[j]
    stored=state[:,:n]@net.C
    defect=np.abs(stored-state[:,n+2]+state[:,n+3])
    discrepancy=np.max(abs(state[:,:n]-exact(net,programme,t)))
    require(0<=defect.max()<1e-8 and 0<=discrepancy<1e-8,
            'Thermal energy balance or alternate propagation disagreed.')
    return dict(max_energy_residual_J=float(defect.max()),max_method_delta_K=float(discrepancy),
                stage_net_J=float(state[-1,n+2]),ambient_removed_J=float(state[-1,n+3]),
                final_stored_J=float(stored[-1]))

def readings(X,channels):
    """Four or fewer 1 Hz corner thermometers. No inverse estimator or hidden fitting."""
    labels=list(CORNERS)
    require(1<=len(channels)<=4 and len(set(channels))==len(channels) and
            all(name in CORNERS for name in channels),'Choose one through four distinct corner sensors.')
    y=X[:,[CORNERS[key] for key in channels]]
    idx=[labels.index(key) for key in channels]
    a=np.exp(-1/LAG[idx])
    m=y.copy()
    for i in range(1,len(m)):m[i]=a*m[i-1]+(1-a)*y[i]
    return m+BIAS[idx]
