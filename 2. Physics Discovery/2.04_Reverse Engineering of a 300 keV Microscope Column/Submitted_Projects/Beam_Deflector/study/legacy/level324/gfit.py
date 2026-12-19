"""Independent off-axis gun-deflection model using the public field shapes."""
from common import *
import paraxial as P
from emtwin.RaySim import _dp_segment
from scipy.optimize import least_squares
from numba import njit
EMPTY=np.empty((0,8))
STEPS=np.array([[.032,.0015,-2366.968821,10],[.038,.0015,2366.968821,10]]+
               [[.15+.05*i,.008,49250.,10.] for i in range(6)])
GUN=np.array([NOM["gun_deflector"][k] for k in ("z_mm","gain_mT_per_unit","rotation_deg")])
GSD=np.array([2.,.01,5.])

@njit(cache=True)
def propagate(initial,end,rounds,multi,tol):
    v=initial.copy()
    _dp_segment(0.,end,v,0.,.001,np.zeros(1),tol,tol*1e-10,tol*1e-8,rounds,4500.,STEPS,multi,EMPTY)
    return v

@njit(cache=True)
def model(v,z,g,r,u,tol):
    # Optical source on axis. Transfer derivative selects rays passing the aperture.
    phi=r*np.pi/180.
    a=u[2]*g*.001
    multi=np.array([[z*.001-.005,z*.001+.005,.002,1.,a*np.cos(phi),-a*np.sin(phi),0.,0.,8.]])
    rounds=np.zeros((2,16))
    rounds[0,0]=v[0]*.001;rounds[0,1]=v[1]*.001;rounds[0,2]=P.B1*u[0]*v[2]*(1.+v[3]);rounds[0,5]=20.
    rounds[1,0]=v[4]*.001;rounds[1,1]=v[5]*.001;rounds[1,2]=P.B2*u[1]*v[6]*(1.+v[7]);rounds[1,5]=20.
    ap=v[-1]*.001
    offset=propagate(np.zeros(4),ap,rounds,multi,tol)
    M=np.empty((2,2))
    eps=3e-6
    for j in range(2):
        v0=np.zeros(4);v0[2+j]=eps
        plus=propagate(v0,ap,rounds,multi,tol)
        minus=propagate(-v0,ap,rounds,multi,tol)
        M[:,j]=(plus[:2]-minus[:2])/(2*eps)
    det=M[0,0]*M[1,1]-M[0,1]*M[1,0]
    v0=np.zeros(4)
    v0[2]=(M[0,1]*offset[1]-M[1,1]*offset[0])/det
    v0[3]=(M[1,0]*offset[0]-M[0,0]*offset[1])/det
    fc=propagate(v0,.8,rounds,multi,tol)
    center=(fc[:2]+.81*fc[2:])*1000.
    return abs(det)*1e6,center[0],center[1],v0[2],v0[3]

def records(frames):
    rows=[r for r in frames if r["control"]["d"]==-1 and r["control"]["a"]!=0]
    controls=np.array([[r["control"][k] for k in ("c1","c2","a")] for r in rows])
    current=np.array([r["meta"]["beam_current_A"]*1e9 for r in rows])
    moments=np.array([complex(r.get("x",np.nan),r.get("y",np.nan)) for r in rows])
    return controls,current,moments

def predict(q,qgun,u,tol=1e-10):
    v=P.MU+q*P.SD
    g=GUN+qgun*GSD
    result=np.array([model(v,*g,row,tol) for row in u])
    coords=np.array([[1.,1.,1.,1.,.12,1.]])
    ref=P.forward(q,coords,.125)[0,0]**2
    return ref/result[:,0],result[:,1]+1j*result[:,2],result[:,3:]


def fit(frames,q,verbose=False):
    u,I,t=records(frames)
    good=np.array([r["intensity"]/r["meta"]["electrons"]>.985 for r in frames
                   if r["control"]["d"]==-1 and r["control"]["a"]!=0])
    good&=np.isfinite(t)&(abs(t)>.03)&(abs(t)<24.5)&(abs(u[:,2])>=.8)
    u=u[good];t=t[good]
    if not len(t):return dict(gun_deflector=prior()["gun_deflector"]),np.nan
    uncertainty=np.hypot(.003,abs(t)*.008)
    def simulate(z):
        r=predict(q,np.array([z[0],z[1],0.]),u)[1]
        return r*np.exp(1j*np.deg2rad(z[2]*5))
    def f(z):
        err=(simulate(z)-t)/uncertainty
        return np.r_[err.real,err.imag,z]
    def jac(z):
        offsets=np.diag([.02,.005,.01])
        return np.column_stack([(f(z+e)-f(z-e))/(2*e.max()) for e in offsets])
    expected=simulate(np.zeros(3))
    v=t/expected
    x=np.clip(np.array([0.,(np.median(abs(v))**(1/3)-1.)*10,np.rad2deg(np.angle(np.mean(v/abs(v))))/5.]),-2.3,2.3)
    if verbose:print("start",x,"differences",f(x))
    fit=least_squares(f,x,jac=jac,bounds=(-2.5,2.5),max_nfev=12,ftol=1e-4)
    std=GSD*np.sqrt(np.diag(np.linalg.inv(fit.jac.T@fit.jac)))
    e={"gun_deflector":{k:[v,s] for k,v,s in zip(("z_mm","gain_mT_per_unit","rotation_deg"),GUN+GSD*fit.x,std)}}
    return e,float(np.sqrt(np.mean(fit.fun**2)))

