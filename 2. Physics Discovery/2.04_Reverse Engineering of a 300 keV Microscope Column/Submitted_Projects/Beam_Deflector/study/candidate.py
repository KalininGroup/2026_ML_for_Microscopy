"""Three-property postprocessor for the unmodified L3 full-camera fit.
Uses the public physics and saved camera observables. No simulator import, no labels.
"""
import math,time
import numpy as np
from numpy.polynomial.chebyshev import chebpts1,chebvander2d
from scipy.optimize import least_squares
import gfit as G
import sourcefit as SF
ALL={
    'physics':['none',4.,'auto'],
    'physical_low':['none',2.,'auto'],
    'centroid':['none',2.,'off'],
    'physical_match':['none',.5,'auto'],
    'static':['constant',1.,'auto'],
    'static_match':['constant',.5,'auto'],
    'distance':['distance',.5,'auto'],
    'contrast':['contrast',.5,'auto'],
    'learned_no_current':['local',.5,'off'],
    'learned':['local',.5,'auto'],
}
NAMES=('z_mm','gain_mT_per_unit','rotation_deg')
GUN='gun_deflector'
def readout(frames,doc):
    assert len(frames)==102
    rows=frames[-4:]
    u,I,m=G.records(frames)
    assert u.tolist()==[[.85,1.,3.],[1.,1.,3.],[1.,1.88,3.],[1.16,1.,3.]]
    ref=[next(h for h in frames[72:98] if all(r['control'][k]==h['control'][k] for k in ['c1','s1','c2','s2'])) for r in rows]
    y=np.log([a['meta']['beam_current_A']/b['meta']['beam_current_A'] for a,b in zip(rows,ref)])*1e6
    edge=np.array([max(abs(r['x']),abs(r['y']))+2*r['r']<28.672 if r['pixels'] else False for r in rows])
    full=np.array([r['intensity']/r['meta']['electrons']>.985 for r in rows])
    good=edge&full
    q=SF.vector({e:{k:v[0] for k,v in h.items()} for e,h in doc['estimates'].items()})
    return dict(u=u,m=m,y=y,q=q,r=np.array([r.get('r',0.) for r in rows]),good=good,full=full)
def features(d,mode):
    f=d['y']/1e4
    m=np.where(d['good'],abs(d['m']),0.)/20
    r=np.where(d['good'],d['r'],0.)
    if mode in ('constant','none'):return np.ones((4,1))
    if mode=='contrast':return np.tile([1.,(f[3]-f[0])/.5,(f[2]-f[1])/1.5],(4,1))
    if mode=='distance':return np.column_stack([np.ones(4),m])
    assert mode=='local'
    return np.column_stack([np.ones(4),m,r])
def response_grid(d):
    q=d['q'];u=d['u'];v=G.P.MU+q*G.P.SD
    z,g=np.array([(a,b) for a in 2.5*chebpts1(4) for b in 2.5*chebpts1(7)]).T
    refs=G.P.forward(q,np.asarray([[a,1.,b,1.,0.,0.] for a,b,c in u]),.125)[:,0]**2
    points=[]
    for a,b in zip(z,g):
        gun=G.GUN+np.array([a,b,0.])*G.GSD
        preds=np.array([G.model(v,*gun,row,1e-10) for row in u])
        points.append(np.r_[np.log(refs/preds[:,0])*1e6,preds[:,1],preds[:,2]])
    return np.linalg.solve(chebvander2d(z/2.5,g/2.5,[3,6]),np.asarray(points))
def predict(d,x):
    z,g=x[:2]/2.5
    t=[1.,g]
    for _ in range(5):t.append(2*g*t[-1]-t[-2])
    v=np.outer([1,z,2*z*z-1,4*z*z*z-3*z],t).ravel()
    y=v@d['coeff']
    return y[:4],(y[4:8]+1j*y[8:])
def estimate(d,correction,weight,channel):
    m=d['m']
    ok=d['good']&(abs(m)>.03)
    if not ok.any():raise ArithmeticError('no accepted centroid')
    weights=np.array([.006,.010,.055,.014])*weight
    starts=np.linspace(-2.5,2.5,51)
    key=lambda g:np.sum((abs(predict(d,np.array([0.,g]))[1][ok])-abs(m[ok]))**2)
    x0=[0.,min(starts,key=key)]
    def innovations(v):
        a,b=predict(d,v)
        e=a-d['y']
        c=np.array([(e[0]-e[3])/12,(e[1]-e[2])/6])
        r=(abs(b[ok])-abs(m[ok])-correction[ok])/weights[ok]
        return r,c,(e-e.mean())/6
    def fit(i):
        def residual(v):
            r,c,p=innovations(v)
            return np.r_[r,([] if i==0 else c if i==1 else p),v]
        return least_squares(residual,x0,bounds=(-2.5,2.5),loss='soft_l1',f_scale=2,max_nfev=40)
    first=fit(0)
    r,c,p=innovations(first.x)
    choice=0
    if first.success and channel=='auto' and np.max(abs(c))<=4:
        choice=2 if np.max(abs(p))*6<25 else 1
    result=fit(choice) if choice else first
    b=predict(d,result.x)[1]
    cross=(m[ok]*np.conj(b[ok])).sum()
    rotation=np.clip(np.angle(cross,deg=True)/5.,-2.5,2.5)
    est=np.r_[result.x,rotation]
    cov=np.linalg.inv(result.jac.T@result.jac)
    local=np.r_[np.sqrt(np.diag(cov)),.02]
    if not result.success or not np.all(np.isfinite(est+local)):raise ArithmeticError('fit status or numerical failure')
    return est,local,dict(channel=choice,active=int(np.sum(abs(est)>=2.49999)),steps=int(result.nfev),status=int(result.status))
def forecast(d,betas,name):
    mode,w,ch=ALL[name]
    b=np.sum(features(d,mode)*np.asarray(betas[mode]),axis=1)
    return estimate(d,b,w,ch)
def width(raw,model,name):
    a=np.array(model['calibration'][name])
    # Blend a local curvature estimate with a training-only cross-fitted error scale.
    return np.hypot(raw*a[0],a[1])/np.sqrt(2.)
