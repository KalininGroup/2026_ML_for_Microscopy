"""Streaming image observables. Process exactly one newly charged frame at a time."""
import numpy as np
from scipy.optimize import least_squares
from numpy.polynomial.hermite import hermgauss
from scipy.special import xlogy
from .protocol import D

def stats(z,w):
    n=sum(w) if len(w)<5 else w.sum()
    if n==0:return 0j,0.
    mean=w@z/n
    return mean,np.sqrt(2*(w@abs(z-mean)**2)/n)

def bragg(z,w):
    # Four symmetric satellites and central unscattered beam. Radial two-means,
    # followed by a circular 4-fold orientation. Never infer spot spacing from dose.
    r=abs(z)
    if not len(r) or r.max()==0:return None
    t=.50*r.max()
    for _ in range(8):
        sel=r>t
        if not sel.any() or sel.all():return None
        t=.5*(np.average(r[sel],weights=w[sel])+np.average(r[~sel],weights=w[~sel]))
    if not .18<w[sel].sum()/w.sum()<.32:return None
    outer=z[sel];wo=w[sel]
    th=.25*np.angle(np.sum((outer/abs(outer))**4*wo))
    bins=np.round((np.angle(outer)-th)*2/np.pi).astype(int)%4
    obs=[];width=[];n=[]
    for j in range(4):
        mask=bins==j
        if wo[mask].sum()<.12*wo.sum():return None
        a,b=stats(outer[mask],wo[mask])
        obs.append(a*1j**(-j));width.append(b);n.append(wo[mask].sum())
    center=np.mean(obs);rr=np.mean(width)
    if rr>.34*abs(center):return None
    se=max(rr/(2*np.sqrt(wo.sum())),np.std(obs)/3.)
    return center,rr,se,wo.sum()


def measure(q,z,w):
    q=q.copy()
    if q['tag'] in ('dose','source_dose','source_dose2','h_reference','h_echo'):return None
    if w.sum()<200:return None
    pitch=q['px']*1.e3
    if q['specimen']:
        ans=bragg(z,w)
        if ans is None:return None
        m,r,err,n=ans
        err=np.hypot(err,.00055+.00055*abs(m))
        if r<1.3*pitch:err=np.hypot(err,pitch*.24)
        er=999.
    else:
        if max(abs(z.real).max(),abs(z.imag).max())>=28.672-pitch or w.sum()<.965*q['electrons']:return None
        m,r=stats(z,w)
        n=w.sum()
        if abs(n-int(q['electrons']))>.01 and n>8200:
            # Direct ray fallback scales a capped sample. Conservative variance.
            n=1./(1./8192.+1./n)
        r=np.sqrt(max(0.,r*r-pitch**2/3.))
        s0=max(.2,r/pitch)
        quant=.038*pitch/s0**1.5
        if r<1.2*pitch:quant=max(quant,.09*pitch)
        if r<.6*pitch:quant=.34*pitch
        err=np.sqrt((r*r/4+pitch**2/12)/n+quant**2+(.000055+abs(m)*.00011)**2)
        er=np.sqrt((.32*r)**2/n+(1.7*quant)**2+(.00014+.0015*r)**2)
        if r<1.2*pitch:er=max(er,.5*pitch)
    q.update(x=float(m.real),y=float(m.imag),radius=float(r),err=float(err),er=float(er),eff=float(n))
    return q

XD, WD = hermgauss(5)
WD = WD / np.sqrt(np.pi)
EDGE = np.array([[113.10890409689053,0.49791383983855436,1.0199870050439654],[-0.2661125047725419,-0.0011547780884267032,-0.0070737002757112425],[0.0006315324652298215,0.000002680746725736283,0.000032782577577428503],[-0.0000015178595417544812,-6.745677714288127e-9,-1.298876420975827e-7]])
Z0 = 656.94
# Mean and minimum scatter of X3I's fixed nominal calibration, in mm.
BIAS = -0.4639637156024377
BIAS_FLOOR = .055

def quadrant(x,y,r):
    X=np.minimum(abs(x),r);Y=np.minimum(abs(y),r)
    stop=np.minimum(np.sqrt(np.maximum(0,r*r-Y*Y)),X)
    def h(t):return .5*(t*np.sqrt(np.maximum(0,r*r-t*t))+r*r*np.arcsin(t/r))
    return (stop*Y+h(X)-h(stop))*np.sign(x*y)
def probability(xg,yg,rr):
    q=quadrant(xg,yg,rr)
    return np.maximum(0,np.diff(np.diff(q,axis=0),axis=1))/(np.pi*rr*rr)
def estimate(q,z,w,blur=.10,cubic=.0):
    center=stats(z,w)[0]*1000.
    z=z*1000.;px=q['px']*1.e6
    x0=np.floor(center.real/px)*px;y0=np.floor(center.imag/px)*px
    x,y=np.meshgrid(np.arange(-10,12)*px+x0,np.arange(-10,12)*px+y0,indexing='ij')
    H=np.zeros((21,21));i,j=np.floor((z.real-x0)/px).astype(int)+10,np.floor((z.imag-y0)/px).astype(int)+10
    if (i.min()<0 or j.min()<0 or i.max()>=21 or j.max()>=21):
        raise ValueError("edge window exceeded")
    H[i,j]=w
    rr=np.full((1,1,5),np.sqrt(2.)*blur)*XD[None,None,:]
    def f(t):
        u,v,a=t
        xx=x-u;yy=y-v
        p=probability(xx[:,:,None],yy[:,:,None],a+rr)@WD
        if cubic:
            r2=((xx[:-1,:-1]+.5*px)**2+(yy[:-1,:-1]+.5*px)**2)
            p*=1.+(2.*cubic/a)*(1.-2*np.minimum(1.,r2/a**2))
        mu=H.sum()*p/p.sum()+1.e-9
        r=2*(mu-H+xlogy(H,H/mu))
        return (np.sign(mu-H)*np.sqrt(np.maximum(r,0))).ravel()
    opt=least_squares(f,[center.real,center.imag,112.77],jac='3-point',xtol=1.e-10,max_nfev=30,diff_step=1.e-7)
    vv=np.linalg.inv(opt.jac.T@opt.jac)
    return opt.x,np.sqrt(np.diag(vv)),opt.cost

def edge_one(q,z,w):
    t,sd,_ = estimate(q,z,w,EDGE[0,1],EDGE[0,2])
    dd = 0.
    for _ in range(5):
        dd -= (np.polynomial.polynomial.polyval(dd,EDGE[:,0])-t[2])/EDGE[1,0]
    se = abs(sd[2]/EDGE[1,0])
    if q["counts"] != int(q["electrons"]):
        se *= np.sqrt(2.)
    if not (np.isfinite(dd) and np.isfinite(se) and se>0):
        raise ValueError("invalid fitted edge")
    return (Z0+float(dd),float(se))


def edge_summary(edges):
    if len(edges) != 9:
        return None
    z,sd = np.array(edges).T
    wt = sd**-2
    mid = np.average(z,weights=wt)
    sc = max(1.,np.sqrt(wt@((z-mid)**2)/(len(z)-1)))
    return float(mid-BIAS),float(np.hypot(sc/np.sqrt(wt.sum()),BIAS_FLOOR))


def observe(q,shot):
    frame=shot["image"]
    side=frame.shape[1]
    ix=np.flatnonzero(frame)
    w=frame.ravel()[ix].astype(float)
    q.update(px=float(shot["pixel_size_m"]),current=float(shot["beam_current_A"]),
             electrons=float(shot["electrons"]),counts=int(w.sum()))
    if q["tag"] in ("dose","source_dose","source_dose2","h_reference","h_echo"):
        return None,None
    x=(ix%side+.5-.5*side)*q["px"]*1e3
    y=(.5*side-.5-ix//side)*q["px"]*1e3
    z=x+1j*y
    row=measure(q,z,w)
    edge=None
    if row is not None and q["tag"] in ("empty","direct"):
        try:
            edge=edge_one(q,z,w)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError):
            pass
    return row,edge


def first_angles(rows,base):
    """Early fallback only. All lenses off, opposed X kicks, translation cancels."""
    import copy
    result=copy.deepcopy(base)
    qualified=0
    for j,name in enumerate(D[1:],1):
        rr=[r for r in rows if r["tag"]=="direct" and r["dipole"][j][0]]
        if len(rr)!=2 or not (rr[0]["dipole"][j][0]>0>rr[1]["dipole"][j][0]):
            continue
        if any(any(r["lens"]) or r["specimen"] or any(y for x,y in r["dipole"]) for r in rr):
            continue
        d=complex(rr[0]["x"]-rr[1]["x"], rr[0]["y"]-rr[1]["y"])
        # Two independent bin-location bounds per coordinate and two observed noise terms.
        delta=1e3*np.sqrt(.5)*(rr[0]["px"]+rr[1]["px"])
        delta+=3*np.hypot(rr[0]["err"],rr[1]["err"])
        if abs(d)<=delta:
            continue
        angle=float(np.rad2deg(np.angle(d)))
        width=float(np.rad2deg(np.arcsin(delta/abs(d))))
        if abs(angle)<=12.5 and 0<width<5.:
            # The conservative angle envelope is used as a working scale.
            result[name]["rotation_deg"]=[angle,width]
            qualified+=1
    return result,qualified
