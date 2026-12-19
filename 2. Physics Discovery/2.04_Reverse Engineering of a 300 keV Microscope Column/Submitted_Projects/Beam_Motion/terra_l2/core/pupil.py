"""Calibrate the empty beam using the public, all-off design and detector pixel integration."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .inspect_frames import frames,stats
from .protocol import ROOT
from numpy.polynomial.hermite import hermgauss
from scipy.special import xlogy
XD,WD=hermgauss(5);WD=WD/np.sqrt(np.pi)
Z0=656.94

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
def readout(path):
    coeff=np.loadtxt(ROOT/'boundary'/'edge.txt')
    out=[]
    for q,z,w in frames(path):
        if q['i']>10:break
        if q['i']==1:continue
        t,s,c=estimate(q,z,w,coeff[0,1],coeff[0,2])
        dd=0.
        for _ in range(5):dd-=(np.polynomial.polynomial.polyval(dd,coeff[:,0])-t[2])/coeff[1,0]
        out.append([q['i'],t[2],s[2],Z0+dd,abs(s[2]/coeff[1,0]),c,*t[:2],*s[:2]])
    return np.array(out)
