"""Joint posterior inversion of the deflector and diffraction response.
Each requested row uses its own branch, calibrated exposure and beam aperture.
"""
import math,time,numpy as np
from scipy.optimize import least_squares
from .magnet import prior,many,vec
from .protocol import PARAMS,NAMES,ROOT,H,save
from .extract import extract
from pathlib import Path
MU,SIG,SCALE=prior()
def mask_for(X):
    dep=np.zeros((len(X),52),bool)
    for i in range(9):dep[:,4*i:4*i+4]=X[:,i,None]!=0
    for j in range(5):dep[:,36+3*j:39+3*j]=X[:,18+j,None]!=0
    dep[:,-1]=True
    return dep

def bounds():
    t=2.5*np.ones(52)
    t[3:36:4]=np.sqrt(3)
    return t
def physical(t):return MU+t*SIG
def design_matrix(rows):
    X=np.array([vec(r) for r in rows])
    y=np.array([[r['x'],r['y'],r['radius']] for r in rows])
    se=np.array([[r['err'],r['err'],r['er']] for r in rows])
    return X,y,se

class Fit:
    def __init__(self,rows,nr=4,loss='linear',bootstrap=False):
        self.rows=rows
        self.X,self.y,self.se=design_matrix(rows)
        self.dep=mask_for(self.X)
        self.nr=nr;self.loss=loss
        self.cols=np.flatnonzero(self.dep.any(0))
        self.np=len(self.cols)
        self.p0=np.zeros(52)
        self.bootstrap=bootstrap
        if bootstrap:
            mm=np.hypot(*self.y[:,:2].T)
            self.se[:,:2]=np.maximum(self.se[:,:2],.001+mm[:,None]*.003)
            self.se[:,2]=np.maximum(self.se[:,2],.002+self.y[:,2]*.009)
    def fill(self,t):
        p=self.p0.copy();p[self.cols]=t
        return p
    def predict(self,t):
        return many(physical(self.fill(t)),self.X,self.nr)
    def align(self,t0):
        # Decode only after direct images have given an approximate phase estimate.
        yhat=self.predict(t0[self.cols])
        c=yhat[:,0]+1j*yhat[:,1];a=self.y[:,0]+1j*self.y[:,1]
        for j,r in enumerate(self.rows):
            if not r['specimen']: continue
            w=a[j]*1j**round(np.angle(c[j]/a[j])*2/np.pi)
            self.y[j,:2]=[w.real,w.imag]
    def f(self,t):return np.r_[((self.predict(t)-self.y)/self.se).ravel(),t]
    def jac(self,t):
        p=self.fill(t)
        deriv=np.empty((len(self.X),3,self.np))
        deriv[:]=0.
        step=1.e-3
        for j,i in enumerate(self.cols):
            mask=self.dep[:,i]
            s=self.X[mask]
            pn=p.copy();pn[i]+=step
            pp=p.copy();pp[i]-=step
            diff=many(physical(pn),s,self.nr)-many(physical(pp),s,self.nr)
            deriv[mask,:,j]=diff/(2*step*self.se[mask])
        return np.vstack([deriv.reshape(-1,self.np),np.eye(self.np)])
    def solve(self,t0,max_nfev=28,verbose=1):
        self.p0=t0.copy()
        self.align(t0)
        b=bounds()[self.cols]
        t=time.monotonic()
        result=least_squares(self.f,np.clip(t0[self.cols],-b+1.e-7,b-1.e-7),jac=self.jac,bounds=(-b,b),x_scale='jac',max_nfev=max_nfev,
                             ftol=5.e-7,xtol=1.e-6,loss=self.loss,f_scale=2.5,verbose=0)
        self.res=result
        x=self.fill(result.x)
        J=result.jac
        self.post=np.eye(52)
        self.post[np.ix_(self.cols,self.cols)]=np.linalg.inv(J.T@J)
        self.residual=result.fun[:-self.np].reshape(-1,3)
        if verbose:print('fit',len(self.rows),'exposures',self.np,'parameters',result.message,'iter',result.nfev,'sec',round(time.monotonic()-t,2),'rms',np.round(np.sqrt(np.mean(self.residual**2,0)),3),'cost',round(result.cost,2),flush=True)
        return x
    def diagnostics(self,t):
        for i in self.cols:
            print('%-40s mean %10.5f sd %10.6f t %6.2f ratio %.4f'%(NAMES[i],physical(t)[i],SIG[i]*np.sqrt(self.post[i,i]),t[i],SIG[i]*np.sqrt(self.post[i,i])/SCALE[i]))
        fetch=np.argsort(np.max(np.abs(self.residual),1))[::-1]
        for i in fetch[:16]:
            r=self.rows[i]
            print('%3d %-12s'%(r['i'],r['tag']),np.round(self.residual[i],2),'obs',np.round(self.y[i],4),'se',np.round(1e3*self.se[i],3))

def lower(data):
    return [r for r in data if r['tag'] in ('direct','empty','au','mini','projection','echo','coupled','objective','null','proj2','echo2','dual','mini2')]
def fit(data,detail=False):
    rows=lower(data)
    init=[r for r in rows if not r['specimen'] and r['tag'] not in ('coupled','dual')]
    pre=Fit(init,4,'linear',True)
    t=pre.solve(np.zeros(52))
    if detail:pre.diagnostics(t)
    joint=Fit(rows,4,'soft_l1')
    t=joint.solve(t)
    if detail:joint.diagnostics(t)
    return t,joint
