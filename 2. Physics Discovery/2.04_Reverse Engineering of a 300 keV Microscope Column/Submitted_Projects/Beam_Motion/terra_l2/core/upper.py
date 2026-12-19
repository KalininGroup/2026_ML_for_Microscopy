"""Upstream posterior and monitor ablations. Never use an absolute current as a geometry reading."""
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import solve_triangular
from .incident import all_entrance
from .radius_start import radius_start
from .magnet import vec
from .inversion import physical,bounds, MU,SIG,SCALE,mask_for
from .protocol import ROOT,H,NAMES,PARAMS
from .extract import extract
COLS=np.r_[0:12,36:39,51]
WEAK=np.r_[0:8,51]
def monitor(q):
    # X3I arm E uses the fixed L2 state for C1 and C2.
    return np.array([[0.0, 1e-5], [0.0, 1e-5]])

class Upper:
    def __init__(self,folder,data,t0,C0,use_echo=True):
        self.folder=folder;self.data=data
        self.a=t0.copy();self.C=C0
        full=[json.loads(line) for line in (Path(folder)/'trace.jsonl').read_text().splitlines()] if use_echo else []
        self.hs=monitor(full) if use_echo else np.array([[.00275,1.e6],[.00275,1.e6]])
        self.rows=[r for r in data if r['tag'] in ['source','source_echo','width','width2','width2_echo','gun2']]
        self.X=np.array([vec(r) for r in self.rows])
        self.y=np.array([[r['x'],r['y'],r['radius']] for r in self.rows])
        self.se=np.array([[r['err'],r['err'],r['er']] for r in self.rows])
        # A conservative discrepancy term for neglected finite source size, energy spread and fitting.
        self.se[:,:2]=np.hypot(self.se[:,:2],.00025+.0007*np.abs(self.y[:,:2]))
        self.se[:,2]=np.hypot(self.se[:,2],.00019+.0008*self.y[:,2])
        self.se[self.X[:,18]==0,:2]=999.
        # High-angle source aberrations exceed the simple finite quadrature near a caustic.
        # Widen the likelihood independently of any labels.
        strong=self.X[:,18]>1.25
        self.se[strong]=np.hypot(self.se[strong],.001+.003*abs(self.y[strong]))
        tight=self.y[:,2]<.042
        self.se[tight,2]=np.hypot(self.se[tight,2],.0012)
        # Use the current ratios only for their shape across settings, not for a dose scale.
        # Ratios of signals at different excitations. No absolute intensity is used for geometry.
        self.mx0=[r for r in full if r['tag'] in ['dose','source_dose']]
        self.mx=self.mx0+[r for r in full if r['tag']=='source_dose2']
        self.n0=len(self.mx0)
        self.Q=np.array([vec(r) for r in self.mx]) if use_echo else np.empty((0,24))
        self.response=np.sqrt(self.mx[0]['current']/np.array([r['current'] for r in self.mx])) if use_echo else np.empty(0)
        self.W=np.eye(16)
        self.W[-1,-1]=1./np.sqrt(C0[-1,-1])
    def prior(self,t):
        return np.r_[(t-self.a[COLS])@self.W,(physical(self.full(t))[[3,7]]-self.hs[:,0])/self.hs[:,1]]
    def full(self,t):
        out=self.a.copy();out[COLS]=t
        return out
    def prediction(self,t):
        m=all_entrance(physical(self.full(t)),self.Q,0)[:,0]
        return m/m[0]
    def solve_monitor(self,noise=.00004):
        t=self.a[COLS].copy()
        t[[3,7]]=(self.hs[:,0]-MU[[3,7]])/SIG[[3,7]]
        # Only shape ratios of rising settings. An explicit relative modelling floor is applied.
        active=np.r_[0:8,15]
        b=bounds()[COLS][active]
        def fun(x):
            t[active]=x
            m=all_entrance(physical(self.full(t)),self.Q[:self.n0],0)[:,0]
            ratios=m/m[0]
            ref=self.response[1:self.n0]
            return np.r_[(ratios[1:]-ref)/(noise*(1.+ref)),self.prior(t)]
        def jac(x):
            return np.stack([(fun(x+e)-fun(x-e))/.001 for e in np.eye(len(active))*.0005],1)
        starts=[t[active].copy()]
        # A sign reversal at a crossover produces a disconnected solution. Test both sides.
        for i in (-1.6,1.6):
            u=t[active].copy();u[1]=i;starts.append(u)
        best=None
        for u in starts:
            res=least_squares(fun,np.clip(u,-b+1.e-6,b-1.e-6),jac=jac,bounds=(-b,b),max_nfev=26,x_scale='jac',xtol=5.e-7)
            if best is None or res.cost<best.cost:best=res
            if best.cost<25.:break
        t[active]=best.x
        # Refine a shape-only likelihood using the same settings. This tolerance
        # is a simulator modelling floor, never an estimate of detector shot noise.
        for noise in [3.e-6,7.5e-7]:
            best=least_squares(fun,np.clip(t[active],-b+1.e-7,b-1.e-7),jac=jac,bounds=(-b,b),max_nfev=18,x_scale='jac',xtol=3.e-7)
            t[active]=best.x
        return t,best
    def solve(self,mode='ratio',verbose=True):
        st=time.time()
        b=bounds()[COLS]
        if mode=='ratio':
            t,mfit=self.solve_monitor()
            if verbose: print('relative curve cost',mfit.cost,'mode',mode, 'init',np.round(t,4),flush=True)
        else:
            t=self.a[COLS].copy()
            t[[3,7]]=(self.hs[:,0]-MU[[3,7]])/SIG[[3,7]]
        # Keep aperture information as a posterior from the lower block and
        # update the other blocks through it after this solve.
        self.mopt=mode=='ratio'
        self.noise=7.5e-7
        self.dep=mask_for(self.X)[:,COLS]
        self.md=mask_for(self.Q)[:,COLS]
        if self.mopt:self.md[0,-1]=True
        self.stage=mode
        if not self.mopt:
            # Camera-only inference must find the correct side of each beam crossover.
            t=radius_start(self,COLS,verbose=verbose)
        def fun(x):
            curve=(self.prediction(x)[1:]-self.response[1:])/(self.noise*(1.+self.response[1:])) if self.mopt else []
            y=all_entrance(physical(self.full(x)),self.X,4)[:,1:]
            return np.r_[((y-self.y)/self.se).ravel(),curve,self.prior(x)]
        def jac(x):
            step=5e-4
            J=np.zeros((len(self.X),3,len(x)))
            M=np.zeros((len(self.Q)-1 if self.mopt else 0,len(x)))
            K=np.zeros((len(self.prior(x)),len(x)))
            for j,e in enumerate(np.eye(len(x))*step):
                mask=self.dep[:,j]
                a=all_entrance(physical(self.full(x+e)),self.X[mask],4)
                c=all_entrance(physical(self.full(x-e)),self.X[mask],4)
                J[mask,:,j]=(a[:,1:]-c[:,1:])/(2*step*self.se[mask])
                if self.mopt and self.md[:,j].any():
                    M[:,j]=(self.prediction(x+e)[1:]-self.prediction(x-e)[1:])/(2*step*self.noise*(1.+self.response[1:]))
                K[:,j]=(self.prior(x+e)-self.prior(x-e))/(2*step)
            return np.vstack([J.reshape(-1,len(x)),M,K])
        if self.mopt:
            # Fit C3 from the camera and fringe response, leaving the tightly
            # calibrated C1/C2 shape fixed only during this initialization.
            small=np.arange(8,12)
            ix=(self.X[:,18]==0.)&(self.X[:,2]!=0)
            def init3(x):
                t[small]=x
                shape=self.prediction(t)
                f=all_entrance(physical(self.full(t)),self.X[ix],1)
                return np.r_[(f[:,3]-self.y[ix,2])/self.se[ix,2],
                    (shape[self.n0:]-self.response[self.n0:])/(self.noise*(1.+self.response[self.n0:])),x]
            def j3(x):return np.stack([(init3(x+e)-init3(x-e))/.001 for e in np.eye(4)*.0005],1)
            ini3=least_squares(init3,t[small].copy(),jac=j3,bounds=(-b[small],b[small]),max_nfev=18,x_scale='jac')
            t[small]=ini3.x
        self.stages=[]
        def refine(q,quadratic=False):
            item=least_squares(fun,np.clip(q,-b+1.e-7,b-1.e-7),jac=jac,bounds=(-b,b),
                 max_nfev=100 if quadratic else (50 if self.stages else 27),loss='linear' if quadratic else 'soft_l1',f_scale=2.5,
                 x_scale='jac',xtol=1.e-6 if quadratic else 2.e-6)
            self.stages.append(dict(loss='linear' if quadratic else 'soft_l1',nfev=int(item.nfev),
                 cost=float(item.cost),success=bool(item.success),status=str(item.message),
                 max_camera_sigma=float(abs(item.fun[:len(self.X)*3]).max())))
            if verbose: print('refinement',self.stages[-1],flush=True)
            return item
        if self.mopt:
            res=refine(t)
            if (not res.success) or res.cost>100.:
                # When the robust fit suppresses an entire family of informative radii,
                # switch to a quadratic basin-finding pass then restore the original loss.
                other=refine(refine(res.x,True).x)
                if other.cost<res.cost:res=other
        else:
            res=refine(refine(t,True).x)

        self.t=res.x;self.res=res
        self.C1=np.linalg.inv(res.jac.T@res.jac)
        x=self.full(res.x);self.x=x
        if verbose:
            print('upper fit',len(self.rows),mode,'cost',res.cost,'evals',res.nfev,'time',time.time()-st,'s')
            print('hysteresis',self.hs)
            for j,i in enumerate(COLS):
                print('%-37s mu %11.6f sigma %11.6f ratio %.5f'%(NAMES[i],physical(x)[i],SIG[i]*np.sqrt(self.C1[j,j]),np.sqrt(self.C1[j,j])*SIG[i]/SCALE[i]))
            e=res.fun[:len(self.X)*3].reshape(-1,3)
            for j in np.argsort(abs(e).max(1))[::-1][:8]:
                print(self.rows[j]['i'],np.round(e[j],3),np.round(self.y[j],5),np.round(self.se[j]*1e3,4))
        return self.merge()
    def merge(self):
        others=np.setdiff1d(np.arange(52),COLS)
        a=self.C[others,-1]/self.C[-1,-1]
        x=self.x.copy()
        x[others]+=a*(x[-1]-self.a[-1])
        C=self.C.copy()
        C[np.ix_(others,others)]+=np.outer(a,a)*(self.C1[-1,-1]-self.C[-1,-1])
        C[np.ix_(others,COLS)]=np.outer(a,self.C1[-1,:])
        C[np.ix_(COLS,others)]=np.outer(self.C1[-1,:],a)
        C[np.ix_(COLS,COLS)]=self.C1
        return x,C
