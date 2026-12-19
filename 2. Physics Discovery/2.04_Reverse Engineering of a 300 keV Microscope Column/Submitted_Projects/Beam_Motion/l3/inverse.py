"""Team inversion on in-memory scout features, in the numerical worker only."""
import time
import numpy as np
from scipy.optimize import least_squares
from .protocol import PARAMS, NAMES, Z, LW, G, H, DG, DR, prior
from .transport import configure, many, all_entrance, vec


def lower_bound(cols):
    # Nonnegative hysteresis, using the published scale and 2.5-sigma cap.
    return np.where((np.asarray(cols)<36)&(np.asarray(cols)%4==3),0.,-2.5)


def mask_for(X):
    dep=np.zeros((len(X),52),bool)
    for i in range(9):dep[:,4*i:4*i+4]=X[:,i,None]!=0
    for j in range(5):dep[:,36+3*j:39+3*j]=X[:,18+j,None]!=0
    dep[:,-1]=True
    return dep

def bounds():
    t=2.5*np.ones(52)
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
    def solve(self,t0,max_nfev=28,verbose=False):
        self.p0=t0.copy()
        self.align(t0)
        b=bounds()[self.cols]
        t=time.monotonic()
        lb=lower_bound(self.cols)
        result=least_squares(self.f,np.clip(t0[self.cols],lb+1.e-7,b-1.e-7),jac=self.jac,bounds=(lb,b),x_scale='jac',max_nfev=max_nfev,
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
    t0=np.zeros(52);t0[3:36:4]=1.25
    t=pre.solve(t0)
    if detail:pre.diagnostics(t)
    joint=Fit(rows,4,'soft_l1')
    t=joint.solve(t)
    if detail:joint.diagnostics(t)
    return t,joint

COLS=np.r_[0:12,36:39,51]
WEAK=np.r_[0:8,51]
def monitor(q):
    # Geometric mean units cancel. The unknown gain of the monitor cancels entirely.
    out=[]
    hs=[r for r in q if r['tag'] in ('h_reference','h_echo')]
    for j in range(2):
        a,b,c,e=hs[j*4:j*4+4]
        assert a['lens'][j]<b['lens'][j]==e['lens'][j]<c['lens'][j]
        assert e['branch'][j]==-1 and b['branch'][j]==1
        assert all(b['branch'][k]==e['branch'][k] for k in range(9) if k!=j)
        x=np.array([a['lens'][j],1.,c['lens'][j]])-1.
        y=np.sqrt(b['current']/np.array([a['current'],b['current'],c['current']]))-1.
        d=np.sqrt(b['current']/e['current'])-1.
        aa,bb,cc=np.polyfit(x,y,2)
        dx=d/bb
        linear=-dx/(2.+dx)
        for _ in range(4): dx-=(dx*dx*aa+dx*bb+cc-d)/(2.*aa*dx+bb)
        h=-dx/(2.+dx)
        if not 0.<h<.0051 or abs(dx)>.013 or min(abs(y[[0,2]]))<.00001:
            h=0.;err=.002
        else:err=max(2.5e-6,abs(linear-h)*.18,1.e-7/abs(bb))
        out.append([float(h),float(err)])
    return np.array(out)
class Upper:
    def __init__(self,full,data,t0,C0):
        self.data=data
        self.a=t0.copy();self.C=C0
        self.hs=monitor(full) 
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
        self.Q=np.array([vec(r) for r in self.mx]) 
        self.response=np.sqrt(self.mx[0]['current']/np.array([r['current'] for r in self.mx])) 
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
            res=least_squares(fun,np.clip(u,lower_bound(COLS[active])+1.e-6,b-1.e-6),jac=jac,bounds=(lower_bound(COLS[active]),b),max_nfev=26,x_scale='jac',xtol=5.e-7)
            if best is None or res.cost<best.cost:best=res
            if best.cost<25.:break
        t[active]=best.x
        # Refine a shape-only likelihood using the same settings. This tolerance
        # is a simulator modelling floor, never an estimate of detector shot noise.
        for noise in [3.e-6,7.5e-7]:
            best=least_squares(fun,np.clip(t[active],lower_bound(COLS[active])+1.e-7,b-1.e-7),jac=jac,bounds=(lower_bound(COLS[active]),b),max_nfev=18,x_scale='jac',xtol=3.e-7)
            t[active]=best.x
        return t,best
    def solve(self,verbose=False):
        b=bounds()[COLS]
        t,mfit=self.solve_monitor()
        self.mopt=True
        self.noise=7.5e-7
        self.dep=mask_for(self.X)[:,COLS]
        self.md=mask_for(self.Q)[:,COLS]
        if self.mopt:self.md[0,-1]=True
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
            ini3=least_squares(init3,np.clip(t[small].copy(),lower_bound(COLS[small])+1.e-7,b[small]-1.e-7),jac=j3,bounds=(lower_bound(COLS[small]),b[small]),max_nfev=18,x_scale='jac')
            t[small]=ini3.x
        self.stages=[]
        def refine(q,quadratic=False):
            item=least_squares(fun,np.clip(q,lower_bound(COLS)+1.e-7,b-1.e-7),jac=jac,bounds=(lower_bound(COLS),b),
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

def report(t,C):
    if len(t)!=52 or not np.linalg.eigvalsh(C).min()>0:
        raise ValueError("invalid fitted covariance")
    # One-sigma floor for finite-emittance model errors and local normal approximation.
    # Expressed as fractions of each official scale, separate from current readback.
    floor={Z:.008,LW:.0025,G:.006,H:.020,DG:.0015,DR:.001}
    floors=np.array([floor[k] for n,k in PARAMS])
    floors[[3,7]]=.002
    floors[36]=.05
    floors[15]=.04
    floors[8]=.035
    floors[29]=.005
    floors[33]=.005
    s=np.hypot(SIG*np.sqrt(np.diag(C))*1.12,floors*SCALE)
    s=np.minimum(s,SIG)
    means=physical(t)
    est={}
    for j,(name,key) in enumerate(PARAMS):
        est.setdefault(name,{})[key]=[float(means[j]),float(s[j])]
    return est


def cut(t,C,data,obs):
    if obs is None:
        return t,C,False
    raw=[r for r in lower(data) if r['tag'] in ('empty','direct')]
    if sorted(r['i'] for r in raw)!=list(range(2,11)):return t,C,False
    d=Fit(raw)
    J=np.zeros((len(raw),52))
    J[:,d.cols]=d.jac(t[d.cols])[:-d.np][2::3]
    r=d.f(t[d.cols])[:-d.np][2::3]
    w=(1.+(r/2.5)**2)**(-.5)
    precision=np.linalg.inv(C)-(J.T*w**3)@J
    precision=.5*(precision+precision.T)
    if np.linalg.eigvalsh(precision).min()<=0:return t,C,False
    b=J.T@(w*r)
    partial=np.linalg.inv(precision);partial=.5*(partial+partial.T)
    x=t+partial@b
    # Profile precision for a separate measured aperture height, in nominal prior units.
    shift=obs[0]-physical(x)[-1]
    var=SIG[-1]**2*partial[-1,-1]+obs[1]**2
    gain=partial[:,-1]*SIG[-1]/var
    v=x+gain*shift
    posterior=partial-np.outer(gain,gain)*var
    posterior=.5*(posterior+posterior.T)
    if abs(shift)/np.sqrt(var)>5:
        # Outside a useful local linearization, abstain rather than stretching the posterior.
        return t,C,False

    other=np.setdiff1d(np.arange(52),COLS)
    merged=t.copy()
    merged[COLS]=v[COLS]
    cov=C.copy()
    cov[np.ix_(COLS,COLS)]=posterior[np.ix_(COLS,COLS)]
    cov[np.ix_(COLS,other)]=0.
    cov[np.ix_(other,COLS)]=0.
    return merged,cov,True


def protected_lower(data):
    a,first=fit(data)
    if first.res.success and first.res.cost<=2*len(first.rows):
        return a,first
    for limit in (.51,2.):
        subset=[q for q in first.rows if 0<q["lens"][4]<=limit]
        if not subset:
            return a,first
        step=Fit(subset,4,"linear")
        step.cols=np.arange(16,20)
        step.np=len(step.cols)
        a0=step.solve(a if limit==.51 else a0,max_nfev=38)
    alt=Fit(first.rows,4,"soft_l1")
    improved=alt.solve(a0,max_nfev=54)
    if alt.res.cost<first.res.cost:
        return improved,alt
    return a,first


def solve(nominal,full,data,edge,pin,send):
    global MU,SIG,SCALE
    configure(nominal)
    MU,SIG,SCALE=prior(nominal)
    if pin:
        for j,key in enumerate((Z,LW,G),8):
            MU[j],SIG[j]=pin[key]
    if len(full)!=289 or len(lower(data))<50:
        raise ValueError("incomplete design or downstream support")
    a,joint=protected_lower(data)
    if not np.isfinite(joint.res.cost):
        raise ArithmeticError("nonfinite lower cost")
    if pin is None:
        partial=report(a,joint.post)
        for i in COLS:
            if i!=51:
                n,k=PARAMS[i]
                partial[n][k]=[float(MU[i]),float(SCALE[i])]
        send(("partial","lower",partial,dict(rows=len(joint.rows),cost=float(joint.res.cost))))
    upper=Upper(full,data,a,joint.post)
    if len(upper.rows)<10 or len(upper.mx)!=28:
        raise ValueError("upstream fit lacks support")
    t,C=upper.solve()
    est=report(t,C)
    if pin is None:
        send(("partial","ratio",est,dict(rows=len(upper.rows),cost=float(upper.res.cost))))
    try:
        t,C,used=cut(t,C,data,edge)
        ans=report(t,C)
    except (FloatingPointError,ArithmeticError,ValueError,np.linalg.LinAlgError):
        ans,used=est,False
    return ans,dict(lower_rows=len(joint.rows),upper_rows=len(upper.rows),edge=used,
                    lower_cost=float(joint.res.cost),upper_cost=float(upper.res.cost),
                    converged=bool(joint.res.success and upper.res.success))
