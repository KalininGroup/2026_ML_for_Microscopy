"""Match spectral shapes without labels. All offsets are in mV and drift in mV per filling."""
import itertools
import numpy as np
from scipy.ndimage import gaussian_filter1d
from cascade_hunters.io import theory_index,load_theory

def shapes(x,energy):
    # Log column gains become constants. Project out a linear log-transmission slope.
    x=np.log(np.maximum(x,0.015*np.maximum(x.mean(-1,keepdims=True),1e-10)))
    x=x-x.mean(-1,keepdims=True)
    return (x-(x@energy)[...,None]*(energy/(energy@energy))).astype('f')

def sample(rows,bias,e):
    step=np.diff(bias).mean()
    assert np.max(np.abs(np.diff(bias)-step))<1e-4
    idx=(e-bias[0])/step
    assert idx.min()>=0 and idx.max()<len(bias)-1
    j=idx.astype(int)
    a=np.arange(len(rows))[:,None]
    return rows[a,j]+(idx-j)*(rows[a,j+1]-rows[a,j])

def mse_table(obs,theory):
    # Squared distance for every gate and nearby theory filling.
    m,n,d=theory.shape
    dot=(theory.reshape(-1,d)@obs.reshape(-1,d).T).reshape(m,n,*obs.shape[:-1])
    return ((theory**2).sum(-1)[:,:,None,None]+(obs**2).sum(-1)-2*dot)/d

class Matcher:
    def __init__(self,mode,limit=56):
        assert mode in ('full','fixed')
        self.mode=mode
        self.names=sorted(r['name'] for r in theory_index())
        self.e=np.arange(-limit,limit+.1,2.)
        self.q=np.arange(-40,41)*.1
        self.smooth=1.1
        self.widths=[0.,.7,1.4,2.1,2.8,3.5]
        self.mix=[0.,.08,.16,.24,.3,.3]
        # Resolution covers thermal, lock-in and instrumental broadening.
        # The tip mixing grid follows the relative scales of the public generator.
        self.bank=np.empty((len(self.widths),len(self.names),len(self.q),len(self.e)),dtype='f')
        maxima=[]
        for j,k in enumerate(self.names):
            c=load_theory(k)
            maxima.append(c.nu[-1])
            ix=np.abs(self.q[:,None]-c.nu).argmin(1)
            use=np.abs(c.w)<=limit+24
            w=c.w[use]
            step=w[1]-w[0]
            I=np.rint((self.e-w[0])/step).astype(int)
            np.testing.assert_allclose(w[I],self.e)
            for h,(width,r) in enumerate(zip(self.widths,self.mix)):
                z=c.Af[:,use]+r*c.Ac[:,use]
                t=gaussian_filter1d(z,np.hypot(self.smooth,width)/step,axis=1)[:,I]
                self.bank[h,j]=shapes(t,self.e)[ix]
        self.maxima=np.array(maxima)

    def predict(self,M,g,bias):
        assert np.all(np.diff(g)>0)
        obs=gaussian_filter1d(M.T,self.smooth/np.diff(bias).mean(),axis=1)
        # Clipping to theory support constrains the lever arm. Allow up to
        # several filling steps of local deviation under the quadratic gate law.
        dg=np.median(np.diff(g))
        u=2*(g-g.mean())/(np.ptp(g)+dg)
        expected=self.maxima[:,None]*u
        return self.match(obs,bias,expected,g/9.5)

    def match(self,obs,bias,expected,nominal):
        delta=self.q[None,:,None]-expected[:,None,:]
        penalty=(.12*delta**2+3*np.maximum(abs(delta)-.32,0)**2).astype('f')
        penalty[np.broadcast_to(abs(self.q)[None,:,None]>self.maxima[:,None,None]+1e-6,penalty.shape)]=1e5
        shifts=np.array(list(itertools.product(np.arange(-1.5,1.51,.75),np.arange(-1.5,1.51,.5))))
        if self.mode=='fixed':shifts=shifts*0
        # Evaluate the same candidate and shift budget in the zero-drift ablation.
        def shifted(shifts,cols):
            E=self.e+shifts[:,0,None,None]+shifts[:,1,None,None]*nominal[cols,None]
            return shapes(sample(obs[cols],bias,E),self.e)
        cols=slice(0,None,3)
        x=shifted(shifts,cols)
        def losses(x,h,idx,cols):
            d=mse_table(x,self.bank[h,idx])+penalty[idx,:,None,cols]
            return d.min(1).mean(-1)
        grid=np.stack([losses(x,h,slice(None),cols) for h in range(len(self.widths))],axis=1)
        coarse=grid.min((1,2))
        shortlist=np.argsort(coarse)[:8]
        residuals={}
        fits={}
        for j in shortlist:
            h,s=np.unravel_index(grid[j].argmin(),grid[j].shape)
            shift=shifts[s]
            last=None
            for scale in [1.,.4,.15]:
                trial=shift+np.array(list(itertools.product([-.375,0,.375],[-.25,0,.25])))*scale
                trial=np.clip(trial,[-1.7,-1.55],[1.7,1.55])
                if self.mode=='fixed':trial*=0
                x=shifted(trial,slice(None))
                options=list(range(max(h-1,0),min(h+2,len(self.widths))))
                costs=np.array([losses(x,k,slice(j,j+1),slice(None))[0] for k in options])
                a,b=np.unravel_index(costs.argmin(),costs.shape)
                h=options[a]
                shift=trial[b]
                last=float(costs[a,b])
            k=self.names[j]
            residuals[k]=last
            fits[k]=dict(offset=float(shift[0]),drift=float(shift[1]),width=self.widths[h],mix=self.mix[h])
        best=min(residuals,key=residuals.get)
        return best,dict(loss=residuals,fit=fits,coarse=dict(zip(self.names,coarse.tolist())))
