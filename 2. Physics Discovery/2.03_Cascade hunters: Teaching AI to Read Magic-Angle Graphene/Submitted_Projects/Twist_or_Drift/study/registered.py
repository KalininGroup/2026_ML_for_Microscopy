"""A template-free, resolution-matched test for paired survey and zoom maps.

For each relative blur, project out the spectral background. Align unit survey
spectra to the target using an affine gate transform and gate-dependent bias
shift. Normalize after interpolation to avoid favoring grid nodes. A CUDA
search evaluates the full Cartesian product, with a direct CPU verifier.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import queue,concurrent.futures,time
from pairs import axes

def coords(x,v):
    """Integer and fractional parts of interpolation coordinates on given axis."""
    assert v.min()>=x[0]-1.e-8 and v.max()<=x[-1]+1.e-8
    j=np.clip(np.searchsorted(x,v,side='right')-1,0,len(x)-2)
    return j,(v-x[j])/(x[j+1]-x[j])

def convolution(v,sigma):
    d=np.diff(v)
    np.testing.assert_allclose(d,d[0])
    m=gaussian_filter1d(np.eye(len(v)),sigma/d[0],axis=0,mode='reflect')
    np.testing.assert_allclose(m.sum(1),1.)
    return m

class Geometry:
    def __init__(self,field,base=.65,blur=(1.1,1.65,2.2),log=False,degree=1,compact=False):
        X,g=axes('wide');Y,h=axes(field)
        assert field in ('zoom','bias33')
        self.field=field;self.base=base;self.log=log
        self.extra=np.r_[-np.array(blur)[::-1],0.,blur]
        self.zero=int(np.argmin(np.abs(self.extra)))
        self.fx=np.stack([convolution(X,np.hypot(base,max(0.,q))) for q in self.extra])
        self.fy=np.stack([convolution(Y,np.hypot(base,min(0.,q))) for q in self.extra])
        self.ch=np.flatnonzero(h>=-28)
        self.cy=np.flatnonzero(np.abs(Y)<=31.0)
        V=Y[self.cy];Z=h[self.ch];z=Z-Z.mean()
        self.Q=np.linalg.qr(np.vander(V,degree+1,increasing=True))[0]
        self.E=np.arange(-6.5,6.51,.5)
        self.J,self.L=coords(X,V[None,:]+self.E[:,None])
        dgate=np.linspace(-3,3,7 if compact else 25)
        slope=np.linspace(.84,1.16,5 if compact else 17)
        offset=np.linspace(-5.5,5.5,7 if compact else 23)
        tip=np.linspace(-.125,.125,3 if compact else 5)
        self.gates=np.array([(o,r) for o in dgate for r in slope])
        self.energy=np.array([(o,r) for o in offset for r in tip])
        self.G0,self.GV=coords(g,Z.mean()+self.gates[:,0:1]+self.gates[:,1:2]*z[None,:])
        self.E0,self.EV=coords(self.E,self.energy[None,:,0]+self.energy[None,:,1]*z[:,None])
        self.sizes=(len(z),len(g),len(self.E),len(self.gates),len(self.energy))
        self.config=dict(field=field,smoothing=base,extra=self.extra.tolist(),log=log,degree=degree,
                         n_bias=len(V),n_target_gates=len(Z),n_gate_maps=len(self.gates),
                         n_shift_maps=len(self.energy),candidate_count=len(self.extra)*len(self.gates)*len(self.energy))

    def spectra(self,xp,S,T,dtype):
        cast=lambda x:xp.asarray(x,dtype=dtype)
        X=cast(S).transpose(0,2,1)[:,None]@cast(self.fx).transpose(0,2,1)
        Y=cast(T).transpose(0,2,1)[:,None]@cast(self.fy).transpose(0,2,1)
        # Work on the native transmission, or on its logarithm to remove
        # multiplicative response to the order of the fitted polynomial.
        if self.log:
            def stable_log(y):
                return xp.log(xp.maximum(y,xp.maximum(1e-8,y.mean(axis=-1,keepdims=True)*.03)))
            X=stable_log(X);Y=stable_log(Y)
        X=X.reshape(-1,X.shape[2],X.shape[3]); Y=Y.reshape(-1,Y.shape[2],Y.shape[3])
        j=xp.asarray(self.J); alpha=cast(self.L)
        X=X[:,:,j]*(1.-alpha)+X[:,:,j+1]*alpha
        Y=Y[:,xp.asarray(self.ch)][:,:,xp.asarray(self.cy)]
        Q=cast(self.Q)
        def project(s):
            orig=s.shape
            z=xp.ascontiguousarray(s).reshape(-1,s.shape[-1])
            z=z-(z@Q)@Q.T
            z=z/xp.maximum(1.e-12,xp.sqrt((z*z).sum(1,keepdims=True)))
            return xp.ascontiguousarray(z.reshape(orig))
        return project(X),project(Y)

    def reference(self,S,T):
        """Exhaustive double precision CPU search. Directly interpolate vectors."""
        X,Y=self.spectra(np,S,T,np.float64)
        nt,ng,ne,nd,ns=self.sizes
        rows=np.arange(nt)
        E=self.E0.T;v=self.EV.T[:,:,None]
        losses=[]
        for x,y in zip(X,Y):
            vals=[]
            for g,w in zip(self.G0,self.GV):
                u=w[:,None]
                p=(1-u)*((1-v)*x[g,E]+v*x[g,E+1])+u*((1-v)*x[g+1,E]+v*x[g+1,E+1])
                rho=np.einsum('tij,ij->ti',p,y)/np.maximum(1.e-12,np.linalg.norm(p,axis=2))
                vals.append((1-np.clip(rho,0,1)**2).mean(axis=1))
            losses.append(np.array(vals))
        return np.stack(losses).reshape(len(S),len(self.extra),nd,ns)

    def cuda(self,S,T):
        import cupy as cp
        X,Y=self.spectra(cp,S,T,cp.float32)
        nt,ng,ne,nd,ns=self.sizes
        B=len(X)
        R=cp.ascontiguousarray(Y@X.reshape(B,ng*ne,-1).transpose(0,2,1))
        # Local Gram terms at (g,e), (g+1,e), (g,e+1), (g+1,e+1).
        gram=cp.empty((B,ng,ne,4),cp.float32)
        dot=lambda x,y:(x*y).sum(axis=-1)
        gram[:,:,:-1,0]=dot(X[:,:,:-1],X[:,:,1:])
        gram[:,:-1,:,1]=dot(X[:,:-1],X[:,1:])
        gram[:,:-1,:-1,2]=dot(X[:,:-1,:-1],X[:,1:,1:])
        gram[:,:-1,:-1,3]=dot(X[:,:-1,1:],X[:,1:,:-1])
        fun=cp.RawKernel((Path(__file__).parent/'registered.cu').read_text(),'registered')
        out=cp.empty((B,nd,ns),cp.float32)
        params=[cp.asarray(z,dtype=dt,order='C') for z,dt in zip((self.G0,self.GV,self.E0,self.EV),[cp.int32,cp.float32]*2)]
        fun(((ns+127)//128,nd,B),(128,),(R,gram,*params,*map(np.int32,self.sizes),out))
        return out.reshape(len(S),len(self.extra),nd,ns)

    def reduce(self,A,xp):
        """Per-pair score and fitted indices, with ablations at shared resolution and zero shear."""
        B=len(A)
        q=A.reshape(B,-1)
        j=q.argmin(1)
        no_shear=xp.asarray(np.flatnonzero(np.abs(self.energy[:,1])<1.e-7))
        z=xp.stack([q.min(1),A[:,self.zero].min(axis=(1,2)),A[:,:,:,no_shear].min(axis=(1,2,3)),
                    A[:,self.zero][:,:,no_shear].min(axis=(1,2)),j],axis=1)
        z=z if xp is np else xp.asnumpy(z)
        i,u,v=np.unravel_index(z[:,4].astype(int),A.shape[1:])
        return np.column_stack([z[:,:4],self.extra[i],self.gates[u,:],self.energy[v,:]])

COLUMNS=['matched','same_resolution','no_shear','rigid_bias','blur','relative_gate','relative_scale','shift','tip_shear']

def run(S,T,parent,field,devices=(0,1,2,3),batch=8,**opts):
    geo=Geometry(field,**opts)
    t0=time.perf_counter()
    assert len(parent)==len(T) and len(T)>0
    assert min(parent)>=0 and max(parent)<len(S)
    indices=queue.Queue()
    for lo in range(0,len(T),batch):indices.put(slice(lo,min(lo+batch,len(T))))
    result=np.full((len(T),len(COLUMNS)),np.nan)
    def worker(device):
        import cupy as cp
        with cp.cuda.Device(device):
            cp.get_default_memory_pool().set_limit(size=1000*2**20)
            done=cp.cuda.Event(block=True,disable_timing=True)
            sizes=[]
            while True:
                try:i=indices.get_nowait()
                except queue.Empty:break
                A=geo.cuda(S[parent[i]],T[i])
                done.record();done.synchronize()
                result[i]=geo.reduce(A,cp)
                sizes.append(i.stop-i.start)
                del A
            return dict(gpu=device,n=sum(sizes),memory_mib=cp.get_default_memory_pool().total_bytes()/2**20)
    if devices is not None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
            jobs=[pool.submit(worker,k) for k in devices]
            usage=[u.result() for u in jobs]
        assert sum(u['n'] for u in usage)==len(T)
    else:
        usage=None
        while not indices.empty():
            i=indices.get_nowait()
            result[i]=geo.reduce(geo.reference(S[parent[i]],T[i]),np)
    assert np.isfinite(result).all() and (result[:,0]>=0).all() and (result[:,0]<=1.+1.e-6).all()
    return dict(zip(COLUMNS,result.T)),dict(devices=usage,seconds=time.perf_counter()-t0,design=geo.config)
