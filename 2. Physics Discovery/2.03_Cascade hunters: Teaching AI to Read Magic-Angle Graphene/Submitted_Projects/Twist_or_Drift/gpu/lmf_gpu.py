"""Optional CUDA backend for exactly the scalar-Hartree LMF model of tbg-ipt.

Keep the upstream DMFT iteration, impurity solver, convergence criteria and
secant stepper unchanged. Specialize only the local lattice quantities they ask
for. Fail on any unrecognized Hamiltonian or non-LMF request.
"""
from pathlib import Path
import numpy as np
import cupy as cp
from functools import lru_cache
import thf,lattice,dmft_ipt
from lattice import Lattice as Reference
from dmft_ipt import find_mu as reference_find_mu

ORDER=np.array([[0,1,4,5,8,9],[2,3,6,7,10,11]])
THREADS=128

@lru_cache(maxsize=4)
def kernels(device):
    src=(Path(__file__).parent/'resolvent.cu').read_text()
    mod=cp.RawModule(code=src,options=('--std=c++14',))
    return mod.get_function('filling'),mod.get_function('local_matrices')

def check_model():
    if thf.TERMS!=frozenset(['lmf']) or thf.T0!=0.0:
        raise ValueError('The CUDA backend supports only IPT_TERMS=lmf and zero T0.')

def extract(H):
    blocks=np.zeros_like(H)
    parts=[]
    for ix in ORDER:
        h=H[:,ix][:,:,ix]
        d=h[:,0,2];a=h[:,0,5];g=h[:,0,4].real;m=h[:,2,3].real
        c=np.zeros_like(h)
        c[:,0,2]=d;c[:,1,3]=d.conj();c[:,2,3]=m
        c[:,0,4]=g;c[:,1,5]=g;c[:,0,5]=a;c[:,1,4]=a.conj()
        blocks[:,ix[:,None],ix[None,:]]=c+c.conj().transpose(0,2,1)
        parts.append(np.stack([d.real,d.imag,a.real,a.imag,g,m],axis=-1))
    if not np.allclose(blocks,H,atol=2e-12,rtol=0):raise ValueError('Hamiltonian outside the verified block form.')
    return np.ascontiguousarray(np.stack(parts,axis=1).reshape(-1,6),dtype=np.float64)

class FastLattice(Reference):
    """The k-integrated observables used by the symmetric LMF iteration only."""
    def __init__(self,*args,**kw):
        check_model()
        super().__init__(*args,**kw)
        self.nw=len(self.w)
        self.nv=len(self.ks)*2
        self.nblocks=(self.nw+THREADS-1)//THREADS
        self.grid=(self.nblocks,self.nv)
        self.p=cp.asarray(extract(self.H0k))
        self.wts=cp.asarray(np.repeat(self.wk,2),dtype=cp.float64)
        self.fd=cp.asarray(self.f*self.dw,dtype=cp.float64)
        self.energy=cp.asarray(self.w,dtype=cp.float64)
        self.tr,self.mat=kernels(cp.cuda.Device().id)
        self.partial=cp.empty((self.nv,self.nblocks*(THREADS//32)),dtype=cp.float64)
        self.sumdm=cp.empty(self.partial.shape+(36,),dtype=cp.complex128)
        self.diagonal=cp.empty((self.nv,6,self.nw),dtype=cp.complex128)
        # A blocking CUDA event releases the CPU while waiting for the device.
        self.done=cp.cuda.Event(block=True,disable_timing=True)
        self.trace_calls=0;self.matrix_calls=0

    def params(self,sig,Hmf,n):
        c=float(Hmf[0,0].real);f=float(Hmf[8,8].real)
        if np.max(np.abs(Hmf-np.diag([c]*8+[f]*4)))>1e-10:raise ValueError('Non-scalar static terms.')
        if sig.shape!=(self.nw,):raise ValueError('Self-energy shape.')
        return (cp.asarray(np.ascontiguousarray(sig,dtype=np.complex128)),c,f+thf.U*(thf.NF-1)*float(n))

    def inputs(self,mu,pars):
        sig,c,f=pars
        return (self.p,self.wts,self.energy,sig,self.fd,np.int32(self.nw),np.float64(float(mu)-c),np.float64(float(mu)-f),np.float64(self.gc))

    def filling(self,mu,pars):
        self.trace_calls+=1
        self.tr(self.grid,(THREADS,),self.inputs(mu,pars)+(self.partial,))
        acc=self.partial.sum()
        self.done.record()
        self.done.synchronize()
        total=float(acc.get())
        nu=2*((8*self.gc/(-self.w[0])-total)/np.pi-6.)
        if not np.isfinite(nu):raise FloatingPointError('Non-finite filling')
        return nu

    def matrices(self,mu,pars):
        self.matrix_calls+=1
        self.mat(self.grid,(THREADS,),self.inputs(mu,pars)+(self.sumdm,self.diagonal))
        moment=self.sumdm.reshape(-1,2,self.sumdm.shape[1],36).sum(axis=(0,2)).reshape(2,6,6)
        gloc=self.diagonal.reshape(-1,2,6,self.nw).sum(axis=0).reshape(12,self.nw)
        self.done.record()
        self.done.synchronize()
        diagonal=gloc.get();matrix=moment.get()
        dm=np.zeros((12,12),dtype=complex)
        for k,ix in enumerate(ORDER):
            block=matrix[k]
            dm[np.ix_(ix,ix)]=(block-block.conj().T)/(-2j*np.pi)
        G=np.empty((self.nw,12),dtype=complex)
        G[:,ORDER.ravel()]=diagonal.T
        if not np.isfinite(dm).all() or not np.isfinite(G).all():raise FloatingPointError('Non-finite resolvent')
        return self._finish(dm,G,self.w)

    def green_sum(self,mu,sig_f,Hmf,n,want=('dm','Gf','Aorb'),k_index=None,full_c=True,hk_extra=None):
        if k_index is not None or hk_extra is not None or 'dmk' in want:
            raise ValueError('The LMF CUDA interface supplies integrated quantities only.')
        return self.matrices(mu,self.params(sig_f,Hmf,n))

class Trace:
    def __init__(self,lat,pars):self.lat=lat;self.pars=pars
    def green_sum(self,mu,*args,**kw):
        return {'nu':self.lat.filling(mu,self.pars)}

def find_mu(lat,target,sig,Hmf,n,mu0,tol=1.e-4,full_c=False,hk_extra=None):
    if hk_extra is not None:raise ValueError('LMF only')
    pars=lat.params(sig,Hmf,n)
    mu,res=reference_find_mu(Trace(lat,pars),target,sig,Hmf,n,mu0,tol=tol,full_c=full_c)
    out=lat.matrices(mu,pars)
    if abs(res['nu']-out['nu'])>5.e-9:raise FloatingPointError('Filling vs integrated matrix disagreement')
    return mu,out

def enable():
    check_model()
    dmft_ipt.Lattice=FastLattice
    dmft_ipt.find_mu=find_mu

def disable():
    dmft_ipt.find_mu=reference_find_mu
    dmft_ipt.Lattice=Reference
