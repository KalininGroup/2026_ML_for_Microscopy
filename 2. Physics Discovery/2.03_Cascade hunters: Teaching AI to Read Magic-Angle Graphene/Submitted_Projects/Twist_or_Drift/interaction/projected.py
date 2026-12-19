"""Valley-resolved CUDA solver for two orbital-dependent static fields.

Run in a dedicated process. Only the symmetric valley structure is implemented.
Keep cpu lattice.py and the historical LMF kernel available as independent
references. Offset the second c doublet and the diagonal c–f vertex below.
"""
from pathlib import Path
import numpy as np
from functools import lru_cache
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gpu'))
import cupy as cp
import thf,dmft_ipt
import lmf_gpu as old

@lru_cache(maxsize=4)
def compiled(device):
    # Reuse the checked Schur complement. z refers to Gamma_3. The second
    # doublet has its own Hartree shift. W exchange alters g in both valleys.
    src=(ROOT/'gpu/resolvent.cu').read_text()
    for before,after,count in [
            ('const double* p, Z z, Z f)', 'const double* p, Z z, Z f, double diff, double dg)',1),
            ('g=p[4];','g=p[4]+dg;',1),
            ('Z h=inv(z*z-Z(m*m));','Z z2=z-Z(diff); Z h=inv(z2*z2-Z(m*m));',1),
            ('b=z*h;','b=z2*h;',1),
            ('double ec,double ef,double gc,','double ec,double ef,double gc,double diff,double dg,',2),
            (')-sigma[t]);',')-sigma[t],diff,dg);',1),
            (')-sigma[jj]);',')-sigma[jj],diff,dg);',1)]:
        if src.count(before)!=count:
            raise RuntimeError('Incompatible LMF source: '+before)
        src=src.replace(before,after)
    mod=cp.RawModule(code=src,options=('--std=c++14',))
    return mod.get_function('filling'),mod.get_function('local_matrices')

def static(H):
    if H.shape!=(12,12) or not np.isfinite(H).all():raise ValueError('Bad mean field')
    a,b,c=np.diag(H).reshape(3,4).real.mean(axis=1)
    g=float(np.trace(H[:4,8:]).real/4)
    check=np.diag(np.repeat([a,b,c],4))
    check[:4,8:]=check[8:,:4]=np.eye(4)*g
    deviation=float(np.max(np.abs(H-check)))
    if deviation>1e-10:raise ValueError('Not the verified symmetric orbital field: %.8g'%deviation)
    return a,b,c,g,deviation

def guard():
    if thf.TERMS not in (frozenset(),frozenset(['u2'])) or thf.T0!=0.0:
        raise ValueError('This extension supports only default and u2 with t0=0')

class Orbital(old.FastLattice):
    max_deviation=0.
    def __init__(self,*args,**kw):
        guard()
        old.Reference.__init__(self,*args,**kw)
        self.nw=len(self.w)
        self.nv=len(self.ks)*2
        self.nblocks=(self.nw+old.THREADS-1)//old.THREADS
        self.grid=(self.nblocks,self.nv)
        self.p=cp.asarray(old.extract(self.H0k))
        self.wts=cp.asarray(np.repeat(self.wk,2),dtype=cp.float64)
        self.fd=cp.asarray(self.f*self.dw,dtype=cp.float64)
        self.energy=cp.asarray(self.w,dtype=cp.float64)
        self.tr,self.mat=compiled(cp.cuda.Device().id)
        self.partial=cp.empty((self.nv,self.nblocks*(old.THREADS//32)),dtype=cp.float64)
        self.sumdm=cp.empty(self.partial.shape+(36,),dtype=cp.complex128)
        self.diagonal=cp.empty((self.nv,6,self.nw),dtype=cp.complex128)
        self.done=cp.cuda.Event(block=True,disable_timing=True)
        self.trace_calls=0;self.matrix_calls=0

    def params(self,sig,Hmf,n):
        a,b,c,g,dev=static(Hmf)
        Orbital.max_deviation=max(Orbital.max_deviation,dev)
        if sig.shape!=(self.nw,):raise ValueError('Self-energy shape.')
        return (cp.asarray(np.ascontiguousarray(sig,dtype=np.complex128)),a,c+thf.U*(thf.NF-1)*float(n),b-a,g)

    def inputs(self,mu,pars):
        return super().inputs(mu,pars[:3])+(np.float64(pars[3]),np.float64(pars[4]))

def enable():
    guard()
    dmft_ipt.Lattice=Orbital
    dmft_ipt.find_mu=old.find_mu
