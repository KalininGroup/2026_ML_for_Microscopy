"""GPU simulation on each measured instrument grid. Compare with make_pseudo in parity.py."""
from pathlib import Path
import numpy as np
from types import SimpleNamespace
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'robust'))
from worlds import (instrument, Library, load_panel, PANELS, Grid, select, make_pseudo,
                    render_rows, digest, save, json, time)
from cascade_hunters._pseudoexp import KB,_kernel
from chreal.realfit import make_search
from chreal.engine import nearest_index
from scipy.fft import next_fast_len

BATCH=15
N=255
SEED=729113
XS,WS=np.polynomial.hermite_e.hermegauss(7)
WS/=WS.sum()


def geometry(f):
    panel=load_panel(*PANELS[f])
    bias,gate,real,nu=select(panel)
    vset,iset=((-100.,-1.),(-100.,-1.),(-80.,-.8),(-80.,-1.8))[f]
    axis=np.unique(np.r_[np.arange(vset,bias.min(),.25),bias])
    where=np.searchsorted(axis,bias)
    assert axis[0]==vset and np.array_equal(axis[where],bias) and np.all(np.diff(where)==1)
    # Weights for a linearly interpolated trapezoidal integral up to zero,
    # including the final fractional interval when 0 is between two pixels.
    dv=np.diff(axis)
    part=np.clip(-axis[:-1]/dv,0.,1.)
    weights=np.zeros(len(axis))
    weights[:-1]+=part*dv*.5;weights[1:]+=part*dv*.5
    np.testing.assert_allclose(weights.sum(),-vset)
    return SimpleNamespace(f=f,panel=panel,bias=bias,gate=gate,real=real,axis=axis,weights=weights,
            where=where,start=int(where[0]),vset=vset,iset=iset,search=make_search(panel,bias,gate))


def draw(geo,k,block,count=BATCH,seed=SEED):
    def rng(i):return np.random.default_rng([seed,geo.f,k,block,i])
    rr=rng(0)
    priors=[]
    for i in range(count):
        q=instrument(geo.panel,rr,1.)
        assert q['c_nl']==0. and q['sigma_nu']>0 and q['p_glitch']==.02
        q.update(V_set=geo.vset,I_set=geo.iset)
        priors.append(q)
    ng=len(geo.gate);nv=len(geo.axis)
    # Reuse exactly the same random field across two observation laws.
    shape=(count,ng,nv)
    noise=dict(jitter=rng(1).standard_normal((count,ng)),local=rng(2).standard_normal(shape),
               floor=rng(3).standard_normal(shape),phase=rng(4).random((count,ng,nv//2+1)),
               glitch=rng(5).random((count,ng)),strength=rng(6).standard_normal((count,ng)))
    return priors,noise


def convolution(w,p):
    dw=w[1]-w[0];U=KB*p['T_exp'];V=p['V_mod'];t=p['sigma_E']
    half=int(np.ceil(max(10*U,V,5*t,2*dw)/dw))
    x=np.arange(-half,half+1)*dw
    with np.errstate(over='ignore'):
        f=_kernel(x,'thermal',U)
        f=np.convolve(f,_kernel(x,'lockin',V),mode='same')
        f=np.convolve(f,_kernel(x,'gauss',t),mode='same')
    return f/f.sum()


def coefficients(g,cas,params):
    batch=len(params)
    vec=lambda k: np.array([p[k] for p in params])[:,None]
    nu=(g.gate[None]-vec('V_cnp'))/vec('dV_per_nu')
    cols=nu[:,:,None]+vec('sigma_nu')[:,:,None]*XS[None,None,:]
    ref=cas.nu
    clipped=(nu<ref[0]-1.e-9)|(nu>ref[-1]+1.e-9)
    at=np.clip(cols,ref[0],ref[-1])
    hi=np.clip(np.searchsorted(ref,at),1,len(ref)-1)
    lo=hi-1
    frac=(at-ref[lo])/(ref[hi]-ref[lo])
    nearest=nearest_index(ref,at)
    gap=np.max(abs(at-ref[nearest]),axis=(1,2))
    E=g.axis[None]
    shifts=vec('dE0')+vec('gamma_tip')*nu
    tau=np.exp(vec('kappa')*E/100.)*(1+vec('c1')*E+vec('c2')*E**2)
    kernels=[convolution(cas.w,p) for p in params]
    half=max(len(v)//2 for v in kernels)
    nfft=next_fast_len(len(cas.w)+2*half,real=True)
    pk=np.zeros((batch,nfft))
    for j,k in enumerate(kernels):
        start=half-len(k)//2
        pk[j,start:start+len(k)]=k
    info=dict(clipped=clipped.sum(1),maxgap=gap,nodeclipped=(cols!=at).sum((1,2)))
    return info,dict(nearest=nearest.astype(np.int32),linear=lo.astype(np.int32),frac=frac,
                     shift=shifts,tau=np.maximum(tau,1.e-3),pk=pk,half=half,mix=vec('r_cf'))


class Renderer:
    def __init__(self,g):
        import cupy as cp
        self.g=g
        self.kernel=cp.RawKernel((HERE/'spectra.cu').read_text(),'projected_spectrum')
        self.axis=cp.asarray(g.axis)
        self.weights=cp.asarray(g.weights)
        self.gh=cp.asarray(WS)
        f=np.fft.rfftfreq(len(g.axis));f[1:]=1/np.sqrt(f[1:])
        self.spec=cp.asarray(f)

    def simulate(self,cas,q,noise,clean=False):
        import cupy as cp
        g=self.g
        b,nv,ng,nw,nr=len(q),len(g.axis),len(g.gate),len(cas.w),len(cas.nu)
        info,data=coefficients(g,cas,q)
        L=cp.asarray(cas.Af)[None]+cp.asarray(data['mix'])[:,:,None]*cp.asarray(cas.Ac)[None]
        K=cp.asarray(data['pk']);half=data['half']
        fft=cp.fft.rfft(L,n=K.shape[1],axis=2)*cp.fft.rfft(K,axis=1)[:,None,:]
        Z=cp.fft.irfft(fft,n=K.shape[1],axis=2)
        conv=cp.ascontiguousarray(Z[:,:,half:half+nw])
        del L,K,fft,Z
        args=tuple(np.int32(v) for v in (ng,nv,nw,nr))
        cp_noise={k:cp.asarray(v) for k,v in noise.items()}
        phase=cp_noise.pop('phase')
        pink=cp.fft.irfft(self.spec*cp.exp(2j*np.pi*phase),n=nv,axis=2)
        pink/=pink.std(2,keepdims=True)+1.e-12
        glitch=cp.where(cp_noise['glitch']<.02,cp.exp(.7*cp_noise['strength']),1.)
        maps=[];plain=[]
        for j,key in enumerate(('nearest','linear')):
            A=cp.empty((b,ng,nv),dtype=cp.float64)
            self.kernel(((nv+127)//128,ng,b),(128,),
                (conv,cp.asarray(data[key]),cp.asarray(data['frac']),self.gh,self.axis,cp.asarray(data['shift']),
                 A,*args,np.float64(cas.w[0]),np.float64(cas.w[1]-cas.w[0]),np.int32(j)))
            A*=cp.asarray(data['tau'])[:,None,:]
            scale=-g.iset*1.e3/(A@self.weights)
            A*=scale[:,:,None]
            if clean:plain.append(A[:,:,g.start:].copy())
            factor=1.+j
            A*=cp.exp(cp_noise['jitter']*(.05*factor))[:,:,None]
            med=cp.median(A.reshape(b,-1),axis=1)[:,None,None]
            A+=factor*(.035*cp.abs(A)*cp_noise['local']+med*(.012*cp_noise['floor']+.01*pink))
            A*=glitch[:,:,None]
            maps.append(A[:,:,g.start:].copy())
            del A
        # Order is (law, draw, gate, bias).
        return cp.stack(maps),cp.stack(plain) if clean else None,info
