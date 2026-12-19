"""Simulation-only initial phase estimates. Fixed piston, static reference and fixed detector grid.
No acquisition, fitting, absolute phase, confidence region or hardware authorization.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import io

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.special import expit, softmax


WEIGHT_SHA = '6bb9b5370d00e9a7abdfac857d152ffa48aaee6822d8a6144e88693fa596c1c0'
SHAPES = ((16,12,3,3), (16,), (16,16,3,3), (16,), (16,16,3,3), (16,), (5,16,1,1), (5,))
NAMES = ('global', 'local')
DEPTH = np.array([1, 2, 4, 8, 16], dtype=np.float32)[None,:,None,None]


def _finite(v):
    if not np.isfinite(v).all():
        raise ArithmeticError('Nonfinite intermediate or result.')
    return v


def load_weights():
    """Load only the exported numerical arrays. No external model path is accepted."""
    path=Path(__file__).resolve().with_name('weights.npz')
    if path.is_symlink() or not path.is_file() or path.stat().st_size>100000:
        raise ValueError('Missing, linked or oversized weights.')
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=WEIGHT_SHA:
        raise ValueError('Weights do not match the verified training export.')
    weights={}
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        if len(f.files)!=len(NAMES)*len(SHAPES):
            raise ValueError('Incomplete weights.')
        for name in NAMES:
            for k,shape in enumerate(SHAPES):
                key=f'{name}_{k}'
                w=f[key]
                if w.shape!=shape or w.dtype!=np.dtype('<f4'):
                    raise ValueError('Wrong array format.')
                weights[key]=_finite(w)
                w.flags.writeable=False
    return weights


def _counts(v,shape):
    if not isinstance(v,np.ndarray) or np.ma.isMaskedArray(v):
        raise ValueError('Use a dense NumPy count array.')
    a=np.asarray(v)
    if (a.ndim!=len(shape)+1 or not 1<=len(a)<=64 or a.shape[1:]!=shape
            or a.dtype.kind not in 'fiu' or a.dtype.itemsize>8):
        raise ValueError('Check count array shape, data type or batch size.')
    if (not np.isfinite(a).all() or a.min()<0 or a.max()>16*65534
            or (a.dtype.kind=='f' and not np.array_equal(a,np.floor(a)))):
        raise ValueError('Counts must be finite nonnegative integers in the documented range.')
    return np.asarray(a,dtype=np.float32)


def group_pairs(pairs):
    """[B,16,2,128,128] raw chronological object and reference counts to six sums."""
    raw=_counts(pairs,(16,2,128,128))
    if raw.max()>=65535 or (raw.mean((-2,-1))<=0).any():
        raise ValueError('Require positive mean and counts below 65535 in each input image.')
    intervals=((0,1),(1,2),(2,4),(4,8),(8,16))
    obj=[raw[:,a:b,0].sum(1) for a,b in intervals]
    return np.stack([*obj,raw[:,:,1].sum(1)],axis=1)


@lru_cache(maxsize=1)
def _optics():
    u=np.arange(128,dtype=np.float32)
    xy=(u/128)*np.float32(2*np.pi)
    shift=np.exp(-1j*(28*xy)).astype(np.complex64)
    k=np.fft.fftfreq(128).astype(np.float32)*128
    r=np.sqrt(k[:,None]**2+k[None,:]**2)
    pupil=.5+.5*np.cos(np.float32(np.pi)*np.clip((r-4)/4,0,1))
    return shift,pupil,np.mean(pupil**2)


def _window_mean(x):
    """5×5 local mean at each pixel, excluding padding from the denominator."""
    p=np.pad(x,((0,0),(0,0),(2,2),(2,2)))
    h=np.zeros_like(x)
    for iy in range(5):
        for ix in range(5):
            h+=p[:,:,iy:iy+32,ix:ix+32]
    n=np.minimum(5,3+np.minimum(np.arange(32),np.arange(31,-1,-1))).astype(np.float32)
    return h/(n[:,None]*n[None,:])


def observe(counts):
    """Convert six registered *sums* [B,6,128,128] into phase history and mixer inputs.

    Objects cover 1,1,2,4,8 consecutive images. Reference covers all 16.
    Only numeric checks here. Physical assumptions are caller obligations.
    """
    raw=_counts(counts,(6,128,128))
    if np.any(raw.mean((-2,-1))<=0):
        raise ValueError('Every interval must have positive mean counts.')
    shift,pupil,shot=_optics()
    obj=raw[:,:5].cumsum(1)/DEPTH
    prefix=np.concatenate((obj,raw[:,5:6]/16),axis=1)
    field=ifft2(fft2(prefix*shift,workers=1)*pupil,workers=1)
    phase=np.angle(field[:,:5]*np.conj(field[:,5:6]))
    phase-=phase.mean((-2,-1),keepdims=True)
    delta=(phase[:,:4]-phase[:,4:5]).reshape(len(raw),4,32,4,32,4).mean(axis=(3,5))
    c=obj[:,4:5].mean((-2,-1),keepdims=True)
    a2=np.maximum(np.square(abs(field[:,4:5])).mean((-2,-1),keepdims=True)-c*shot/16,1e-5)
    sd=np.maximum(np.sqrt((shot*c)/(2*a2)*(1/DEPTH[:,:4]-1/16)),.0002)
    residual=delta/sd
    energy=_window_mean(np.square(residual))
    features=np.concatenate((residual,np.log1p(energy),np.broadcast_to(np.log(sd/.03),delta.shape)),axis=1)
    return tuple(_finite(v) for v in (phase,delta,energy,features))


def _conv(x,w,b,dilation):
    """Unflipped spatial kernels, stride one, same output shape, zero padding."""
    n,c,h,u=x.shape
    if w.shape[-1]==1:
        patches=x.reshape(n,c,h*u)
    else:
        d=dilation
        padded=np.pad(x,((0,0),(0,0),(d,d),(d,d)))
        tiles=np.lib.stride_tricks.sliding_window_view(padded,(2*d+1,2*d+1),axis=(-2,-1))
        patches=tiles[:,:,:,:,::d,::d].transpose(0,1,4,5,2,3).reshape(n,c*9,h*u)
    return (w.reshape(len(w),-1)@patches).reshape(n,len(w),h,u)+b[None,:,None,None]


def _predictor(x,weights,name):
    for k,d in enumerate((1,2,4,1)):
        x=_conv(x,weights[f'{name}_{2*k}'],weights[f'{name}_{2*k+1}'],d)
        if k<3:
            x*=expit(x)
    if name=='global':
        x=x.mean((-2,-1),keepdims=True)
    return _finite(softmax(x,axis=1))


def _mix(delta,features,weights):
    d=np.asarray(delta,dtype=np.float32)
    f=np.asarray(features,dtype=np.float32)
    if (d.ndim!=4 or not 1<=len(d)<=64 or d.shape[1:]!=(4,32,32)
            or f.shape!=(len(d),12,32,32)):
        raise ValueError('Expected [B,4,32,32] residuals and [B,12,32,32] features.')
    _finite(d); _finite(f)
    gates=tuple(_predictor(f,weights,name) for name in NAMES)
    correction=tuple(_finite((p[:,1:]*d).sum(axis=1)) for p in gates)
    return correction,gates


def infer(delta,features,weights):
    """Coarse corrections (global, local), each [B,32,32]. Use load_weights()."""
    return _mix(delta,features,weights)[0]


@lru_cache(maxsize=1)
def _bases():
    modes=np.array([(i,j) for i in range(-7,8) for j in range(-7,8)
                    if (i>0 or i==0 and j>0) and i*i+j*j<64],dtype=np.float64)
    radius=np.sqrt(np.sum(modes**2,axis=1))
    taper=.5+.5*np.cos(np.pi*np.clip((radius-4)/4,0,1))
    box=np.prod(np.sinc(modes/32)/np.sinc(modes/128),axis=1)
    def basis(n):
        step=128//n
        t=(np.arange(n,dtype=np.float64)*step+(step-1)/2)*(2*np.pi/128)
        phi=modes[:,0,None,None]*t[None,None,:]+modes[:,1,None,None]*t[None,:,None]
        return np.concatenate((np.cos(phi),np.sin(phi)),axis=0).reshape(2*len(modes),-1)
    low=np.ascontiguousarray(basis(32).T,dtype=np.float32)
    factor=np.tile((2/1024)*taper/box,2)
    high=(basis(128)*factor[:,None]).astype(np.float32)
    return low,high


def project(x):
    """Zero-DC Fourier projection from 4×4 block means to the 128×128 detector grid."""
    z=np.asarray(x,dtype=np.float32)
    if z.ndim<2 or z.shape[-2:]!=(32,32):
        raise ValueError('Expected a final pair of 32 × 32 axes.')
    low,high=_bases()
    values=(_finite(z).reshape(-1,1024)@low)@high
    return _finite(values.reshape(*z.shape[:-2],128,128))


def maps(counts,weights):
    """Returns pooled, spatial-global and spatial-local phase estimates, plus mixing fractions."""
    history,delta,_,features=observe(counts)
    coarse,gates=_mix(delta,features,weights)
    correction=project(np.stack(coarse,axis=1))
    pooled=history[:,4].copy()
    return dict(pooled=pooled,global_mix=pooled+correction[:,0],local_mix=pooled+correction[:,1],
                global_weights=gates[0],local_weights=gates[1])
