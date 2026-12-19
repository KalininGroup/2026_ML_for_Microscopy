"""Zero-DC temporal correction. Frozen response. No specimen parameters, labels or law at prediction."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import fft2,ifft2

k=np.fft.fftfreq(32)*32
y,x=np.meshgrid(k,k,indexing='ij')
keep=(x*x+y*y>0)&(x*x+y*y<64)
Y,X=y[keep].astype(int),x[keep].astype(int)
# Phase convention for the center of each nonoverlapping 4 by 4 average.
avg=np.sinc(X/32)/np.sinc(X/128)*np.sinc(Y/32)/np.sinc(Y/128)
align=np.exp(-2j*np.pi*1.5*(X+Y)/128)/avg
# Penalty integrates the periodic phase and its two centered pixel differences.
weight=1+25*(np.sin(2*np.pi*X/128)**2+np.sin(2*np.pi*Y/128)**2)
low=np.exp(-.5*(2*np.pi/32)**2*(X*X+Y*Y))
NLINEAR=14
ARMS=('first','two','four','eight','weighted','rigid','local','physical3','wiener','linear','adaptive')

def pool(v):
    return v.reshape(*v.shape[:-2],32,4,32,4).mean((-1,-3))

def smooth(a,width):
    return gaussian_filter(a,(0,0,width,width),mode='wrap')

def modes(coarse):
    assert coarse.shape[-2:]==(32,32)
    return fft2(coarse,norm='forward',workers=1)[...,keep]*align

def expand(z):
    out=np.zeros((*z.shape[:-1],128,128),complex)
    out[...,Y,X]=z
    x=ifft2(out,norm='forward',workers=1)
    assert np.max(abs(x.imag))<1e-7 and np.max(abs(x.real.mean((-2,-1))))<1e-12
    return x.real

def inputs(obs):
    f=obs['features'].astype(float)
    delta=f[:,:7]*.05
    sd=.025*np.exp(f[:,7:])
    floor=(.0035)**2
    sig=np.sqrt(np.maximum(floor,sd[:,:4]**2-sd[:,4:]**2))
    sig=np.concatenate([sig,np.repeat(sd[:,4:]*np.sqrt(3),3,axis=1)],axis=1)
    wide=smooth(delta,1.4)
    # One prior-free shrinkage control for isolated steps or later motion.
    wiener=wide[:,1]*np.clip(1-(.80*sig[:,1])**2/(wide[:,1]**2+1e-12),0,1)
    # Direct additive linear correction, retaining the detector-side aperture.
    a=modes(delta)
    ifit=pool(obs['p'].astype(float)-obs['readouts'][:,-1].astype(float))[:,None]
    # In addition to the linear predictors, gate residuals at two scales,
    # condition on local excess power and persistence, and include the
    # contribution selected by the old physical fit. Every term is signed.
    extras=[ifit]
    for s,factor in [(wide,.78),(smooth(delta,2.7),.53)]:
        z=s/(factor*sig)
        g=z*z/(4+z*z)
        amp=smooth(g[:,:4].max(1,keepdims=True),1.)
        prior=smooth((z[:,:4]**2).mean(1,keepdims=True),1.)
        strength=np.clip(1-1.45/(prior+.001),0,1)
        extras.extend((delta*g,s*g,s[:,:4]*amp,s[:,:4]*strength,ifit*amp))
    # Dimension B, number of predictors, spatial modes. No input phase levels
    # beyond temporal changes and the change inferred by the original fit.
    A=np.concatenate([a,a*low,modes(np.concatenate(extras,1))],axis=1)
    assert A.shape[1]==61 and np.isfinite(A).all()
    return A,modes(wiener)

def objective(obs,truth):
    A,_=inputs(obs)
    residual=truth-obs['readouts'][:,-1].astype(float)
    y=fft2(residual,norm='forward',workers=1)[:,Y,X]
    M=np.concatenate([A,y[:,None]],axis=1)
    # Sum correlations over conjugate modes, without duplicating subjects.
    H=(M*np.sqrt(weight)).transpose(1,0,2).reshape(M.shape[1],-1)
    return H.real@H.real.T+H.imag@H.imag.T

def solve(Q):
    assert Q.shape==(62,62) and np.isfinite(Q).all()
    out={}
    for name,k in [('linear',NLINEAR),('adaptive',61)]:
        gram=Q[:k,:k].copy()
        gram+=.001*np.diag(np.maximum(np.diag(gram),1e-6))
        v=np.linalg.solve(gram,Q[:k,-1])
        assert np.isfinite(v).all()
        out[name]=v
    return out

def deploy(obs,control,model):
    p=obs['readouts']
    base=p[:,-1].astype(float)
    A,wiener=inputs(obs)
    corrections=[wiener]+[(A[:,:len(c)]*c[None,:,None]).sum(1) for c in [model['linear'],model['adaptive']]]
    maps=base[:,None]+expand(np.stack(corrections,1))
    ans={arm:p[:,i] for i,arm in enumerate(ARMS[:5])}
    ans.update(rigid=control['rigid'],local=control['local'],physical3=obs['p'])
    ans.update({arm:maps[:,j] for j,arm in enumerate(ARMS[8:])})
    assert tuple(ans)==ARMS and all(np.isfinite(v).all() for v in ans.values())
    return ans
