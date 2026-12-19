"""Analytic localized change estimated entirely from temporal difference features."""
import numpy as np
from scipy.fft import fft2,ifft2

# Positive-x half spectrum plus the positive vertical axis. DC never enters a fit.
fy,fx=np.meshgrid(np.fft.fftfreq(32)*32,np.fft.fftfreq(32)*32,indexing="ij")
radius=np.hypot(fx,fy)
use=(radius<=6)&((fx>0)|((fx==0)&(fy>0)))
ky,kx=fy[use].astype(int),fx[use].astype(int)
Y,X=2*np.pi*ky/128,2*np.pi*kx/128
P=2*np.pi/128
def win(r):
    return .5+.5*np.cos(np.pi*np.clip((r-4)/4,0,1))
grid=np.arange(-64,64)
apower=(win(np.hypot(grid[None,:],grid[:,None]))**2).mean()
pooling=np.sinc(ky/32)/np.sinc(ky/128)*np.sinc(kx/32)/np.sinc(kx/128)
transfer=win(radius[use])*pooling
fr=np.arange(1,17)
ranges=[slice(0,1),slice(1,2),slice(2,4),slice(4,8),slice(8,12),slice(12,16)]
times=np.array([np.r_[0.,np.ones(15)]]+
               [np.clip((fr-i)/r,0,1) for i in range(1,10) for r in range(2,12)])
curves=np.array([times[:,ix].mean(axis=1) for ix in ranges]).T

freq=np.fft.fftfreq(128)*128
ay,ax=np.meshgrid(freq,freq,indexing="ij")
rad=np.hypot(ay,ax)
out=(rad>0)&(rad<8)
yy,xx=ay[out]*P,ax[out]*P
pupil=win(rad[out])


def observations(features):
    """Variance proxy for unitary 128² Fourier coefficients and six approximate blocks."""
    f=features.astype(float,copy=False)
    var=np.median((.025*np.exp(f[:,7:]))**2,axis=(2,3))
    # 1,2,4 pair cumulative precisions define disjoint noise proxies.
    c=np.minimum(1,var[:,-1:]/var)
    increments=np.diff(c,axis=1,prepend=0.)
    w=np.column_stack((increments[:,:4],.5*increments[:,4],.5*increments[:,4])).clip(.005)
    w/=w.sum(1,keepdims=True)
    cumulative=w.cumsum(1)
    # The 4x4 averaging grid starts at (+1.5,+1.5). Shift center back on output.
    modes=fft2(f[:,:7]*.05,norm="ortho",workers=1)[:,:,use]*4/transfer
    first=np.diff(cumulative[:,:3,None]*modes[:,:3,:],axis=1,prepend=0.)/w[:,:3,None]
    blocks=np.concatenate((first,modes[:,4:7]),axis=1)
    blocks-=(w[:,:,None]*blocks).sum(1,keepdims=True)
    return blocks,w,var[:,-1]/apower


def bank(blocks,w):
    b=curves[None,:,:]
    final=(b*w[:,None,:]).sum(2)
    coeff=b-final[:,:,None]
    denom=np.sqrt((coeff**2*w[:,None]).sum(2)).clip(1.e-8)
    unit=coeff*w[:,None]/denom[:,:,None]
    temporal=unit@blocks
    return temporal,final/denom,denom


def norm2(z):
    return (z.real*z.real+z.imag*z.imag).sum(axis=-1)


def coarse(field):
    sig=np.array([5.,9.,14.,20.,26.])
    filters=np.exp(-.5*sig[:,None]**2*(Y*Y+X*X))
    filters/=np.sqrt((filters**2).sum(1,keepdims=True))
    spectrum=np.zeros((len(field),len(sig),32,32),dtype=complex)
    spectrum[:,:,ky,kx]=field[:,None]*filters
    conv=ifft2(spectrum,workers=1).real
    best=np.unravel_index(np.argmax(np.abs(conv).reshape(len(field),-1),axis=1),conv.shape[1:])
    return np.column_stack((best[1]*4.,best[2]*4.,np.log(sig[best[0]]),np.log(sig[best[0]])))


def shape(par):
    y,x,ly,lx=par.T[:,:,None]
    v=(np.exp(ly)*Y)**2
    u=(np.exp(lx)*X)**2
    basis=P*np.exp(ly+lx-.5*(v+u)-1j*(y*Y+x*X))
    return basis,u,v


def improve(field,par,nit=6):
    # Variable projection for the unknown sign and amplitude. Trust-region damping.
    for _ in range(nit):
        basis,u,v=shape(par)
        power=norm2(basis)
        amp=(field*basis.conj()).real.sum(1)/power
        res=field-amp[:,None]*basis
        d=np.stack((basis*(-1j*Y),basis*(-1j*X),basis*(1-v),basis*(1-u)),axis=2)
        d-=basis[:,:,None]*((d*basis.conj()[:,:,None]).real.sum(1)/power[:,None])[:,None]
        gram=(d.conj().transpose(0,2,1)@d).real
        gram+=.01*np.eye(4)*np.diagonal(gram,axis1=1,axis2=2)[:,None]
        rhs=(res.conj()[:,:,None]*d).real.sum(1)
        step=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
        step*=np.divide(1.,amp,out=np.zeros_like(amp),where=np.abs(amp)>1.e-10)[:,None]
        par=par+np.clip(step,[-4.,-4.,-.27,-.27],[4.,4.,.27,.27])
        par[:,:2]%=128
        par[:,2:]=par[:,2:].clip(np.log(3.8),np.log(26.))
    return par


def field(par):
    y,x,ly,lx=par.T[:,:,None]
    ft=np.zeros((len(par),128,128),complex)
    ft[:,out]=pupil*P*np.exp(ly+lx-.5*((np.exp(ly)*yy)**2+(np.exp(lx)*xx)**2)
                       -1j*((y+1.5)*yy+(x+1.5)*xx))
    return ifft2(ft,norm="ortho",workers=1).real


def footprint_scale(par,features):
    # Variance inflation for the fitted matched filter from recorded angular noise.
    y,x,ly,lx=par.T[:,:,None,None]
    r,c=np.indices((32,32))*4.
    dy=((r-y+64)%128-64)*np.exp(-ly)
    dx=((c-x+64)%128-64)*np.exp(-lx)
    template=np.exp(-.5*(dy*dy+dx*dx))
    power=(template-template.mean((1,2),keepdims=True))**2
    raw=np.exp(2*features[:,11].astype(float))
    local=raw/np.median(raw,axis=(1,2),keepdims=True)
    return (power*local.clip(.25,100)).sum((1,2))/power.sum((1,2))


from scipy.special import softmax

def step_opt(field,par,lo=8.,hi=24.):
    par=par.copy()
    par[:,2:]=par[:,2:].clip(np.log(lo),np.log(hi))
    for _ in range(8):
        par=improve(field,par,nit=1)
        par[:,2:]=par[:,2:].clip(np.log(lo),np.log(hi))
    return par


def both(features):
    blocks,w,var=observations(features)
    temporal,scale,denom=bank(blocks,w)
    step=temporal[:,0]
    u=temporal[:,1:,:]
    ii=np.arange(len(w))
    field=u[ii,np.argmax(norm2(u),axis=1)]
    # Separate optimization prevents a noisy late residual from obscuring the first step.
    step_par=step_opt(step,coarse(step))
    sbase=shape(step_par)[0]
    s_amp=(step*sbase.conj()).real.sum(1)/norm2(sbase)
    raw_s_gain=2*norm2(sbase)*s_amp**2/var
    s_var=footprint_scale(step_par,features)
    s_gain=raw_s_gain/s_var
    dpar=improve(field,coarse(field))
    for _ in range(2):
        dbase=shape(dpar)[0]
        d_var=footprint_scale(dpar,features)
        d_amp=(u*dbase[:,None].conj()).real.sum(2)/norm2(dbase)[:,None]
        gain=2*norm2(dbase)[:,None]*d_amp**2/(var*d_var)[:,None]
        post=softmax(.5*gain,axis=1)
        if _==0:
            field=(u*post[:,:,None]).sum(axis=1)
            dpar=improve(field,dpar,4)
    return dict(step=step_par,ramp=dpar,step_gain=s_gain,ramp_gain=gain.max(1),step_scale=s_var,
                ramp_scale=d_var,step_amplitude=s_amp*scale[:,0],
                ramp_amplitude=(post*d_amp*scale[:,1:]).sum(1),ramp_best=np.argmax(gain,1),
                residual=2*(norm2(blocks)*w).sum(1)/var)


STEP_MIN = 24.
RAMP_MIN = 26.
STEP_BONUS = 8.
SHRINK = 8.
MAX_ABS = .53
REJECT_ABS = .78


def details(q):
    """Masked inputs only. Returns phase and diagnostics without modifying observations."""
    f=np.asarray(q["features"])
    v=np.asarray(q["readouts"])
    if f.ndim!=4 or f.shape[1:]!=(12,32,32) or v.shape!=(len(f),5,128,128) or not len(f):
        raise ValueError("Expected B x 12 x 32 x 32 features and B x 5 x 128 x 128 readouts")
    base=v[:,-1]
    if not np.isfinite(f).all() or not np.isfinite(base).all():
        raise ValueError("Invalid inputs")
    z=both(f)
    s,r=z["step_gain"],z["ramp_gain"]
    first=(s>=STEP_MIN)&((s+STEP_BONUS>r)|(r<RAMP_MIN))&(np.abs(z["step_amplitude"])<REJECT_ABS)
    later=(r>=RAMP_MIN)&(~first)&(np.abs(z["ramp_amplitude"])<REJECT_ABS)
    active=first|later
    par=np.where(first[:,None],z["step"],z["ramp"])
    magnitude=np.where(first,z["step_amplitude"],z["ramp_amplitude"])
    evidence=np.where(first,s,r)
    amplitude=(magnitude*np.sqrt(1-SHRINK/np.maximum(10.,evidence))).clip(-MAX_ABS,MAX_ABS)
    amp=np.where(active,amplitude,0.)
    correction=amp[:,None,None]*field(par)
    # Never filter the base field; correction has identically zero DC.
    phase=(base-correction).astype(np.float32)
    if not np.isfinite(phase).all():
        raise ValueError("Numerical error")
    z.update(phase=phase,active=active,first=first,later=later,amplitude=amp,
             center=(par[:,:2]+1.5)%128,sigma=np.exp(par[:,2:]))
    return z


def restore(q):
    """Output B x 128 x 128 globally centered phases at the original resolution."""
    return details(q)["phase"]
