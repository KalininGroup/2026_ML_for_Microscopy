"""Truth-free prefix estimates. All Fourier transforms use the organizer aperture."""
import numpy as np
from scipy.stats import t, norm
from holo_challenge.core import sideband_wave, measurement

LOOKS = (4, 8, 16)
ARMS = ('starter', 'pooled', 'joint', 'poisson')
PHASE_TOL, GX_TOL, VECTOR_TOL = .03, .002, .01


def angle(obj, ref):
    p = np.unwrap(np.unwrap(np.angle(obj * ref.conj()), axis=-2), axis=-1)
    return p - p.mean(axis=(-2, -1), keepdims=True)


def gx_measure(p):
    h, w = p.shape[-2:]
    return np.gradient(p, axis=-1)[..., h//4:3*h//4, w//4:3*w//4].mean(axis=(-2, -1))


def observe(obj, ref):
    ow, ov = sideband_wave(obj)
    rw, rv = sideband_wave(ref)
    return ow, rw, min(ov, rv), obj, ref


def estimate(observations, pooled):
    obj, ref, vs, raw_obj, raw_ref = zip(*observations)
    n = len(vs)
    obj, ref = np.stack(obj), np.stack(ref)
    if pooled:
        so, sr = obj.sum(0), ref.sum(0)
        p = angle(so, sr)
        replicas = angle(so - obj, sr - ref)
        factor = (n-1)/np.sqrt(n)
    else:
        replicas = angle(obj, ref)
        p = replicas.mean(0)
        factor = 1/np.sqrt(n)
    # Pooled delete-one jackknife factor applies to sample SD (ddof=1).
    sem = replicas.std(axis=0, ddof=1)*factor
    gy, gx = np.gradient(replicas, axis=(-2,-1))
    vector_sem = np.hypot(gx.std(axis=0,ddof=1),gy.std(axis=0,ddof=1))*factor
    noise = poisson_errors(so, sr, np.sum(raw_obj,axis=0), np.sum(raw_ref,axis=0)) if pooled else {}
    return dict(**noise, p=p, sem=sem, vector_sem=vector_sem, n=n,
                m=measurement(p), g=float(gx_measure(p)),
                se_m=float(np.std([measurement(q) for q in replicas],ddof=1)*factor),
                se_g=float(gx_measure(replicas).std(ddof=1)*factor),
                se_v=float(np.sqrt((vector_sem[8:-8,8:-8]**2).mean())),
                visibility=float(np.median(vs)))


def decide(e, arm):
    n = e['n']
    targets = 2 if arm in ('joint','poisson') else 1
    k = t.ppf(1-.05/(2*len(LOOKS)*targets), n-1)
    hm, hg = float(k*e['se_m']), float(k*e['se_g'])
    if arm == 'poisson':
        k = norm.ppf(1-.05/(2*len(LOOKS)*targets))
        hm, hg = float(k*e['poisson_m']), float(k*e['poisson_g'])
    if e['visibility'] < .08:
        action, reason = 'invalid', 'weak_sideband'
    elif hm <= PHASE_TOL and (arm not in ('joint','poisson') or (hg <= GX_TOL and e['se_v'] <= VECTOR_TOL)):
        action, reason = 'accept', 'precision_met'
    elif n == LOOKS[-1]:
        action, reason = 'invalid', 'budget_exhausted'
    else:
        action, reason = 'acquire_more', 'precision'
    return dict(n=n,object_frames=n,reference_frames=n,total_frames=2*n,
                decision=action,reason=reason,phase=e['m'],gx=e['g'],phase_hw=hm,
                gx_hw=hg,vector_se=e['se_v'],visibility=e['visibility'])


def poisson_errors(ow, rw, obj, ref):
    """Delta method. Symmetric Fourier aperture is its own transpose."""
    h,w = ow.shape
    yy,xx=np.indices((h,w))
    demod=np.exp(-2j*np.pi*28*xx/w)
    radius=np.hypot((np.fft.fftfreq(h)*h)[:,None],np.fft.fftfreq(w)*w)
    aperture=np.where(radius<=4,1,np.where(radius<8,(1+np.cos(np.pi*(radius-4)/4))/2,0))
    weight=np.zeros((h,w))
    weight[h//3:2*h//3,5*w//8:7*w//8]=1
    weight[h//3:2*h//3,w//8:3*w//8]=-1
    weight /= (weight>0).sum()
    center=np.zeros((h,w))
    center[h//4:3*h//4,w//4:3*w//4]=1
    center /= center.sum()
    gx_weight=(np.roll(center,1,axis=1)-np.roll(center,-1,axis=1))/2
    def variance(wave, counts, weights):
        adjoint=np.fft.ifft2(np.fft.fft2(weights/wave)*aperture)
        sensitivity=(demod*adjoint).imag
        return float(np.sum(counts*sensitivity**2))
    return {name:np.sqrt(variance(ow,obj,weights)+variance(rw,ref,weights))
            for name,weights in [('poisson_m',weight),('poisson_g',gx_weight)]}
