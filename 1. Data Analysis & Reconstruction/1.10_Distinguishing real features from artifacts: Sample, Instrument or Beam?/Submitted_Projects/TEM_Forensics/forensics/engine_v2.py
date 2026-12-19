"""TEM Forensics. All distances are in angstroms unless named otherwise.

The decision function takes neither case keys nor split identifiers. Each prefix
is analysed from scratch. All evidence indices in exported results start at 1.
"""
from itertools import combinations
import numpy as np
from scipy import ndimage
from scipy.fft import fft2, ifft2
from scipy.optimize import minimize

LABELS = ("sample", "instrument", "beam")
MATERIALS = {"gr":"Graphene", "bio":"Apoferritin in ice", "au":"Gold",
             "si":"Silicon", "sto":"Strontium titanate", "mof":"UiO-66"}

def prepare(frames, stage_nm, pixel_A):
    f, stage = np.asarray(frames, float), np.asarray(stage_nm, float)
    if f.ndim != 3 or not 2 <= len(f) <= 5 or f.shape[1:] != (112,112):
        raise ValueError("Expected 2 to 5 frames of 112 x 112 counts.")
    if stage.shape != (len(f),2) or not np.isfinite(stage).all():
        raise ValueError("Provide one finite x,y stage reading per frame.")
    if not np.isfinite(pixel_A) or pixel_A <= 0 or not np.isfinite(f).all() or f.min() < 0:
        raise ValueError("Invalid pixel scale or counts.")
    means = f.mean((1,2))
    if means.min() <= 0 or f.std((1,2)).min() < 1e-8:
        raise ValueError("Blank or constant frame, reacquire.")
    q = 10*(stage-stage[0])/pixel_A
    if abs(q).max() > 35:
        raise ValueError("Insufficient common area for this benchmark geometry.")
    return f/means[:,None,None]-1, q, 1/means

def _graph(f, q, variance, p):
    """Directed i<j alignment. Search a local box and a larger diagnostic region.

    Use a separable matrix Fourier transform to interpolate weighted correlation
    around the logged shift, then optimize the Fourier phase ramp continuously.
    """
    n = f.shape[-1]
    fy,fx = np.meshgrid(np.fft.fftfreq(n),np.fft.fftfreq(n),indexing="ij")
    rad = np.hypot(fx,fy)
    filt = ndimage.gaussian_filter(((rad>.012)&(rad<.45)).astype(float),1.3)
    spec = fft2(f)
    # Estimate two power bands, corrected for the mean Poisson spectrum.
    bands = []
    for lo,hi in ((.10,.20),(.40,.50)):
        raw = np.mean(abs(spec[:,(rad>=lo)&(rad<hi)])**2,axis=1)/n**2
        bands.append(np.maximum(raw-variance, .01*variance))
    band_step = np.diff(np.log(bands[1]/bands[0]))
    def ramp(z):
        return np.exp(-2j*np.pi*(z[0]*fx+z[1]*fy))
    A = spec*filt*np.stack([ramp(v) for v in q])
    a = ifft2(A).real
    # Fixed support for every pair in this prefix. An 8 px guard reduces edge effects.
    mx,my = abs(q).max(0).astype(int)+8
    w = np.zeros((n,n))
    w[my:-my,mx:-mx] = 1
    w = ndimage.gaussian_filter(w,1.5)
    w /= w.sum()
    grids = []
    # The wide probe is restricted to stay within the common field for each pixel size.
    for width in (.70, min(6., 7.0*p)):
        radius = width/p
        ticks = np.arange(-np.ceil(radius*5),np.ceil(radius*5)+1)/5
        H = np.exp(-2j*np.pi*ticks[:,None]*fx[0])
        grids.append((radius,ticks,H,np.hypot(ticks[:,None],ticks[None,:])<=radius))
    pairs = []
    for i,j in combinations(range(len(f)),2):
        u = a[i]
        C = fft2(w*u).conj()*A[j]/n**2
        eta = float((variance[i]+variance[j])*np.mean(filt**2))
        def objective(z):
            G = C*ramp(z)
            return -float(G.real.sum()), -2*np.pi*np.array([(k*G.imag).sum() for k in (fx,fy)])
        def match(z):
            v = ifft2(A[j]*ramp(z)).real
            delta = float((w*(v-u)**2).sum())
            power = float((w*(u*u+v*v)).sum()-eta)
            # Signed values retained. Negative losses fluctuate about the noise floor.
            return (delta-eta)/max(power,eta*.05),delta/eta,power/eta
        def fit(g):
            radius,ticks,H,inside = g
            corr = (H@C@H.T).real
            k,l = np.unravel_index(np.argmax(np.where(inside,corr,-np.inf)),corr.shape)
            res = minimize(objective,[ticks[l],ticks[k]],jac=True,method="L-BFGS-B",
                           bounds=[(-radius,radius)]*2,options={"gtol":1e-12,"ftol":1e-16,"maxiter":40})
            return res.x
        z = fit(grids[0])
        zw = fit(grids[1])
        d,noise_ratio,snr = match(z)
        dw,_,_ = match(zw)
        if d < dw:
            dw,zw = d,z
        pairs.append(dict(i=i+1,j=j+1,loss=d,wide=dw,raw=match(np.zeros(2))[0],
                          wide_A=float(np.linalg.norm(zw)*p),shift_px=z.tolist(),wide_px=zw.tolist(),
                          mse_over_noise=noise_ratio,snr=snr))
    return pairs,band_step.tolist(),np.diff(np.log(bands[1])).tolist()

def measure(frames, stage_nm, pixel_A):
    """Compute evidence without seeing material name, dose, kV, label or split."""
    f,q,variance = prepare(frames,stage_nm,pixel_A)
    pairs,tilt,level = _graph(f,q,variance,pixel_A)
    z = f/f.std((1,2),keepdims=True)
    outliers = z>8
    hot = outliers.sum((1,2))
    col = f.mean(1)+1
    col_error = np.abs(col/np.maximum(ndimage.median_filter(col,(1,5)),1e-9)-1)
    return dict(n=len(f), pairs=pairs,tilt=tilt,level=level,hot=hot.tolist(),
                column=col_error.max(1).tolist(),persistent=int((outliers.sum(0)>=2).sum()))

def calibration(pool):
    """Learn two quantities using only labeled development controls.

    Each element is (specimen, dose rate, label, measurements). Only apoferritin
    needs the spectral reference and dose boundary. Other thresholds are fixed.
    """
    bio = [(float(rate),y,e) for s,rate,y,e in pool if s=="bio"]
    levels = [e["level"] for _,y,e in bio if y=="sample"]
    null = [e["tilt"] for _,y,e in bio if y=="sample"]
    pos = [r for r,y,_ in bio if y=="beam"]
    neg = [r for r,y,_ in bio if y!="beam"]
    if not (null and pos and neg):
        raise ValueError("Need sample, beam and non-beam apoferritin controls.")
    return dict(level_ref=np.median(levels,axis=0).tolist(),tilt_ref=np.median(null,axis=0).tolist(),
                dose_boundary=float(np.sqrt(max(neg)*min(pos))),controls=len(null))

def temporal_models(ij,loss,n):
    """RMS error from nonnegative-slope fits to the same set of pair losses.
    The step model scans all cuts. Gradual decorrelation uses lag or lag squared.
    These are descriptive fits on dependent pairs, not likelihoods.
    """
    if n < 3:
        return 0.,0.
    centered=loss-loss.mean()
    def error(feature):
        d=feature-feature.mean()
        slope=max(0.,float((d@centered)/max(1e-12,d@d)))
        return float(np.sqrt(np.mean((centered-slope*d)**2)))
    lag=ij[:,1]-ij[:,0]
    step=min(error(((ij[:,0]<=k)&(ij[:,1]>k)).astype(float)) for k in range(1,n))
    return step,min(error(lag),error(lag**2))


def infer(e, specimen, dose_rate, cal, *, scale=1., distance="loss", use_dose=True,
          use_material=True, detector=True, use_wide=True, control=True):
    """Compare competing mechanisms. scale perturbs evidence thresholds, not the data."""
    if specimen not in MATERIALS or not 0<float(dose_rate)<np.inf:
        raise ValueError("Unknown specimen or invalid exposure rate.")
    if not use_material:
        specimen="unknown"
    n=e["n"]
    pairs=e["pairs"]
    ij=np.array([(z["i"],z["j"]) for z in pairs])
    loss=np.clip([z[distance] for z in pairs],-.1,1.5)
    far=np.array([z["wide"] for z in pairs])
    sep=np.array([z["wide_A"] for z in pairs])
    near=(ij[:,1]-ij[:,0])==1
    adj=loss[near]
    gate = .13*scale
    relief=(loss-far>gate)&(sep>.95)
    restored=relief&(far<.18)
    # A large shift that restores a sharp match has different evidential value
    # from an isolated maximum on a strongly periodic crystal.
    move=use_wide and (restored.sum()>=2 or relief.sum()>=max(3,len(pairs)*.5))
    split=[]
    for k in range(1,n):
        cross=(ij[:,0]<=k)&(ij[:,1]>k)
        inside=float(np.median(loss[~cross])) if (~cross).any() else 0.
        split.append((float(np.median(loss[cross]))-inside,inside,k+1))
    gap,inside,at=max(split)
    crossing=(ij[:,0]<at)&(ij[:,1]>=at)
    # A coherent change may be localized to a single boundary even when a
    # lattice has low correspondence within both blocks. Require corroboration.
    concentrated=use_wide and gap>.22*scale and (relief&crossing).sum()>=max(3,.75*crossing.sum())
    step=concentrated or (gap>.22*scale and (inside<.18 or gap>.55*scale))
    hot=np.array(e["hot"])
    col=np.array(e["column"])
    burst=np.flatnonzero((hot>=3*scale)&((col>.28*scale)|(hot>=7*scale)))
    tilt=np.array(e["tilt"])-np.array(cal["tilt_ref"][:n-1])
    level=np.array(e["level"])-np.array(cal["level_ref"][:n-1])
    # Two nulls: locally constant transfer OR the profile of nominal controls.
    # The latter must never force a change onto a stationary sequence.
    fixed=np.maximum(np.abs(e["tilt"])/.25,np.abs(e["level"])/.5)
    spectral_score=np.minimum(fixed,np.maximum(abs(tilt)/.25,abs(level)/.5))
    spectral=control and specimen=="bio" and np.max(spectral_score)>scale
    # Large isolated collapse of high-frequency power. An extended series of
    # smaller decreases is handled by the time model below.
    collapse=specimen in ("gr","bio") and np.min(e["level"]) < -2.*scale
    lag=ij[:,1]-ij[:,0]
    rise=float(np.median(loss[lag>=max(2,n-2)])-np.median(adj)) if n>2 else 0.
    # Dose is supporting evidence. An unchanged sequence cannot be called
    # apoferritin damage on metadata alone.
    if specimen=="bio":
        supported=(dose_rate>cal["dose_boundary"]*scale) if use_dose else True
        damage=bool(supported and adj[0]>.006*scale)
    else:
        damage=bool(np.median(adj)>.017*scale and rise>.024*scale)
    step_error,trend_error=temporal_models(ij,loss,n)
    smooth=(n>=4 and trend_error < .65*step_error and rise>.045*scale and
            np.median(adj)>.015*scale and specimen in ("gr","bio","unknown"))
    reason="consistent"; label="sample"; onset=None
    if detector and len(burst):
        label,reason,onset="instrument","detector",int(burst[0]+1)
    elif move:
        label,reason,onset="instrument","motion",int(ij[relief,1].min())
    elif smooth:
        label,reason,onset="beam","lag",2
    elif step:
        label,reason,onset="instrument","step",int(at)
    elif collapse:
        label,reason,onset="instrument","collapse",int(np.argmin(e["level"])+2)
    elif spectral:
        label,reason,onset="instrument","spectrum",int(np.argmax(spectral_score)+2)
    elif specimen=="mof":
        label,reason="beam","prior"
    elif damage and specimen in ("gr","bio","unknown"):
        label,reason,onset="beam","evolution",2
    if specimen=="mof" and label!="beam":
        # Explicit support restriction in the published task, never a lab rule.
        label,reason,onset="beam","prior",None
    return dict(origin=label,reason=reason,onset=onset,gap=float(gap),split=at,within=inside,
                step_rmse=step_error,trend_rmse=trend_error,
                recoveries=int(restored.sum()),relief=int(relief.sum()),rise=rise,
                first=float(adj[0]),median=float(np.median(loss)),tilt_dev=float(np.max(abs(tilt))) if specimen=="bio" else None)

def decide(e,sp,rate,cal):
    main=infer(e,sp,rate,cal)
    variants={k:infer(e,sp,rate,cal,**opts)["origin"] for k,opts in (
        ("loose",dict(scale=.8)),("strict",dict(scale=1.2)),("pixels_only",dict(use_dose=False,use_material=False)),
        ("no_dose",dict(use_dose=False)),("no_detector",dict(detector=False)),("no_control",dict(control=False)),
        ("log_only",dict(distance="raw",use_wide=False)),("local_only",dict(use_wide=False)),
        ("wide_only",dict(distance="wide",use_wide=False)))}
    flags=[]
    if main["reason"]=="prior":flags.append("Material rule")
    if main["origin"]!=variants["pixels_only"] and main["reason"]!="prior":flags.append("Material sensitive")
    if main["origin"]!=variants["no_dose"]: flags.append("Dose sensitive")
    if any(variants[k]!=main["origin"] for k in ("loose","strict")):flags.append("Threshold sensitive")
    if main["median"]>.18 and main["within"]>.18 and main["recoveries"]<2 and main["reason"]!="detector":
        flags.append("Weak correspondence")
    if main["reason"]=="motion" and main["recoveries"]<2: flags.append("Ambiguous shift")
    if main["reason"]=="detector" and e["persistent"]==0: flags.append("Single-frame spikes")
    if np.median([v["snr"] for v in e["pairs"]])<.2:flags.append("Low signal")
    if e["n"]<3:flags.append("Short series")
    return {**main,"variants":variants,"flags":flags}
