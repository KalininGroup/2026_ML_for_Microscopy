"""Diagnostic only. Preserve all original displacement and strain fields."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from mechanics import mechanics,slope

def intensity_evidence(image,component,period):
    # Repeated changes of mean inter-pixel contrast in native camera coordinates.
    signal=np.mean(np.abs(np.diff(image.astype('f'),axis=1-component)),axis=component)
    n=len(signal)//period
    cycles=signal[:n*period].reshape(n,period)
    med=np.median(cycles,axis=1,keepdims=True)
    profile=np.median((cycles-med)/np.maximum(med,1),axis=0)
    scale=max(.005,float(np.std(profile)))
    return profile/scale

def detect_component(uv,mask,ref,cur,component,pitch=10):
    """Check multiple strips, both raw images and at least eight cycles."""
    z=uv[...,component]
    height,width=z.shape if component==0 else z.T.shape
    if height<48 or width*pitch<512:
        return None
    profiles=[]
    for block,good in zip(np.array_split(z,5,axis=component),np.array_split(mask,5,axis=component)):
        valid=good&np.isfinite(block)
        enough=valid.sum(axis=component)>=max(5,int(height/20))
        if enough.mean()<.65:
            continue
        selected=block[:,enough] if component==0 else block[enough,:]
        keep=valid[:,enough] if component==0 else valid[enough,:]
        a=np.nanmedian(np.where(keep,selected,np.nan),axis=component)
        t=np.interp(np.arange(width),np.flatnonzero(enough),a)
        residual=t-gaussian_filter1d(t,5.)
        central=gaussian_filter1d(enough.astype(float),2.)>.92
        central[:7]=False;central[-7:]=False
        if central.sum()<.5*width:
            continue
        profiles.append((residual,central))
    if len(profiles)<3:
        return None
    best=None
    for period in (64,128,256):
        if width*pitch<8*period:
            continue
        phase=2*np.pi*np.arange(width)*pitch/period
        basis=np.stack([fn(k*phase) for k in range(1,min(5,period//(3*pitch)+1)) for fn in (np.cos,np.sin)],axis=1)
        high=basis-gaussian_filter1d(basis,5.,axis=0)
        fits=[]
        for residual,use in profiles:
            # Robust regression limits the influence of localized slip or an open gap.
            valid=use.copy()
            for _ in range(3):
                beta=np.linalg.lstsq(high[valid],residual[valid],rcond=None)[0]
                err=residual-high@beta
                valid=use&(abs(err)<max(.012,4*np.median(abs(err[use]))))
            if valid.sum()<.55*use.sum():continue
            if np.std(err[valid])>.85*np.std(residual[valid]):continue
            fits.append(beta)
        if len(fits)<3:continue
        middle=np.median(fits,axis=0)
        size=np.linalg.norm(middle[:2])
        if size<.018:continue
        matched=[v for v in fits if np.linalg.norm(v[:2]-middle[:2])<.5*size]
        if len(matched)<3:continue
        native=[intensity_evidence(a,component,period) for a in (ref,cur)]
        # Unknown constant translation changes phase between crops, so use strength only.
        if min(np.max(np.abs(v)) for v in native)<3.6:continue
        profile=basis@np.median(matched,axis=0)
        if best is None or size>best[0]:
            best=(size,period,profile)
    return best

def diagnose(ref,cur,f):
    good=f['dic_checked']
    if not good.any():return dict(period_x='',period_y='')
    uv=f['dic_uv']
    component=np.zeros_like(uv)
    periods=[]
    for k in [0,1]:
        found=detect_component(uv,good,ref,cur,k)
        periods.append(found[1] if found else 0)
        if found:
            component[...,k]=found[2] if k==0 else found[2][:,None]
    f['period_px']=np.int32(periods)
    if any(periods):
        ok=np.isfinite(f['dic_score'])
        residual=mechanics(*slope(np.nan_to_num(uv-component),ok,10,int(f['strain_radius']),str(f['strain_shape'])))
        f.update(period_component=component,period_residual_shear=np.where(good,residual['max_shear'],np.nan))
    return dict(period_x=periods[0],period_y=periods[1])
